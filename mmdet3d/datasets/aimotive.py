import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.utils.data as tdata
from mmdet3d.core import LiDARInstance3DBoxes, Box3DMode

from ..datasets.aimotive_.data_loader import DataLoader, DataItem
from ..datasets.aimotive_.sequence import Sequence

from ..datasets.aimotive_.custom_utils import debug_frames


from mmcv.parallel import DataContainer
import cv2


class AiMotive(tdata.Dataset):
    """
    Multimodal Autonomous Driving dataset.
    The dataset consists of four cameras, two radars, one lidar sensor, and corresponding
    3D bounding box annotations of dynamic objects.

    Attributes:
        dataset_index: a list of keyframe paths
        data_loader: a DataLoader class for loading multimodal sensor data.
    """

    def __init__(
        self,
        root_dir: str,
        pc_range: List[float],
        split: str = "train",
        bda_aug_conf=None,
        use_cam=True,
        use_lidar=True, # False causes a memory leak!
        use_radar=False,
        look_back=0,
        look_forward=0,
        eval_odd="all",
        use_debug = False,
    ):
        """
        Args:
            root_dir: path to the dataset
            split: data split, either train or val
        """
        self.split = split
        self.eval_odd = eval_odd
        if not use_debug:
            self.dataset_index = self.get_frames(root_dir, split, look_back, look_forward)
        else:
            self.dataset_index = debug_frames
        self.data_loader = DataLoader(
            self.dataset_index,
            split,
            pc_range,
            use_cam,
            use_lidar,
            use_radar,
            look_back,
            look_forward,
        )
        self.bda_aug_conf = bda_aug_conf
        self.use_cam = use_cam
        self.use_lidar = use_lidar

    def __len__(self):
        return len(self.dataset_index)

    def sample_bda_augmentation(self):
        """Generate bev data augmentation values based on bda_config."""
        if self.bda_aug_conf is not None:
            if self.split == "train":
                rotate_bda = np.random.uniform(*self.bda_aug_conf["rot_lim"])
                scale_bda = np.random.uniform(*self.bda_aug_conf["scale_lim"])
                flip_dx = np.random.uniform() < self.bda_aug_conf["flip_dx_ratio"]
                flip_dy = np.random.uniform() < self.bda_aug_conf["flip_dy_ratio"]
            else:
                rotate_bda = 0
                scale_bda = 1.0
                flip_dx = False
                flip_dy = False

            return rotate_bda, scale_bda, flip_dx, flip_dy

    @torch.no_grad()
    def bev_transform(self, gt_boxes, rotate_angle, scale_ratio, flip_dx, flip_dy):
        rotate_angle = torch.tensor(rotate_angle / 180 * np.pi)
        rot_sin = torch.sin(rotate_angle)
        rot_cos = torch.cos(rotate_angle)
        rot_mat = torch.Tensor(
            [[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0], [0, 0, 1]]
        )
        scale_mat = torch.Tensor(
            [[scale_ratio, 0, 0], [0, scale_ratio, 0], [0, 0, scale_ratio]]
        )
        flip_mat = torch.Tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        if flip_dx:
            flip_mat = flip_mat @ torch.Tensor([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
        if flip_dy:
            flip_mat = flip_mat @ torch.Tensor([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
        transform_mat = flip_mat @ (scale_mat @ rot_mat)
        if gt_boxes.shape[0] > 0:
            gt_boxes[:, :3] = (transform_mat @ gt_boxes[:, :3].unsqueeze(-1)).squeeze(
                -1
            )
            gt_boxes[:, 3:6] *= scale_ratio
            gt_boxes[:, 6] += rotate_angle
            if flip_dx:
                gt_boxes[:, 6] = 2 * torch.asin(torch.tensor(1.0)) - gt_boxes[:, 6]
            if flip_dy:
                gt_boxes[:, 6] = -gt_boxes[:, 6]
            gt_boxes[:, 7:9] = (
                transform_mat[:2, :2] @ gt_boxes[:, 7:9].unsqueeze(-1)
            ).squeeze(-1)
        return gt_boxes, transform_mat

    @torch.no_grad()
    def __getitem__(self, index: int):
        for _ in range(30):
            try:
                out, cam_paths, RT_main_frame = self.data_loader[self.dataset_index[index]]
                break
            except Exception as e:
                print(
                    f"Error while loading file {index}. Exception: {type(e).__name__}, Message: {e}"
                )
        images = list()
        extrinsics = list()
        sensor2egos = list()
        intrinsics = list()
        path = out.annotations.path
        point_cloud = torch.Tensor(out.lidar_data.top_lidar.point_cloud)

        for camera in out.camera_data.items:
            if camera.image is None:
                continue

            new_img = torch.Tensor(camera.image).permute(2, 0, 1)

            extrinsic = torch.Tensor(camera.camera_params.extrinsic)
            sensor2ego = torch.linalg.inv(extrinsic)
            intrinsic = torch.Tensor(camera.camera_params.intrinsic)

            images.append(new_img)
            extrinsics.append(extrinsic)
            intrinsics.append(intrinsic)
            sensor2egos.append(sensor2ego)

        # Find the maximum height and width among all images
        max_h = max([img.size(1) for img in images])
        max_w = max([img.size(2) for img in images])

        padded_images = []
        for img in images:
            pad_h = max_h - img.size(1)
            pad_w = max_w - img.size(2)
            padding = (0, pad_w, 0, pad_h)  # padding for the right and bottom
            padded_img = torch.nn.functional.pad(img, padding)
            padded_images.append(padded_img)

        images = torch.stack(padded_images)
        extrinsics = torch.stack(extrinsics)
        sensor2egos = torch.stack(sensor2egos)
        intrinsics = torch.stack(intrinsics)
        objects = out.annotations.objects
        num_lidar_pts = [ num_lidar_pt.cpu().numpy() for num_lidar_pt in out.annotations.num_lidar_pts ]
        num_radar_pts = [ num_radar_pt.cpu().numpy() for num_radar_pt in out.annotations.num_radar_pts ]

        return (
            images,
            point_cloud,
            extrinsics,
            sensor2egos,
            intrinsics,
            objects,
            path,
            out.camera_data.timestamp,
            cam_paths,
            out.camera_data,
            num_lidar_pts,
            num_radar_pts,
            RT_main_frame
        )

    def get_frames(
        self, path: str, split: str = "train", look_back=0, look_forward=0
    ) -> List[str]:
        """
        Collects the keyframe paths and removes the specific frame ending with 'frame_0010976.json'.

        Args:
            path: path to the dataset
            split: data split, either train or val

        Returns:
            data_paths: a list of keyframe paths

        """

        data_paths = []
        odd_path = os.path.join(path, split)
        for odd in os.listdir(odd_path):
            if not self.eval_odd == "all" and odd != self.eval_odd:
                continue
            for seq in os.listdir(os.path.join(odd_path, odd)):
                seq_path = os.path.join(odd_path, odd, seq)
                sequence = Sequence(seq_path, look_back, look_forward)
                sequence_frames = sequence.get_frames()


                # this frame is missing the right camera image, better omit it.
                sequence_frames = [
                    frame
                    for frame in sequence_frames
                    if not frame.endswith("frame_0010976.json")
                ]

                data_paths.extend(sequence_frames)

        return data_paths



if __name__ == "__main__":
    root_dir = Path("/s/home/gabor.nemeth/repos/OpenPCDet/data/custom")
    root_directory = "/h/aimotive_dataset/"
    train_dataset = AiMotiveDataset(root_directory, split="train")
    loader = tdata.DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,  # collate_fn=collate_aim
    )
    for d in loader:
        print(d)
        a = d
