from os import path as osp
import os
from pathlib import Path
from typing import List, Tuple
import pyquaternion
import torch.nn.functional as F
import torchvision
from nuscenes.utils.data_classes import Box as NuScenesBox
from mmdet3d.datasets.aimotive import AiMotive
from .aimotive_.evalutation_loaders import config_factory
from scipy.spatial.transform.rotation import Rotation
import tempfile
import json
import numpy as np
import torch
import torch.utils.data as tdata
from mmdet3d.core import LiDARInstance3DBoxes, Box3DMode
from .builder import DATASETS

from ..datasets.aimotive_.data_loader import DataLoader, DataItem
from ..datasets.aimotive_.sequence import Sequence
from ..datasets.aimotive_.aimotive_eval import AiMotiveEval
from ..datasets.aimotive_.utils import MAPCalculator
from ..datasets.aimotive_.custom_utils import transform_path, debug_frames
from .custom_3d import Custom3DDataset
import mmcv

point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]


@DATASETS.register_module()
class AiMotiveDataset(Custom3DDataset):  # inherit from Custom3D (nuscenes)
    """
    Multimodal Autonomous Driving dataset.
    The dataset consists of four cameras, two radars, one lidar sensor, and corresponding
    3D bounding box annotations of dynamic objects.

    Attributes:
        dataset_index: a list of keyframe paths
        data_loader: a DataLoader class for loading multimodal sensor data.
    """

    CLASSES = (
        "car",
        "truck",
        "trailer",
        "bus",
        "construction_vehicle",
        "bicycle",
        "motorcycle",
        "pedestrian",
        "traffic_cone",
        "barrier",
    )

    ErrNameMapping = {
        "trans_err": "mATE",
        "scale_err": "mASE",
        "orient_err": "mAOE",
        "vel_err": "mAVE",
        "attr_err": "mAAE",
    }

    def __init__(
        self,
        ann_file=None,
        pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
        pipeline=None,  # none (debug mode)
        data_root="data/aiMotive",  # none (debug mode)
        classes=None,  # none (debug mode)
        use_cam=True,
        use_lidar=True,
        use_radar=True,
        modality=None,  # none (debug mode)
        box_type_3d="LiDAR",
        filter_empty_gt=True,
        test_mode=True,
        eval_version="detection_cvpr_2019",
        use_valid_flag=False,
        img_info_prototype="bevdet4d",  # none (debug mode)
        multi_adj_frame_id_cfg=(1, 1 + 1, 1),  # none (debug mode)
        ego_cam="F_MIDLONGRANGECAM_CL",
        stereo=False,
        split="train",
        eval_odd="all",
        look_back=0,
        look_forward=0,
        bda_aug_conf=None,  # none (debug mode)
        model_params=None,
        debug_mode=False,
    ):
        """
        Args:
            root_dir: path to the dataset
            split: data split, either train or val
        """
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            pipeline=pipeline,
            classes=classes,
            modality=modality,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
        )
        self.save_dir = "save_path/"
        self.split = split
        self.eval_odd = eval_odd
        if debug_mode:
            self.dataset_index = debug_frames
        else:
            self.dataset_index = self.get_frames(
                data_root, split, look_back, look_forward
            )
        self.ego_cam = ego_cam
        self.eval_version = eval_version
        self.use_valid_flag = use_valid_flag

        self.data_loader = DataLoader(
            self.dataset_index,
            split,
            pc_range,
            use_cam,
            use_lidar,
            use_radar,
            look_back,
            look_forward,
            collate_fn=collate_aim,
        )
        self.bda_aug_conf = bda_aug_conf
        self.use_cam = use_cam
        self.use_lidar = use_lidar
        self.img_info_prototype = img_info_prototype
        self.multi_adj_frame_id_cfg = multi_adj_frame_id_cfg
        self.stereo = stereo
        self.model_params = model_params
        self.eval_detection_configs = config_factory(self.eval_version)
        self.map_calculator = MAPCalculator()
        Custom3DDataset._set_group_flag(self)

    def __len__(self):
        return len(self.dataset_index)

    def __getitem__(self, idx):
        """Get item from infos according to the given index.

        Returns:
            dict: Data dictionary of the corresponding index.
        """
        try:
            if self.test_mode:
                return self.prepare_test_data(idx)
            while True:
                data = self.prepare_train_data(idx)
                if data is None:
                    idx = self._rand_another(idx)
                    continue
                return data
        except Exception as e:
            # Here you can log the exception or handle it as needed
            print(f"An error occurred at index {idx}: {e}")
            # Optionally, re-raise the exception if you want it to be handled further up the call stack
            raise e

    def sample_bda_augmentation(self):
        """Generate bev data augmentation values based on bda_config."""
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
    def get_sample(self, path: str):
        for _ in range(30):
            try:
                out, _ = self.data_loader[path]
                break
            except Exception as e:
                print(
                    f"Error while loading file {path}. Exception: {type(e).__name__}, Message: {e}"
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

            new_img = torch.cat(
                [
                    new_img,
                    torch.ones(*new_img.shape[1:]).unsqueeze(0)
                    * out.camera_data.timestamp,
                ]
            )

            extrinsic = torch.Tensor(camera.camera_params.extrinsic)
            sensor2ego = torch.linalg.inv(extrinsic)
            intrinsic = torch.Tensor(camera.camera_params.intrinsic)

            images.append(new_img)
            extrinsics.append(extrinsic)
            intrinsics.append(intrinsic)
            sensor2egos.append(sensor2ego)

        images = torch.stack(images)
        extrinsics = torch.stack(extrinsics)
        sensor2egos = torch.stack(sensor2egos)
        intrinsics = torch.stack(intrinsics)
        objects = out.annotations.objects

        bda_mat = torch.eye(4)
        return collate_aim(
            (
                images,
                point_cloud,
                extrinsics,
                sensor2egos,
                intrinsics,
                objects,
                bda_mat,
                path,
            )
        )

    def get_cat_ids(self, idx):
        """Get category distribution of single scene.

        Args:
            idx (int): Index of the data_info.

        Returns:
            dict[list]: for each category, if the current scene
                contains such boxes, store a list containing idx,
                otherwise, store empty list.
        """
        info = self.data_infos[idx]
        if self.use_valid_flag:
            mask = info["valid_flag"]
            gt_names = set(info["gt_names"][mask])
        else:
            gt_names = set(info["gt_names"])

        cat_ids = []
        for name in gt_names:
            if (
                name != "car"
                and name != "truck/bus"
                and name != "pedestrian"
                and name != "motorcycle"
            ):
                print(name)
            if name in self.CLASSES:
                cat_ids.append(self.cat2id[name])
            else:
                print(name)
                cat_ids.append(4)  # other
        return cat_ids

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

                for frame in sequence_frames:
                    if frame.endswith("frame_0010976.json"):
                        print(frame)

                # this frame is missing the right camera image, better omit it.
                sequence_frames = [
                    frame
                    for frame in sequence_frames
                    if not frame.endswith("frame_0010976.json")
                ]

                data_paths.extend(sequence_frames)

        return data_paths

    def _set_group_flag(self):
        pass

    def load_annotations(self, ann_file):
        """Load annotations from ann_file.

        Args:
            ann_file (str): Path of the annotation file.

        Returns:
            list[dict]: List of annotations sorted by timestamps.
        """
        data = mmcv.load(ann_file, file_format="pkl")
        data_infos = list(sorted(data["infos"], key=lambda e: e["timestamp"]))
        self.metadata = data["metadata"]
        self.version = self.metadata["version"]
        return data_infos

    def get_data_info(self, index):
        """Get data info according to the given index.

        Args:
            index (int): Index of the sample data to get.

        Returns:
            dict: Data information that will be passed to the data
                preprocessing pipelines. It includes the following keys:

                - sample_idx (str): Sample index.
                - pts_filename (str): Filename of point clouds.
                - sweeps (list[dict]): Infos of sweeps.
                - timestamp (float): Sample timestamp.
                - img_filename (str, optional): Image filename.
                - lidar2img (list[np.ndarray], optional): Transformations
                    from lidar to different cameras.
                - ann_info (dict): Annotation info.
        """
        info = self.data_infos[index]
        # standard protocol modified from SECOND.Pytorch
        input_dict = dict(
            sample_idx=info["token"],
            pts_filename=info["lidar_path"],
            sweeps=info["sweeps"],
            timestamp=info["timestamp"] / 1e6,
        )
        if "ann_infos" in info:
            input_dict["ann_infos"] = info["ann_infos"]
        if self.modality["use_camera"]:
            if self.img_info_prototype == "mmcv":
                image_paths = []
                lidar2img_rts = []
                for cam_type, cam_info in info["cams"].items():
                    image_paths.append(cam_info["data_path"])
                    # obtain lidar to image transformation matrix
                    lidar2cam_r = np.linalg.inv(cam_info["sensor2lidar_rotation"])
                    lidar2cam_t = cam_info["sensor2lidar_translation"] @ lidar2cam_r.T
                    lidar2cam_rt = np.eye(4)
                    lidar2cam_rt[:3, :3] = lidar2cam_r.T
                    lidar2cam_rt[3, :3] = -lidar2cam_t
                    intrinsic = cam_info["cam_intrinsic"]
                    viewpad = np.eye(4)
                    viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
                    lidar2img_rt = viewpad @ lidar2cam_rt.T
                    lidar2img_rts.append(lidar2img_rt)

                input_dict.update(
                    dict(
                        img_filename=image_paths,
                        lidar2img=lidar2img_rts,
                    )
                )

                if not self.test_mode:
                    annos = self.get_ann_info(index)
                    input_dict["ann_info"] = annos
            else:
                assert "bevdet" in self.img_info_prototype
                input_dict.update(dict(curr=info))
                if "4d" in self.img_info_prototype:
                    info_adj_list = self.get_adj_info(info, index)
                    input_dict.update(dict(adjacent=info_adj_list))
        return input_dict

    def get_adj_info(self, info, index):
        info = self.data_infos[index]
        info_adj_list = []
        info_adj_list = self.find_adjacent_data_info(info["frame_path"])
        if len(info_adj_list) == 0:
            return [info]
        else:
            return info_adj_list

    def find_adjacent_data_info(self, current_path):
        scene = current_path.split("/")[current_path.split("/").index("aiMotive") + 3]

        frame_id_str = current_path.split("/")[-1].split("_")[-1].split(".")[0]
        try:
            current_id = int(frame_id_str)
        except ValueError:
            return []

        adj_id_list = list(range(*self.multi_adj_frame_id_cfg))
        if self.stereo:
            adj_id_list.append(self.multi_adj_frame_id_cfg[1])

        adjacent_frames_info = []

        for offset in adj_id_list:
            adjacent_id = max(current_id - offset, 0)  # Ensure not to go below zero
            adjacent_frame_id_str = str(adjacent_id).zfill(len(frame_id_str))
            adjacent_path = current_path.replace(frame_id_str, adjacent_frame_id_str)

            # Check if the adjacent path exists in the list and is in the same scene
            if (
                any(info["frame_path"] == adjacent_path for info in self.data_infos)
                and scene in adjacent_path
            ):
                adjacent_frame_info = next(
                    info
                    for info in self.data_infos
                    if info["frame_path"] == adjacent_path
                )
                adjacent_frames_info.append(adjacent_frame_info)

        return adjacent_frames_info

    def evaluate(
        self,
        results,
        prefix="test",
        jsonfile_prefix=None,
        save_name="results_aim.json",
        eval_mode="aimotive",
        out_dir=None,
        result_names=["pts_bbox"],
        show=False,
        pipeline=None,
        **eval_kwargs,
    ):
        """Evaluation in AiMotive protocol

        Args: TBD
        Returns: TBD
        """
        if eval_mode == "aimotive":
            model = eval_kwargs["model"]
            data_loader = eval_kwargs["data_loader"]
            prog_bar = mmcv.ProgressBar(len(self))
            model.eval()
            for batch_idx, batch in enumerate(data_loader):
                if isinstance(batch["img_metas"], list):
                    frame_path = self.find_path_with_frame_id(
                        self.dataset_index,
                        batch["img_metas"][0].data[0][0]["sample_idx"],
                    )
                    gt_boxes = [batch["gt_bboxes_3d"][0].data[0][0].tensor]
                    gt_labels = [batch["gt_labels_3d"][0].data[0][0]]
                    img_metas = img_metas = [
                        {
                            "path": transform_path(
                                batch["img_metas"][0].data[0][0]["pts_filename"]
                            ),
                            "box_type_3d": LiDARInstance3DBoxes,
                        }
                    ]
                else:
                    frame_path = self.find_path_with_frame_id(
                        self.dataset_index, batch["img_metas"].data[0][0]["sample_idx"]
                    )
                    gt_boxes = [batch["gt_bboxes_3d"].data[0][0].tensor]
                    gt_labels = [batch["gt_labels_3d"].data[0][0]]
                    img_metas = img_metas = [
                        {
                            "path": transform_path(
                                batch["img_metas"].data[0][0]["pts_filename"]
                            ),
                            "box_type_3d": LiDARInstance3DBoxes,
                        }
                    ]

                with torch.no_grad():
                    preds = model(return_loss=False, rescale=True, **batch)

                # no need as bevdet already extracts the boxes, conf_scores, and labels.
                # if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                #     results = self.model.module.get_bboxes(preds, img_metas)
                # else:
                #     # get_bboxes might not be defined for bevdet
                #     results = model.pts_bbox_head.get_bboxes(preds, img_metas)

                results = [list(pred["pts_bbox"].values()) for pred in preds]

                result_list = [
                    [
                        r[0].tensor.cpu().detach().numpy(),
                        r[1].cpu().detach().numpy(),
                        r[2].cpu().detach().numpy(),
                    ]
                    for r in results
                ]
                gt_boxes_cpu = list(map(lambda x: x.cpu().detach().numpy(), gt_boxes))
                gt_labels_cpu = list(map(lambda x: x.cpu().detach().numpy(), gt_labels))

                target_list = [
                    [gt_box, gt_label]
                    for gt_box, gt_label in zip(gt_boxes_cpu, gt_labels_cpu)
                ]

                self.map_calculator.update(
                    target_list,
                    result_list,
                    [img_meta["path"] for img_meta in img_metas],
                )
                if prefix == "test":
                    result_dict = self.result_list_to_dict(result_list)

                    out = list(map(self.pred_dict_to_aimotive_dict, result_dict))
                    self.save_results(out, img_metas)

                # # not sure why this is needed but the centerpoint head requires this format.
                # gt_boxes = [
                #     LiDARInstance3DBoxes(gt_boxes[0], box_dim=9)
                # ]  # only one sample in a batch for now.

                prog_bar.update()
            eval_output_dict = self.map_calculator.compute_bev(
                iou_thr=0.3, x_range=point_cloud_range[3]
            )
            print(eval_output_dict)

            self.map_calculator.reset()
        else:
            print("evaluating nus way")
            result_files, tmp_dir = self.format_results(
                results, jsonfile_prefix, save_name
            )
            if isinstance(result_files, dict):
                results_dict = dict()
                for name in result_names:
                    print("Evaluating bboxes of {}".format(name))
                    ret_dict = self._evaluate_single(result_files[name])
                results_dict.update(ret_dict)
            elif isinstance(result_files, str):
                results_dict = self._evaluate_single(result_files)
            if tmp_dir is not None:
                tmp_dir.cleanup()
            if show or out_dir:
                self.show(results, out_dir, show=show, pipeline=pipeline)
        return results_dict

    def _evaluate_single(
        self, result_path, logger=None, metric="bbox", result_name="pts_bbox"
    ):
        """Evaluation for a single model in nuScenes protocol.

        Args:
            result_path (str): Path of the result file.
            logger (logging.Logger | str, optional): Logger used for printing
                related information during evaluation. Default: None.
            metric (str, optional): Metric name used for evaluation.
                Default: 'bbox'.
            result_name (str, optional): Result name in the metric prefix.
                Default: 'pts_bbox'.

        Returns:
            dict: Dictionary of evaluation details.
        """
        from nuscenes import NuScenes
        from nuscenes.eval.detection.evaluate import NuScenesEval

        output_dir = osp.join(*osp.split(result_path)[:-1])
        aim = AiMotive(
            "data/aiMotive", [-50, -50, -5, 50, 50, 3], split="val", use_debug=False
        )
        eval_set_map = {
            "v1.0-mini": "mini_val",
            "v1.0-trainval": "val",
        }

        aim_eval = AiMotiveEval(
            aim,
            config=self.eval_detection_configs,
            result_path=result_path,
            eval_set="val",
            output_dir=output_dir,
            verbose=False,
        )

        aim_eval.main(render_curves=False)

        # record metrics
        metrics = mmcv.load(osp.join(output_dir, "metrics_summary.json"))
        detail = dict()
        metric_prefix = f"{result_name}_NuScenes"
        for name in self.CLASSES:
            for k, v in metrics["label_aps"][name].items():
                val = float("{:.4f}".format(v))
                detail["{}/{}_AP_dist_{}".format(metric_prefix, name, k)] = val
            for k, v in metrics["label_tp_errors"][name].items():
                val = float("{:.4f}".format(v))
                detail["{}/{}_{}".format(metric_prefix, name, k)] = val
            for k, v in metrics["tp_errors"].items():
                val = float("{:.4f}".format(v))
                detail["{}/{}".format(metric_prefix, self.ErrNameMapping[k])] = val

        detail["{}/NDS".format(metric_prefix)] = metrics["nd_score"]
        detail["{}/mAP".format(metric_prefix)] = metrics["mean_ap"]
        return detail

    def format_results(
        self, results, jsonfile_prefix=None, save_name="results_aim.json"
    ):
        """Format the results to json (standard format for COCO evaluation).

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str): The prefix of json files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.

        Returns:
            tuple: Returns (result_files, tmp_dir), where `result_files` is a
                dict containing the json filepaths, `tmp_dir` is the temporal
                directory created for saving json files when
                `jsonfile_prefix` is not specified.
        """
        assert isinstance(results, list), "results must be a list"
        assert len(results) == len(
            self
        ), "The length of results is not equal to the dataset len: {} != {}".format(
            len(results), len(self)
        )

        if jsonfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            jsonfile_prefix = osp.join(tmp_dir.name, "results")
        else:
            tmp_dir = None

        # currently the output prediction results could be in two formats
        # 1. list of dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...)
        # 2. list of dict('pts_bbox' or 'img_bbox':
        #     dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...))
        # this is a workaround to enable evaluation of both formats on nuScenes
        # refer to https://github.com/open-mmlab/mmdetection3d/issues/449
        if not ("pts_bbox" in results[0] or "img_bbox" in results[0]):
            result_files = self._format_bbox(results, jsonfile_prefix, save_name)
        else:
            # should take the inner dict out of 'pts_bbox' or 'img_bbox' dict
            result_files = dict()
            for name in results[0]:
                print(f"\nFormating bboxes of {name}")
                results_ = [out[name] for out in results]
                tmp_file_ = osp.join(jsonfile_prefix, name)
                result_files.update(
                    {name: self._format_bbox(results_, tmp_file_, save_name)}
                )
        return result_files, tmp_dir

    def _format_bbox(self, results, jsonfile_prefix=None, save_name="results_aim.json"):
        """Convert the results to the standard format.

        Args:
            results (list[dict]): Testing results of the dataset.
            jsonfile_prefix (str): The prefix of the output jsonfile.
                You can specify the output directory/filename by
                modifying the jsonfile_prefix. Default: None.

        Returns:
            str: Path of the output json file.
        """
        nusc_annos = {}
        mapped_class_names = self.CLASSES

        print("Start to convert detection format...")
        for sample_id, det in enumerate(mmcv.track_iter_progress(results)):
            boxes = det["boxes_3d"].tensor.numpy()
            scores = det["scores_3d"].numpy()
            labels = det["labels_3d"].numpy()
            sample_token = self.data_infos[sample_id]["token"]

            trans = self.data_infos[sample_id]["cams"][self.ego_cam][
                "ego2global_translation"
            ]
            rot = self.data_infos[sample_id]["cams"][self.ego_cam][
                "ego2global_rotation"
            ]
            rot = pyquaternion.Quaternion(rot)
            annos = list()
            for i, box in enumerate(boxes):
                name = mapped_class_names[labels[i]]
                center = box[:3]
                wlh = box[[4, 3, 5]]
                box_yaw = box[6]
                box_vel = box[7:].tolist()
                box_vel.append(0)
                quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box_yaw)
                nusc_box = NuScenesBox(center, wlh, quat, velocity=box_vel)
                nusc_box.rotate(rot)
                nusc_box.translate(trans)

                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=nusc_box.center.tolist(),
                    size=nusc_box.wlh.tolist(),
                    rotation=nusc_box.orientation.elements.tolist(),
                    velocity=nusc_box.velocity[:2],
                    detection_name=name,
                    detection_score=float(scores[i]),
                )
                annos.append(nusc_anno)
            # other views results of the same frame should be concatenated
            if sample_token in nusc_annos:
                nusc_annos[sample_token].extend(annos)
            else:
                nusc_annos[sample_token] = annos
        nusc_submissions = {
            "meta": self.modality,
            "results": nusc_annos,
        }

        mmcv.mkdir_or_exist(jsonfile_prefix)
        res_path = osp.join(jsonfile_prefix, save_name)
        print("Results writes to", res_path)
        mmcv.dump(nusc_submissions, res_path)
        return res_path

    def find_path_with_frame_id(self, paths, frame_id):
        # Add '.json' to the frame_id to get the file name to look for.
        target_file = f"{frame_id}.json"

        # Filter the list of paths to find the one that ends with the target file name.
        for path in paths:
            if path.endswith(target_file):
                return path  # Return the path if found

        # If no path ends with the target file name, return None or raise an exception.
        return None

    def result_list_to_dict(self, result_list):
        new_result_list = list()
        for result_per_sample in result_list:
            result_per_sample_dict = {
                "pred_boxes": result_per_sample[0],
                "pred_scores": result_per_sample[1],
                "pred_labels": result_per_sample[2],
            }
            new_result_list.append(result_per_sample_dict)
        return new_result_list

    def pred_dict_to_aimotive_dict(self, pred_dict):
        out_dict = dict()
        out_dict["CapturedObjects"] = list()

        pred = pred_dict["pred_boxes"]
        scores = pred_dict["pred_scores"]
        classes = [self.CLASSES[c] for c in pred_dict["pred_labels"]]

        for obj_pred, obj_score, obj_class in zip(pred, scores, classes):
            obj = dict()
            obj["BoundingBox3D Origin X"] = float(obj_pred[0])
            obj["BoundingBox3D Origin Y"] = float(obj_pred[1])
            obj["BoundingBox3D Origin Z"] = float(obj_pred[2]) + (
                float(obj_pred[5]) / 2
            )
            obj["BoundingBox3D Extent X"] = float(obj_pred[3])
            obj["BoundingBox3D Extent Y"] = float(obj_pred[4])
            obj["BoundingBox3D Extent Z"] = float(obj_pred[5])

            quat = Rotation.from_euler("z", [obj_pred[6]], degrees=False).as_quat()
            obj["BoundingBox3D Relative Velocity X"] = float(obj_pred[7])
            obj["BoundingBox3D Relative Velocity Y"] = float(obj_pred[8])
            obj["BoundingBox3D Relative Velocity Z"] = 0

            obj["BoundingBox3D Orientation Quat X"] = float(quat[0][0])
            obj["BoundingBox3D Orientation Quat Y"] = float(quat[0][1])
            obj["BoundingBox3D Orientation Quat Z"] = float(quat[0][2])
            obj["BoundingBox3D Orientation Quat W"] = float(quat[0][3])

            obj["ObjectType"] = obj_class
            obj["Score"] = float(obj_score)

            out_dict["CapturedObjects"].append(obj)

        return out_dict

    def save_results(self, results, img_metas):
        for img_meta, result in zip(img_metas, results):
            save_path = img_meta["path"].replace(self.data_root, str(self.save_dir))
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(result, f)

    def get_targets_and_detection_loss(self, gt_boxes, gt_labels, preds, model):
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            targets = model.module.get_targets(gt_boxes, gt_labels)
            detection_loss = model.module.loss(targets, preds)
        else:
            targets = model.module.pts_bbox_head.get_targets(gt_boxes, gt_labels)
            detection_loss = model.module.pts_bbox_head.loss(targets, preds)
        return detection_loss, targets


def collate_aim(items: List[Tuple[DataItem, np.ndarray]]):
    if isinstance(items, tuple):
        items = [items]
    images = list()
    intrinsics = list()
    sensor2egos = list()
    all_boxes = list()
    all_labels = list()
    paths = list()
    pointclouds = list()
    bda_mats = list()
    extrinsics = list()

    for (
        image,
        point_cloud,
        extrinsic,
        sensor2ego,
        intrinsic,
        objects,
        bda_mat,
        path,
    ) in items:
        image = image.unsqueeze(0)
        sensor2ego = sensor2ego.unsqueeze(0)
        extrinsic = extrinsic.unsqueeze(0)
        intrinsic = intrinsic.unsqueeze(0)

        images.append(image)
        sensor2egos.append(sensor2ego)
        intrinsics.append(intrinsic)
        pointclouds.append(point_cloud)
        paths.append(path)
        bda_mats.append(bda_mat)
        extrinsics.append(extrinsic)

        if len(objects) > 0:
            gt_boxes = objects[:, 0:9]
            gt_labels = objects[:, 9]

            all_boxes.append(gt_boxes.float())
            all_labels.append(gt_labels.long())
        else:
            all_boxes.append(torch.zeros((0, 9)))
            all_labels.append(
                torch.zeros(
                    0,
                )
            )

    images = torch.stack(images)
    sensor2egos = torch.stack(sensor2egos)
    extrinsics = torch.stack(extrinsics)
    intrinsics = torch.stack(intrinsics)
    bda_mats = torch.stack(bda_mats)
    pointclouds = torch.stack(pointclouds)

    mats = {
        "sensor2ego_mats": sensor2egos,
        "extrinsics": extrinsics,
        "intrin_mats": intrinsics,
        "bda_mat": bda_mats,
    }

    img_metas = [{"path": path, "box_type_3d": LiDARInstance3DBoxes} for path in paths]

    return images, mats, img_metas, pointclouds, all_boxes, all_labels


if __name__ == "__main__":
    data_root = Path("/s/home/gabor.nemeth/repos/OpenPCDet/data/custom")
    root_directory = "/h/aimotive_dataset/"
    train_dataset = AiMotiveDataset(root_directory, split="train")
    loader = tdata.DataLoader(
        train_dataset, batch_size=2, shuffle=True, collate_fn=collate_aim
    )
    for d in loader:
        print(d)
        a = d


def get_depth_labels(images, mats, pointclouds):
    depth_labels = list()

    batch_extrinsics = mats["extrinsics"]
    batch_intrinsics = mats["intrin_mats"]
    bda_mats = mats["bda_mat"]

    for (
        bda_mat,
        cam_sweep_images,
        cam_sweep_extrinsics,
        cam_sweep_intrinsics,
        pointcloud,
    ) in zip(bda_mats, images, batch_extrinsics, batch_intrinsics, pointclouds):
        for sweep_images, sweep_extrinsics, sweep_intrinsics in zip(
            cam_sweep_images, cam_sweep_extrinsics, cam_sweep_intrinsics
        ):
            for extrinsic, intrinsic, image in zip(
                sweep_extrinsics, sweep_intrinsics, sweep_images
            ):
                pointcloud_not_augmented = pointcloud.clone()
                pointcloud_not_augmented[:, :3] = (
                    pointcloud_not_augmented[:, :3]
                    @ torch.linalg.inv(bda_mat[:3, :3]).T
                )

                depth_image = get_depth_image(
                    extrinsic, image, intrinsic, pointcloud_not_augmented
                )
                depth_labels.append(depth_image.unsqueeze(0))

    depth_labels = torch.stack(depth_labels).unsqueeze(1)
    B, S, C, _, H, W = images.shape
    depth_labels = depth_labels.reshape(B, S * C, H, W)
    depth_labels_downsampled = get_downsampled_gt_depth(depth_labels, 16, None, 409)
    return depth_labels_downsampled


def get_depth_image(extrinsic, image, intrinsic, pointcloud):
    points = torch.ones_like(pointcloud[:, 0:4])
    points[:, 0:3] = pointcloud[:, 0:3]
    points = points.T
    points = extrinsic @ points
    depths = points[2, :]
    points_projected = intrinsic @ points
    points_projected = points_projected / points_projected[2:3, :]
    mask = torch.ones_like(depths, dtype=torch.bool)
    mask = torch.logical_and(mask, depths > 1.0)
    mask = torch.logical_and(mask, points_projected[0, :] > 1)
    mask = torch.logical_and(mask, points_projected[0, :] < image.shape[2] - 1)
    mask = torch.logical_and(mask, points_projected[1, :] > 1)
    mask = torch.logical_and(mask, points_projected[1, :] < image.shape[1] - 1)
    points_projected = points_projected[:, mask]
    depths = depths[mask]
    points_projected = points_projected.to(torch.long)
    depth_map = torch.zeros_like(image)[0]
    depth_map[points_projected[1], points_projected[0]] = depths

    return depth_map


def get_downsampled_gt_depth(gt_depths, downsample_factor, dbound, depth_channels):
    """
    Input:
        gt_depths: [B, N, H, W]
    Output:
        gt_depths: [B*N*h*w, d]
    """
    B, N, H, W = gt_depths.shape
    gt_depths = gt_depths.view(
        B * N,
        H // downsample_factor,
        downsample_factor,
        W // downsample_factor,
        downsample_factor,
        1,
    )
    gt_depths = gt_depths.permute(0, 1, 3, 5, 2, 4).contiguous()
    gt_depths = gt_depths.view(-1, downsample_factor * downsample_factor)
    # gt_depths_tmp = gt_depths.mean(-1).mean(-1)
    gt_depths_tmp = torch.where(
        gt_depths == 0.0, 1e5 * torch.ones_like(gt_depths), gt_depths
    )
    # Is taking the minimum point valid?
    gt_depths = torch.min(gt_depths_tmp, dim=-1).values
    gt_depths = gt_depths.view(B * N, H // downsample_factor, W // downsample_factor)

    # gt_depths = (gt_depths -
    #              (dbound[0] - dbound[2])) / dbound[2]
    gt_depths = torch.where(
        # let's try and remove the uppder bound
        (gt_depths < depth_channels) & (gt_depths >= 0.0),
        #    (gt_depths >= 0.0),
        gt_depths,
        torch.zeros_like(gt_depths),
    )
    gt_depths = F.one_hot(gt_depths.long(), num_classes=409)  # fucking randomly set, ()
    return gt_depths.float()


def normalize_images(sweep_imgs):
    sweep_imgs = torchvision.transforms.Normalize(
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    )(sweep_imgs[:, :, :, :3, ...] / 255.0)
    return sweep_imgs
