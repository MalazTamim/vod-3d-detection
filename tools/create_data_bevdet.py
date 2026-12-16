# Copyright (c) OpenMMLab. All rights reserved.
import pickle

import numpy as np
from nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
import argparse
from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.datasets.aimotive import AiMotive
from mmdet3d.datasets.view_of_delft import ViewOfDelft
import torch
import mmcv
import uuid
from os import path as osp
import uuid
from scipy.spatial.transform import Rotation as R
from mmdet3d.datasets.aimotive_.custom_utils import (
    get_ego2global,
    matrix_to_translation_quaternion,
    get_scene_id,
    get_frame_id,
    scipy_to_nuscenes,
    visualize_transforms,
    translation_quaternion_to_matrix,
    combine_scene_with_frame_id,
    get_gt_boxes_array,
    get_gt_labels_array,
    transform_kitti_boxes,
    CLASS_MAPPING
)
import re

from tools.data_converter import nuscenes_converter as nuscenes_convertcer

point_cloud_range = [-110, -51.2, -5.0, 110, 51.2, 3.0]

map_name_from_general_to_detection = {
    "Car": "Car",
    "Pedestrian": "Pedestrian",    
    "Cyclist": "Cyclist",
    "bicycle": "ignore",
    "truck": "ignore",
    "rider": "ignore",
    "bicycle_rack": "ignore",
    "ride_other": "ignore",
    "vehicle_other": "ignore",
    "motor": "ignore",
    "moped_scooter": "ignore",
    "ride_uncertain": "ignore",
    "human_depiction": "ignore",
    "DontCare": "ignore",
  
}
classes = [
    "Car",
    "Pedestrian",
    "Cyclist"
    # "Pedestrian",
    # "Cyclist",
    # "Car"
]

CAMS = [
    "F_MIDLONGRANGECAM_CL",
    "B_MIDRANGECAM_C",
    "M_FISHEYE_L",
    "M_FISHEYE_R",
]


def parse_args():
    parser = argparse.ArgumentParser(description="create pkl file for aiMotive")

    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="data set version (train or val)",
    )

    parser.add_argument(
        "--root-path",
        type=str,
        default="data/view_of_delft_PUBLIC",
    )

    parser.add_argument(
        "--extra-tag",
        type=str,
        default="bevdetv2-view-of-delft",
    )

    parser.add_argument("--use-debug", action="store_true", help="Enable debug mode")

    args = parser.parse_args()
    return args

# def map_labels_to_numbers_vod(labels):
#     label_map = {
#         "Car": 1,
#         "Pedestrian":2,
#         "Cyclist": 3,
#         "bicycle": 4, 
#         "ride_other": 4,        
#         "truck": 4,
#         "rider": 4,
#         "bicycle_rack": 4,
#         "ride_other": 4,
#         "vehicle_other": 4,
#         "motor": 4,
#         "moped_scooter": 4,
#         "ride_uncertain": 4,
#         "human_depiction":4,
#         "DontCare":4

#     }
#     return np.array([label_map[label] for label in labels])

def map_labels_to_numbers_vod(labels):
    label_map = {
        "Car": 0,
        "Pedestrian": 1,
        "Cyclist": 2,

        # "Pedestrian": 0,
        # "Cyclist": 1,
        # "Car": 2,



        "ride_other": 3,
        "bicycle": 4,
        "truck": 5,
        "rider": 6,
        "bicycle_rack": 7,
        "ride_other": 8,
        "vehicle_other": 9,
        "motor": 10,
        "moped_scooter": 11,
        "ride_uncertain": 12,
        "human_depiction":13,
        "DontCare":14

    }
    return np.array([label_map[label] for label in labels])

# def get_gt(info):
#     """Generate gt labels from info.

#     Args:
#         info(dict): Infos needed to generate gt labels.

#     Returns:
#         Tensor: GT bboxes.
#         Tensor: GT labels.
#     """
#     ego2global_rotation = info["cams"]["CAM_FRONT"]["ego2global_rotation"]
#     ego2global_translation = info["cams"]["CAM_FRONT"]["ego2global_translation"]
#     trans = -np.array(ego2global_translation)
#     rot = Quaternion(ego2global_rotation).inverse
#     gt_boxes = list()
#     gt_labels = list()
#     for ann_info in info["ann_infos"]:
#         # Use ego coordinate.
#         if (
#             map_name_from_general_to_detection[ann_info["category_name"]] not in classes
#             or ann_info["num_lidar_pts"] + ann_info["num_radar_pts"] <= 0
#         ):
#             continue
#         box = Box(
#             ann_info["translation"],
#             ann_info["size"],
#             Quaternion(ann_info["rotation"]),
#             velocity=ann_info["velocity"],
#         )
#         box.translate(trans)
#         box.rotate(rot)
#         box_xyz = np.array(box.center)
#         box_dxdydz = np.array(box.wlh)[[1, 0, 2]]
#         box_yaw = np.array([box.orientation.yaw_pitch_roll[0]])
#         box_velo = np.array(box.velocity[:2])
#         gt_box = np.concatenate([box_xyz, box_dxdydz, box_yaw, box_velo])
#         gt_boxes.append(gt_box)
#         gt_labels.append(
#             classes.index(map_name_from_general_to_detection[ann_info["category_name"]])
#         )
#     return gt_boxes, gt_labels


# def nuscenes_data_prep(root_path, info_prefix, version, max_sweeps=10):
#     """Prepare data related to nuScenes dataset.

#     Related data consists of '.pkl' files recording bapc_rangesic infos,
#     2D annotations and groundtruth database.

#     Args:
#         root_path (str): Path of dataset root.
#         info_prefix (str): The prefix of info filenames.
#         version (str): Dataset version.
#         max_sweeps (int, optional): Number of input consecutive frames.
#             Default: 10
#     """
#     nuscenes_converter.create_nuscenes_infos(
#         root_path, info_prefix, version=version, max_sweeps=max_sweeps
#     )

#     dataroot = "./data/nuscenes/"
#     nuscenes = NuScenes(nuscenes_version, dataroot)
#     for set in ["train", "val"]:
#         dataset = pickle.load(
#             open("./data/nuscenes/%s_infos_%s.pkl" % (extra_tag, set), "rb")
#         )
#         for id in range(len(dataset["infos"])):
#             if id % 10 == 0:
#                 print("%d/%d" % (id, len(dataset["infos"])))
#             info = dataset["infos"][id]
#             # get sweep adjacent frame info
#             sample = nuscenes.get("sample", info["token"])
#             ann_infos = list()
#             for ann in sample["anns"]:
#                 ann_info = nuscenes.get("sample_annotation", ann)
#                 velocity = nuscenes.box_velocity(ann_info["token"])
#                 if np.any(np.isnan(velocity)):
#                     pc_range
#                 ann_infos.append(ann_info)
#             dataset["infos"][id]["ann_infos"] = ann_infos
#             dataset["infos"][id]["ann_infos"] = get_gt(dataset["infos"][id])
#             dataset["infos"][id]["scene_token"] = sample["scene_token"]

#             scene = nuscenes.get("scene", sample["scene_token"])
#             dataset["infos"][id]["occ_path"] = "./data/nuscenes/gts/%s/%s" % (
#                 scene["name"],
#                 info["token"],
#             )
#         with open("./data/nuscenes/%s_infos_%s.pkl" % (extra_tag, set), "wb") as fid:
#             pickle.dump(dataset, fid)


def collate_aim(items):
    images = list()
    intrinsics = list()
    sensor2egos = list()
    all_boxes = list()
    all_labels = list()
    paths = list()
    pointclouds = list()
    extrinsics = list()

    for (
        image,
        point_cloud,
        extrinsic,
        sensor2ego,
        intrinsic,
        objects,
        path,
        timestamp,
        cam_paths,
        camera_data,
        num_lidar_pts,
        num_radar_pts,
        RT_main_frame
    ) in items:
        image = image.unsqueeze(0)
        sensor2ego = sensor2ego.unsqueeze(0)
        extrinsic = extrinsic.unsqueeze(0)
        intrinsic = intrinsic.unsqueeze(0)

        images.append(image)
        sensor2ego[:, 0, 2, 3] += 0.0
        sensor2egos.append(sensor2ego)
        intrinsics.append(intrinsic)
        pointclouds.append(point_cloud)
        paths.append(path)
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
    # images = torch.stack(images)
    sensor2egos = torch.stack(sensor2egos)
    extrinsics = torch.stack(extrinsics)
    intrinsics = torch.stack(intrinsics)

    mats = {
        "sensor2ego_mats": sensor2egos,
        "extrinsics": extrinsics,
        "intrin_mats": intrinsics,
    }

    img_metas = [{"path": path, "box_type_3d": LiDARInstance3DBoxes} for path in paths]

    return (
        images,
        mats,
        img_metas,
        pointclouds,
        all_boxes,
        all_labels,
        timestamp,
        cam_paths,
        camera_data,
        num_lidar_pts,
        num_radar_pts,
        RT_main_frame
    )


# def create_cam_dict(
#     img_meta,
#     timestamp,
#     mats,
#     cam_paths,
#     camera_data,
#     ego2global_translation,
#     ego2global_rotation,
#     frame_token,
# ):
#     cam_dict_template = {
#         "data_path": "",
#         "type": "",
#         "sample_data_token": "",
#         "sensor2ego_translation": "",
#         "sensor2ego_rotation": "",
#         "ego2global_translation": ego2global_translation,
#         "ego2global_rotation": ego2global_rotation,
#         "timestamp": timestamp,
#     }
#     cams = {}
#     for idx, cam_name in enumerate(CAMS):
#         intrinsic = mats["intrin_mats"][0, 0, idx, :3, :3].numpy()
#         cam_type = "_".join(cam_name.split("_")[:-1])
#         cam_info = cam_dict_template.copy()

#         # Determine the specific camera string to look for in cam_paths
#         if "FISHEYE_L" in cam_name:
#             cam_string = "FISHEYE_L"
#         elif "FISHEYE_R" in cam_name:
#             cam_string = "FISHEYE_R"
#         elif "F_MIDLONGRANGECAM_CL" in cam_name:
#             cam_string = "F_MIDLONGRANGECAM_CL"
#         elif "B_MIDRANGECAM_C" in cam_name:
#             cam_string = "B_MIDRANGECAM_C"
#         else:
#             cam_info["data_path"] = cam_paths[idx]  # Default assignment for other cams
#             continue

#         # Search for the correct data path
#         cam_info["data_path"] = next(path for path in cam_paths if cam_string in path)

#         cam_info["type"] = cam_type
#         cam_info["cam_intrinsic"] = intrinsic
#         cams[cam_name] = cam_info
#         (
#             sensor2ego_translation,
#             sensor2ego_quaternion,
#         ) = matrix_to_translation_quaternion(mats["sensor2ego_mats"][0, 0, idx, :, :])

#         cam_info["sensor2lidar_rotation"] = mats["sensor2ego_mats"][0, 0, idx, :3, :3]
#         cam_info["sensor2ego_translation"] = sensor2ego_translation
#         cam_info["sensor2ego_rotation"] = sensor2ego_quaternion
#         cam_info["sensor2lidar_translation"] = sensor2ego_translation

#         cams[cam_name] = cam_info
#         cam_info["sample_data_token"] = frame_token
#         cam_info["name"] = camera_data.items[idx].name
#         cam_info["camera_params"] = camera_data.items[idx].camera_params
#     return cams


def create_cam_dict_vod(data, ego2global_translation, ego2global_rotation, split):
    cam_dict_template = {
        "data_path": "",
        "type": "",
        "sample_data_token": "",
        "sensor2ego_translation": "",
        "sensor2ego_rotation": "",
        "ego2global_translation": ego2global_translation,
        "ego2global_rotation": ego2global_rotation,
    }
    CAMS = ["Front_Cam"]
    cams = {}
    for idx, cam_name in enumerate(CAMS):
        cam_info = cam_dict_template.copy()
        intrinsic = data.frame_transformations.camera_projection_matrix[:3, :3]

        # Search for the correct data path
        
        cam_info[
                "data_path"
            ] = f"{osp.join(data.kitti_locations.camera_dir, data.file_id)}.jpg"
        print(data.kitti_locations.camera_dir)
        
        
        cam_info["cam_intrinsic"] = intrinsic
        cams[cam_name] = cam_info
        (
            sensor2ego_translation,
            sensor2ego_quaternion,
        ) = matrix_to_translation_quaternion(data.frame_transformations.t_lidar_camera)
        #For LiDAR
        (
            sensor2elidar_translation,
            _,
        ) = matrix_to_translation_quaternion(data.frame_transformations.t_lidar_camera)

        cam_info["sensor2lidar_rotation"] = data.frame_transformations.t_lidar_camera[
            :3, :3
        ]
        cam_info["sensor2ego_translation"] = sensor2ego_translation
        cam_info["sensor2ego_rotation"] = sensor2ego_quaternion
        cam_info["sensor2lidar_translation"] = sensor2elidar_translation

        #For Radar
        # (
        #     sensor2radar_translation,
        #     _,
        # ) = matrix_to_translation_quaternion(data.frame_transformations.t_radar_camera)

        # cam_info["sensor2radar_rotation"] = data.frame_transformations.t_radar_camera[
        #     :3, :3
        # ]
        # cam_info["sensor2radar_translation"] = sensor2radar_translation

       

        cams[cam_name] = cam_info
        cam_info["sample_data_token"] = data.file_id
    return cams




def extract_radar_velocity(bin_file_path):
    
    radar_data = np.fromfile(bin_file_path, dtype=np.float32)    
    
    radar_data = radar_data.reshape(-1, 7) #[N*7]
    
    # Extract v_r_compensated values (the sixth column)
    v_r_compensated = radar_data[:, 5:7]
    print("radar_data shape",radar_data.shape)
    
    return v_r_compensated



def _fill_trainval_infos(dataset, split):
    import torch.utils.data as tdata

    infos = []

    if 1!=0:
        data_loader = tdata.DataLoader(
            dataset, shuffle=False, collate_fn=dataset.collate_vod, batch_size=1
        )
        
        # if split=="train":
        # repro: ImageSets relative to the dataset root instead of a hard-coded ./data path
        with open(osp.join(dataset.data_directory, "lidar/ImageSets/train.txt"), "r") as train_file:
                train_ids = train_file.read().splitlines()
                train_dataset_length = len(train_ids)

        with open(osp.join(dataset.data_directory, "lidar/ImageSets/val.txt"), "r") as val_file:
                val_ids = val_file.read().splitlines()
                val_dataset_length = len(val_ids)  

        if split == "train":
            dataset_length = train_dataset_length
            ids = train_ids
        elif split == "val":
            dataset_length = val_dataset_length
            ids = val_ids
        else:
            raise ValueError("Invalid split value. Use 'train' or 'val'.")
        # dataset_length = train_dataset_length +val_dataset_length
        # ids = train_ids+val_ids

        data_loader = tdata.DataLoader(
            dataset, shuffle=False, collate_fn=dataset.collate_vod, batch_size=1
        )

        prog_bar = mmcv.ProgressBar(dataset_length)
        for _, data in enumerate(data_loader):

            data = data[0]       

            frame_token = data.file_id

            if frame_token not in ids:
                continue
            # print (split)
            # if split=="train":
            #     print (split)
            lidar_path = f"{osp.join(data.kitti_locations.lidar_dir, data.file_id)}.bin"
            print("lidar_path:  ", lidar_path)
            


            print("data.kitti_locations.lidar_dir:      ",data.kitti_locations.lidar_dir)
            # return
            # radar_path = f"{osp.join(data.kitti_locations.radar_dir, data.file_id)}.bin"

            

            gt_boxes = get_gt_boxes_array(data.annotation.labels_dict)
            #For LiDAR
            gt_boxes = transform_kitti_boxes(
                gt_boxes, data.frame_transformations.t_lidar_camera
            )

            #For Radar
            # gt_boxes = transform_kitti_boxes(
            #     gt_boxes, data.frame_transformations.t_radar_camera
            # )
            print("gt_boxes.shape:  ",gt_boxes.shape)
            # print("gt_boxes:  ",gt_boxes)

            # gt_boxes = transform_kitti_boxes(gt_boxes, data.frame_transformations.t_lidar_odom)
            gt_labels = get_gt_labels_array(data.annotation.labels_dict)            
            print("gt_labels shape    : ", gt_labels.shape)
            print("gt_labels    : ", gt_labels)


            labels_nbs =  map_labels_to_numbers_vod(gt_labels) 
            print("labels_nbs :   ", labels_nbs)

            # Find indices where labels_nbs >= 4
            indices_to_remove = np.where(labels_nbs > 2)[0]
            print("indices_to_remove:   ", indices_to_remove)

            # Remove corresponding boxes and labels
            gt_boxes = np.delete(gt_boxes, indices_to_remove, axis=0)
            gt_labels = np.delete(gt_labels, indices_to_remove)

            print("Filtered gt_boxes shape:", gt_boxes.shape)
            print("Filtered gt_labels shape:", gt_labels.shape)

            # print("Filtered gt_boxes :", gt_boxes)
            print("Filtered gt_labels :", gt_labels)
            




            # v_r_compensated = extract_radar_velocity(radar_path)
            # print("gt_boxes_shape: ",gt_boxes.shape)
            # print("v_r_compensated_shape: ",v_r_compensated.shape)
            # print("frame_token: ",frame_token)
            # counter+=1
            # if counter==101:
            #     break
        #Radar2LiDAR
            print("t_lidar_radar")
            (
                radar2lidar_translation,
                _,
            ) = matrix_to_translation_quaternion(data.frame_transformations.t_lidar_radar)

            radar2lidar_rotation = data.frame_transformations.t_lidar_radar[
                :3, :3
            ]
            

            info = {
                "lidar_path": lidar_path,
                "radar_path": lidar_path.replace("lidar", "radar"),
                "radar2lidar_translation": radar2lidar_translation,
                "radar2lidar_rotation": radar2lidar_rotation,
                "token": frame_token,  # frame id will serve as a unique identifier to a sample data/prediction
                "sweeps": [],  # Sweeps are not provided in the aim dataset.
                "cams": create_cam_dict_vod(
                    data,
                    np.array([0, 0, 0.0]),
                    np.array([1.0, 0.0, 0.0, 0.0]),
                    split="val"
                ),
                "lidar2ego_translation": np.array([0, 0, 0.0]),
                "lidar2ego_rotation": np.array([1.0, 0.0, 0.0, 0.0]),
                "ego2global_translation": np.array(
                    [0, 0, 0.0]
                ),  # aim dataset uses ecef for global positionning
                "ego2global_rotation": np.array([1.0, 0.0, 0.0, 0.0]),
                "gt_boxes": gt_boxes,
                "gt_velocity": np.zeros((gt_boxes.shape[0], 2)),
                # "gt_velocity": np.array(v_r_compensated),

                "gt_names": gt_labels,#map_labels_to_numbers_vod(gt_labels),
                # "num_lidar_pts": np.array(num_lidar_pts),
                # "num_radar_pts": np.array(num_radar_pts),
                "valid_flag": [True for i in range(gt_labels.shape[0])],
                "ann_infos": [
                    [
                        box
                        for box in np.concatenate(
                            (gt_boxes, np.zeros((gt_boxes.shape[0], 2))), axis=1
                        ) 
                    ],
                    map_labels_to_numbers_vod(gt_labels),
                ],
            }

            infos.append(info)
            prog_bar.update()

        return infos


def create_dataset_infos(root_path, info_prefix, split="train", max_sweeps=10):
    """Create info file of dataset."""

    print("instantiating the dataset...")

    print("split: ", split)

    if "aiMotive" in root_path:
        dataset = AiMotive(
            root_path, point_cloud_range, split=split, use_debug=args.use_debug
        )
    elif "view_of_delft_PUBLIC" in root_path:
        print("view_of_delft_PUBLIC")
        # repro: the official VoD layout keeps train AND val frames in lidar/training (no lidar/validation
        # folder); frames are filtered by ImageSets/{train,val}.txt in _fill_trainval_infos.
        dataset = ViewOfDelft(root_path, split="train")
    else:
        raise ("Unknown dataset")

    print("creating the info pkl..")

    train_aim_infos = _fill_trainval_infos(dataset, split)

    metadata = dict(version=version)

    print("train sample: {}".format(len(train_aim_infos)))

    data = dict(infos=train_aim_infos, metadata=metadata)
    if not args.use_debug:
        info_path = osp.join(root_path, "{}_infos_{}.pkl".format(info_prefix, split))
    else:
        info_path = osp.join(
            root_path, "{}_infos_{}_debug.pkl".format(info_prefix, split)
        )
    mmcv.dump(data, info_path)


def dataset_data_prep(
    root_path=".data/view_of_delft_PUBLIC", info_prefix="annotation", split="train"
):
    create_dataset_infos(root_path=root_path, info_prefix=info_prefix, split=split)


if __name__ == "__main__":
    args = parse_args()
    version = args.split
    extra_tag = args.extra_tag
    dataset_data_prep(
        root_path=args.root_path,
        info_prefix=extra_tag,
        split=version,
    )
