# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import division
import argparse
import copy
import os
import time
import warnings
from os import path as osp
import numpy as np
import cv2
import pickle


from mmdet.datasets import build_dataloader as build_mmdet_dataloader

import mmcv
import torch
import torch.distributed as dist
from mmcv import Config, DictAction
from mmcv.runner import get_dist_info, init_dist

from mmdet import __version__ as mmdet_version
from mmdet3d import __version__ as mmdet3d_version
from mmdet3d.apis import init_random_seed, train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import collect_env, get_root_logger
from mmdet.apis import set_random_seed
from mmseg import __version__ as mmseg_version
from mmdet3d.datasets.aimotive_.custom_utils import (
    transform_path,
    create_camera_canvas,
    clip_line_to_image,
    check_point_in_img,
    get_inputs,
    ego2img,
    visualize_depth_images,
    create_fused_images_with_depth,
    visualize_ground_truth_boxes,
    visualize_ground_truth_boxes_from_info,
    combine_scene_with_frame_id,
)

try:
    # If mmdet version > 2.20.0, setup_multi_processes would be imported and
    # used from mmdet instead of mmdet3d.
    from mmdet.utils import setup_multi_processes
except ImportError:
    from mmdet3d.utils import setup_multi_processes


def parse_args():
    parser = argparse.ArgumentParser(description="Train a detector")
    parser.add_argument(
        "--config", default="generic_config.py", help="train config file path"
    )
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--save-path", type=str, default="vis/")
    parser.add_argument(
        "--pickle-path",
        type=str,
        default="data/view_of_delft_PUBLIC/bevdetv2-view-of-delft_infos_val.pkl",
    )
    parser.add_argument("--tag", type=str, default="")

    parser.add_argument("--boxes", action="store_true", help="Visualize bounding boxes")
    parser.add_argument(
        "--from-pickle", action="store_true", help="Visualize bounding boxes"
    )
    parser.add_argument(
        "--lidar-points", action="store_true", help="Visualize the lidar points"
    )
    parser.add_argument(
        "--adj-frame",
        action="store_true",
        help="Visualize the adjacent frame if the model is 4d",
    )
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file. If the value to "
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        "Note that the quotation marks are necessary and that no white space "
        "is allowed.",
    )
    args = parser.parse_args()

    return args


def main():
    args = parse_args()

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
        print(f"Directory '{args.save_path}' created.")
    else:
        print(f"Directory '{args.save_path}' already exists.")
    if not args.from_pickle:
        cfg = Config.fromfile(args.config)
        if args.cfg_options is not None:
            cfg.merge_from_dict(args.cfg_options)

        seed = init_random_seed(0)

        cfg.seed = seed

        if args.split == "train":
            datasets = [build_dataset(cfg.data.train)]
        else:
            datasets = [build_dataset(cfg.data.test)]

        runner_type = "EpochBasedRunner"
        data_loaders = [
            build_mmdet_dataloader(
                ds,
                1,
                0,
                # `num_gpus` will be ignored if distributed
                num_gpus=1,
                dist=False,
                seed=cfg.seed,
                runner_type=runner_type,
                persistent_workers=cfg.data.get("persistent_workers", False),
            )
            for ds in datasets
        ]
        for idx, data in enumerate(data_loaders[0]):
            print("processing batch: ", idx)
            if isinstance(data["img_metas"], list):
                frame_id = data["img_metas"][0].data[0][0]["sample_idx"]
            else:
                frame_id = data["img_metas"].data[0][0]["sample_idx"]
            if isinstance(data["img_inputs"][0], list):
                result_images = [
                    data["img_inputs"][0][0][0, i, :, :, :].cpu().numpy()
                    for i in range(0, data["img_inputs"][0][0].shape[1], 2)
                ]

            else:
                result_images = [
                    data["img_inputs"][0][0, i, :, :, :].cpu().numpy()
                    for i in range(0, data["img_inputs"][0].shape[1], 2)
                ]

            for i in range(len(result_images)):
                min_val = np.min(result_images[i])
                max_val = np.max(result_images[i])
                result_images[i] = (result_images[i] - min_val) / (max_val - min_val)

                result_images[i] = (result_images[i] * 255).astype(np.uint8)
                result_images[i] = np.transpose(result_images[i], (1, 2, 0))

            if args.lidar_points:
                if isinstance(data["gt_depth"], list):
                    depth_imgs_tensor = data["gt_depth"][0]
                else:
                    depth_imgs_tensor = data["gt_depth"]
                depth_images = []
                for i in range(
                    data["gt_depth"][0].shape[1]
                    if isinstance(data["gt_depth"], list)
                    else data["gt_depth"].shape[1]
                ):
                    depth_images.append(depth_imgs_tensor[0, i, :, :].cpu().numpy())

                result_images = create_fused_images_with_depth(
                    result_images,
                    depth_images,
                    0.5,
                )

            if args.boxes:
                result_images = visualize_ground_truth_boxes(data, result_images)

            create_camera_canvas(
                result_images,
                f"{args.save_path}/frame_{frame_id}_{args.tag}_curr.jpg",
            )

            if args.adj_frame:
                if isinstance(data["img_metas"], list):
                    frame_id = data["img_metas"][0].data[0][0]["sample_idx"]
                else:
                    frame_id = data["img_metas"].data[0][0]["sample_idx"]
                if isinstance(data["img_inputs"][0], list):
                    result_images = [
                        data["img_inputs"][0][0][0, i, :, :, :].cpu().numpy()
                        for i in range(1, data["img_inputs"][0].shape[1], 2)
                    ]

                else:
                    result_images = [
                        data["img_inputs"][0][0, i, :, :, :].cpu().numpy()
                        for i in range(1, data["img_inputs"][0].shape[1], 2)
                    ]
                for i in range(len(result_images)):
                    min_val = np.min(result_images[i])
                    max_val = np.max(result_images[i])
                    result_images[i] = (result_images[i] - min_val) / (
                        max_val - min_val
                    )

                    result_images[i] = (result_images[i] * 255).astype(np.uint8)
                    result_images[i] = np.transpose(result_images[i], (1, 2, 0))

                create_camera_canvas(
                    result_images,
                    f"{args.save_path}/frame_{frame_id}_{args.tag}_adj.jpg",
                )
    else:
        with open(args.pickle_path, "rb") as f:
            dataset = pickle.load(f)

            for _, info in enumerate(dataset["infos"]):
                frame_path = info["frame_path"]
                frame_id = combine_scene_with_frame_id(frame_path)
                visualize_ground_truth_boxes_from_info(
                    info,
                    f"{args.save_path}/frame_{frame_id}.jpg",
                )


if __name__ == "__main__":
    main()
