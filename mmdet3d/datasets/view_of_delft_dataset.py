from os import path as osp
import os
from pathlib import Path
from typing import List, Tuple
import pyquaternion
import torch.nn.functional as F
from nuscenes.utils.data_classes import Box as NuScenesBox
from mmdet3d.datasets.aimotive import AiMotive
from scipy.spatial.transform.rotation import Rotation
import tempfile
import json
import numpy as np
import torch
from .builder import DATASETS
from mmdet3d.datasets.vod.frame import FrameDataLoader
from mmdet3d.datasets.vod.configuration import KittiLocations
from mmdet3d.datasets.vod.frame import FrameLabels, FrameTransformMatrix
from mmdet3d.datasets.vod.evaluation import Evaluation

from mmdet3d.core import LiDARInstance3DBoxes, Box3DMode
from ..core.bbox import (Box3DMode, CameraInstance3DBoxes, Coord3DMode,
                         LiDARInstance3DBoxes, points_cam2img)
from ..core import show_multi_modality_result, show_result

from ..datasets.aimotive_.aimotive_eval import AiMotiveEval
from ..datasets.aimotive_.custom_utils import transform_path, debug_frames
from .custom_3d import Custom3DDataset
import mmcv

from mmcv.utils import print_log

# point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
point_cloud_range = [0, -25.6, -3.0, 51.2, 25.6, 2.0]

def transform_kitti_boxes(boxes, transformation_matrix):
        '''
            Transforms a list of 3D bounding boxes in KITTI format to another frame of reference.
        
            :param boxes: A numpy array of shape (num_boxes, 7),
                        each box in the format [x, y, z, h, w, l, yaw].
            :param transformation_matrix: A 4x4 numpy array representing the transformation matrix.
            :return: Numpy array of transformed boxes in the new frame of reference.
        '''
  
        transformed_boxes = []
 
        for box in boxes:
            x, y, z, h, w, l, yaw = box
            center = np.array([x, y, z, 1]).T
    
            # Transform the center
            transformed_center = transformation_matrix @ center
            offset = np.arctan2(transformation_matrix[1, 0], transformation_matrix[0, 0])
    
            yaw = -(yaw + offset - np.pi / 2)
    
            # Reassign dimensions according to the new coordinate system
            new_h = w
            new_w = l
            new_l = h
    
            transformed_box = np.array(
                [
                    transformed_center[0],
                    transformed_center[1],
                    transformed_center[2],
                    new_h,
                    new_w,
                    new_l,
                    yaw,
                ]
            )
            transformed_boxes.append(transformed_box)
    
        return np.array(transformed_boxes)

@DATASETS.register_module()
class ViewOfDelftDataset(Custom3DDataset):  # inherit from Custom3D (nuscenes)
    """
    Multimodal Autonomous Driving dataset.
    The dataset consists of four cameras, two radars, one lidar sensor, and corresponding
    3D bounding box annotations of dynamic objects.

    Attributes:
        dataset_index: a list of keyframe paths
        data_loader: a DataLoader class for loading multimodal sensor data.
    """

    CLASSES = (
        "Car",
        "Pedestrian",
        "Cyclist"
        # "truck",
        # "trailer",
        # "bus",
        # "construction_vehicle",
        # "bicycle",
        # "motorcycle",
        # "pedestrian",
        # "traffic_cone",
        # "barrier",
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
        # pc_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
        pc_range= [0, -25.6, -3.0, 51.2, 25.6, 2.0],
        pipeline=None,  # none (debug mode)
        # data_root="data/viewOfDelft",  # none (debug mode)
        data_root = "/home/ge87din/bevradar2.1/data/view_of_delft_PUBLIC/",
        classes=None,  # none (debug mode)
        modality=None,  # none (debug mode)
        box_type_3d="LiDAR",
        filter_empty_gt=True,
        test_mode=True,
        eval_version="detection_cvpr_2019",
        use_valid_flag=False,
        img_info_prototype="bevdet4d",  # none (debug mode)
        multi_adj_frame_id_cfg=(1, 1 + 1, 1),  # none (debug mode)
        ego_cam="Front_Cam",
        stereo=False,
        split="train",
        look_back=0,
        look_forward=0,
        model_params=None,
        debug_mode=False,
    ):
        """
        Args:
            root_dir: path to the dataset
            split: data split, either train or val
        """
        # repro: use the configured data_root (was hard-coded to /home/ge87din/...), and the official layout,
        # where lidar/training holds both train and val frames (no lidar/validation folder).
        self.kitti_locations = KittiLocations(root_dir=data_root, split="train")
        self.data_loader = FrameDataLoader
        self.frame_transform_matrix = FrameTransformMatrix
        self.frame_labels = FrameLabels
        if debug_mode:
            self.frame_ids = ["01201"]
        else:
            self.frame_ids = [
                file.split(".")[0]
                for file in os.listdir(self.kitti_locations.label_dir) if file.endswith(".txt")
            ]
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
        self.data_directory = data_root
        self.split = split
        self.split = split
        self.ego_cam = ego_cam
        self.eval_version = eval_version
        self.use_valid_flag = use_valid_flag
        self.img_info_prototype = img_info_prototype
        self.multi_adj_frame_id_cfg = multi_adj_frame_id_cfg
        self.stereo = stereo
        self.model_params = model_params
        self._set_group_flag()

    def __len__(self):
        # repro: length of the info file. len(self.frame_ids) only matched it when lidar/training held
        # exactly the train frames (original machine); in the official layout it is 6435 vs 5139.
        return len(self.data_infos)

    def __getitem__(self, idx):
        """Get item from infos according to the given index.

        Returns:
            dict: Data dictionary of the corresponding index.
        """
        try:
            if self.test_mode:
                # print("self.test_mode and idx is: ",idx)
                return self.prepare_test_data(idx)
            while True:
                # print("NOT self.test_mode and idx is: ",idx)
                data = self.prepare_train_data(idx)
                # print("data")
                # print(data)
                # if 'img_metas' in data and isinstance(data['img_metas'], dict):
                #     for key, value in data['img_metas'].items():
                #         if isinstance(value, np.ndarray) and value.dtype.type not in [np.str_]:
                #             data['img_metas'][key] = torch.tensor(value)
                #         elif isinstance(value, list):
                #             data['img_metas'][key] = [torch.tensor(v) if isinstance(v, np.ndarray) and v.dtype.type not in [np.str_] else v for v in value]

                # # Convert img_inputs if it is a tuple of arrays
                # if 'img_inputs' in data and isinstance(data['img_inputs'], tuple):
                #     data['img_inputs'] = tuple(
                #         torch.tensor(x) if isinstance(x, np.ndarray) and x.dtype.type not in [np.str_] else x 
                #         for x in data['img_inputs']
                #     )

                # # Convert gt_bboxes_3d if it contains numeric data
                # if 'gt_bboxes_3d' in data and isinstance(data['gt_bboxes_3d'], np.ndarray) and data[use'gt_bboxes_3d'].dtype.type not in [np.str_]:
                #     data['gt_bboxes_3d'] = torch.tensor(data['gt_bboxes_3d'])
                # from mmdet3d.core.points.lidar_points import LiDARPoints

                # # Convert LiDARPoints to tensor
                # if 'points' in data and isinstance(data['points'], LiDARPoints) and  data['points'].dtype.type not in [np.str_]:
                #     data['points'] = torch.tensor(data['points'].tensor)
                    
                
                # Convert LiDARPoints to tensor
                
                
                # Convert gt_labels_3d if it contains numeric data
                # if 'gt_labels_3d' in data and isinstance(data['gt_labels_3d'], np.ndarray):
                #     data['gt_labels_3d'] = torch.tensor(data['gt_labels_3d'])
                
                # Convert gt_depth if it contains numeric data
                # if 'gt_depth' in data and isinstance(data['gt_depth'], np.ndarray):
                #     data['gt_depth'] = torch.tensor(data['gt_depth'])

                # Ensure all relevant fields are converted to tensors
                # if isinstance(data['img_metas'], np.ndarray):
                #     data['img_metas'] = torch.tensor(data['img_metas'])
                
                # if isinstance(data['gt_bboxes_3d'], np.ndarray):
                #     data['gt_bboxes_3d'] = torch.tensor(data['gt_bboxes_3d'])
                
                # if isinstance(data['gt_labels_3d'], np.ndarray):
                #     data['gt_labels_3d'] = torch.tensor(data['gt_labels_3d'])
                
                # if isinstance(data['gt_depth'], np.ndarray):
                #     data['gt_depth'] = torch.tensor(data['gt_depth'])
                
                # If img_inputs are a tuple of tensors, ensure all elements are tensors
                # if isinstance(data['img_inputs'], tuple):
                #     data['img_inputs'] = tuple(torch.tensor(x) if isinstance(x, np.ndarray) else x for x in data['img_inputs'])
        
                if data is None:
                    idx = self._rand_another(idx)
                    continue
                return data
        except Exception as e:
            # Here you can log the exception or handle it as needed
            print(f"An error occurred at index {idx}: {e}")
            # Optionally, re-raise the exception if you want it to be handled further up the call stack
            raise e

    def get_cat_ids(self, idx):
        """Get category distribution of single scene.

        Args:
            idx (int): Index of the data_info.

        Returns:
            dict[list]: for each category, if the current scene
                contains such boxes, store a list containing idx,
                otherwise, store empty list.
        """
        # print("Index: ",idx)
        # if idx > 149: 
        #     return [1]
        
        # print(len(self.data_infos))
        # if idx >= len(self.data_infos):
        #     return None
        
        info = self.data_infos[idx]
        if self.use_valid_flag:
            mask = info["valid_flag"]
            gt_names = set(info["gt_names"][mask])
        else:
            gt_names = set(info["gt_names"])

        cat_ids = []
        for name in gt_names:
            # if (
            #     name != "car"
            #     and name != "truck/bus"
            #     and name != "pedestrian"
            #     and name != "motorcycle"
            # ):
            #     print(name)
            if name in self.CLASSES:
                cat_ids.append(self.cat2id[name])
            else:
                # print(name)
                cat_ids.append(4)  # other
        return cat_ids

    def _set_group_flag(self):
        """Set flag according to image aspect ratio.

        Images with aspect ratio greater than 1 will be set as group 1,
        otherwise group 0. In 3D datasets, they are all the same, thus are all
        zeros.
        """
        self.flag = np.zeros(len(self), dtype=np.uint8)

    def load_annotations(self, ann_file):
        """Load annotations from ann_file.

        Args:
            ann_file (str): Path of the annotation file.

        Returns:
            list[dict]: List of annotations sorted by timestamps.
        """
        print("ann_file", ann_file)
        

        data = mmcv.load(ann_file, file_format="pkl")
        # figure out a sorting mechanism later
        # data_infos = list(sorted(data["infos"], key=lambda e: e["timestamp"]))
        data_infos = data["infos"]
        print("len(data_infos)      ",len(data_infos))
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
        # print("get_data_info - ViewOfDelft")
        # print("index: ",index)
        
        # print("length: ", len(self.data_infos))
        # if index >= len(self.data_infos):
        # # Handle index out of range
        #     print(f"Index {index} is out of range. Skipping...")
        #     return None
        
        # print("len of self.data_infos",len(self.data_infos))
        # if index >= len(self.data_infos):
        #     return None
        info = self.data_infos[index]
        # standard protocol modified from SECOND.Pytorch
        input_dict = dict(
            sample_idx=info["token"],
            pts_filename=info["lidar_path"],
            sweeps=info["sweeps"],
            # timestamp=info["timestamp"] / 1e6,
        )
        if "ann_infos" in info:
            input_dict["ann_infos"] = info["ann_infos"]
        # if self.modality["use_camera"]:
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
        # else:
        #     assert "bevdet" in self.img_info_prototype
        input_dict.update(dict(curr=info))
        if "4d" in self.img_info_prototype:
            info_adj_list = self.get_adj_info(info, index)
            input_dict.update(dict(adjacent=info_adj_list))
        return input_dict

    
    def get_adj_info(self, info, index):
        info = self.data_infos[index]
        # print(info)
        info_adj_list = []
        # go to nuscene impl for the original logic
        info_adj_list = self.find_adjacent_data_info(info['lidar_path'])
        if len(info_adj_list) == 0:
            return [info]
        else:
            return info_adj_list

    def find_adjacent_data_info(self, current_path):
        # Extract the scene from the current_path
        scene = current_path.split("/")[current_path.split("/").index("view_of_delft_PUBLIC") + 3]

        # Extract and convert the frame ID
        frame_id_str = current_path.split("/")[-1].split("_")[-1].split(".")[0]
        try:
            current_id = int(frame_id_str)
        except ValueError:
            return []  # The frame ID is not a valid integer, return an empty list

        # Prepare the list of adjacent frame IDs based on the configuration
        adj_id_list = list(range(*self.multi_adj_frame_id_cfg))
        if self.stereo:
            adj_id_list.append(self.multi_adj_frame_id_cfg[1])

        adjacent_frames_info = []  # List to store information of adjacent frames

        # Find adjacent frames in the same scene
        for offset in adj_id_list:
            adjacent_id = max(current_id - offset, 0)  # Ensure not to go below zero
            adjacent_frame_id_str = str(adjacent_id).zfill(len(frame_id_str))
            adjacent_path = current_path.replace(frame_id_str, adjacent_frame_id_str)

            # Check if the adjacent path exists in the list and is in the same scene
            if (
                any(info['lidar_path'] == adjacent_path for info in self.data_infos)
                and scene in adjacent_path
            ):
                adjacent_frame_info = next(
                    info
                    for info in self.data_infos
                    if info['lidar_path'] == adjacent_path
                )
                adjacent_frames_info.append(adjacent_frame_info)

        return adjacent_frames_info
    
    # def format_results(self,
    #                    outputs,
    #                    pklfile_prefix=None,
    #                    submission_prefix=None):
    #     """Format the results to pkl file.

    #     Args:
    #         outputs (list[dict]): Testing results of the dataset.
    #         pklfile_prefix (str): The prefix of pkl files. It includes
    #             the file path and the prefix of filename, e.g., "a/b/prefix".
    #             If not specified, a temp file will be created. Default: None.
    #         submission_prefix (str): The prefix of submitted files. It
    #             includes the file path and the prefix of filename, e.g.,
    #             "a/b/prefix". If not specified, a temp file will be created.
    #             Default: None.

    #     Returns:
    #         tuple: (result_files, tmp_dir), result_files is a dict containing
    #             the json filepaths, tmp_dir is the temporal directory created
    #             for saving json files when jsonfile_prefix is not specified.
    #     """
    #     if pklfile_prefix is None:
    #         tmp_dir = tempfile.TemporaryDirectory()
    #         pklfile_prefix = osp.join(tmp_dir.name, 'results')
    #     else:
    #         tmp_dir = None

    #     if not isinstance(outputs[0], dict):
    #         result_files = self.bbox2result_kitti2d(outputs, self.CLASSES,
    #                                                 pklfile_prefix,
    #                                                 submission_prefix)
    #     elif 'pts_bbox' in outputs[0] or 'img_bbox' in outputs[0]:
    #         result_files = dict()
    #         for name in outputs[0]:
    #             print("name", name)
    #             results_ = [out[name] for out in outputs]
    #             pklfile_prefix_ = pklfile_prefix + name
    #             if submission_prefix is not None:
    #                 submission_prefix_ = submission_prefix + name
    #             else:
    #                 submission_prefix_ = None
    #             if 'img' in name:
    #                 result_files = self.bbox2result_kitti2d(
    #                     results_, self.CLASSES, pklfile_prefix_,
    #                     submission_prefix_)
    #             else:
    #                 result_files_ = self.bbox2result_kitti(
    #                     results_, self.CLASSES, pklfile_prefix_,
    #                     submission_prefix_)
    #             result_files[name] = result_files_
    #     else:
    #         result_files = self.bbox2result_kitti(outputs, self.CLASSES,
    #                                             pklfile_prefix,
    #                                             submission_prefix)
    #     return result_files, tmp_dir

    
    

    def evaluate(self,
                 results,
                 metric=None,
                 logger=None,
                 pklfile_prefix=None,#pklfile_prefix
                 submission_prefix=None,
                 show=False,
                 out_dir=None,
                 pipeline=None,
                 **kwargs):  # repro: tools/test.py also passes model= and data_loader= (unused here)
        """Evaluation in KITTI protocol.

        Args:
            results (list[dict]): Testing results of the dataset.
            metric (str | list[str], optional): Metrics to be evaluated.
                Default: None.
            logger (logging.Logger | str, optional): Logger used for printing
                related information during evaluation. Default: None.
            pklfile_prefix (str, optional): The prefix of pkl files, including
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.
            submission_prefix (str, optional): The prefix of submission data.
                If not specified, the submission data will not be generated.
                Default: None.
            show (bool, optional): Whether to visualize.
                Default: False.
            out_dir (str, optional): Path to save the visualization results.
                Default: None.
            pipeline (list[dict], optional): raw data loading for showing.
                Default: None.

        Returns:
            dict[str, float]: Results of each evaluation metric.
        """
        #Get pkl and txt files for the predictions on val:
        # repro: also write the KITTI-format txt files and run the official VoD devkit on them (the call
        # below was commented out and run by hand). Returns LXL-style keys so EvalHook logs them to wandb.
        from mmdet3d.datasets.vod.evaluation import Evaluation
        txt_dir = tempfile.TemporaryDirectory()
        if submission_prefix is None:
            submission_prefix = osp.join(txt_dir.name, 'pred')
        result_files, tmp_dir = self.format_results(results, pklfile_prefix, submission_prefix)
        if isinstance(results[0], dict) and 'pts_bbox' in results[0]:
            submission_prefix = submission_prefix + 'pts_bbox'
        vod_res = Evaluation(test_annotation_file=self.kitti_locations.label_dir).evaluate(
            result_path=submission_prefix, current_class=[0, 1, 2])
        ap_dict = dict()
        lines = []
        for area in ('entire_area', 'roi'):
            for k, v in vod_res[area].items():
                ap_dict[f'pts_bbox/{area}/{k}'] = float(v)
            aps = [float(vod_res[area][f'{c}_3d_all']) for c in self.CLASSES]
            ap_dict[f'pts_bbox/{area}/mAP_3d_all'] = float(np.mean(aps))
            lines.append(f'{area:12s} ' + ' '.join(f'{c} {ap:6.2f}' for c, ap in zip(self.CLASSES, aps))
                         + f'  mAP {np.mean(aps):6.2f}')
        print_log('\nVoD 3D AP (Car IoU 0.5, Ped/Cyc 0.25):\n' + '\n'.join(lines), logger=logger)
        txt_dir.cleanup()
        if tmp_dir is not None:
            tmp_dir.cleanup()
        return ap_dict
        # from mmdet3d.core.evaluation import kitti_eval
        # from mmdet3d.datasets.vod.evaluation import Evaluation
        # evaluation = Evaluation(test_annotation_file="ge87din/bevradar2.1/data/view_of_delft_PUBLIC/lidar/validation/label_2")

# Using the evaluate method, the model can be evaluated on the detection labels.
        # results = evaluation.evaluate(
        #     result_path="ge87din/bevradar2.1/results/kitti-3class",
        #     current_class=[0, 1, 2])




        # gt_annos = [info['ann_infos'] for info in self.data_infos]

        # if isinstance(result_files, dict):
        #     ap_dict = dict()
        #     for name, result_files_ in result_files.items():
        #         eval_types = ['bbox', 'bev', '3d']
        #         if 'img' in name:
        #             eval_types = ['bbox']
        #         ap_result_str, ap_dict_ = kitti_eval(
        #             gt_annos,
        #             result_files_,
        #             self.CLASSES,
        #             eval_types=eval_types)
        #         for ap_type, ap in ap_dict_.items():
        #             ap_dict[f'{name}/{ap_type}'] = float('{:.4f}'.format(ap))

        #         print_log(
        #             f'Results of {name}:\n' + ap_result_str, logger=logger)

        # else:
        #     if metric == 'img_bbox':
        #         ap_result_str, ap_dict = kitti_eval(
        #             gt_annos, result_files, self.CLASSES, eval_types=['bbox'])
        #     else:
        #         ap_result_str, ap_dict = kitti_eval(gt_annos, result_files,
        #                                             self.CLASSES)
        #     print_log('\n' + ap_result_str, logger=logger)

        # if tmp_dir is not None:
        #     tmp_dir.cleanup()
        # if show or out_dir:
        #     self.show(results, out_dir, show=show, pipeline=pipeline)
        # return ap_dict
    
    # def bbox2result_kitti(self,
    #                       net_outputs,
    #                       class_names,
    #                       pklfile_prefix=None,
    #                       submission_prefix=None):
    #     """Convert 3D detection results to kitti format for evaluation and test
    #     submission.

    #     Args:
    #         net_outputs (list[np.ndarray]): List of array storing the
    #             inferenced bounding boxes and scores.
    #         class_names (list[String]): A list of class names.
    #         pklfile_prefix (str): The prefix of pkl file.
    #         submission_prefix (str): The prefix of submission file.

    #     Returns:
    #         list[dict]: A list of dictionaries with the kitti format.
    #     """
    #     print("net_outputs  ",len(net_outputs))
    #     print("self.data_infos  ",len(self.data_infos))

    #     # assert len(net_outputs) == len(self.data_infos), \
    #     #     'invalid list length of network outputs'
    #     if submission_prefix is not None:
    #         mmcv.mkdir_or_exist(submission_prefix)

    #     det_annos = []
    #     print('\nConverting prediction to KITTI format')
    #     for idx, pred_dicts in enumerate(
    #             mmcv.track_iter_progress(net_outputs)):
    #         annos = []
    #         info = self.data_infos[idx]
    #         # print(info)
    #         sample_idx = info['token']
    #         image_shape = [1216, 1936]
    #         box_dict = convert_valid_bboxes(self, pred_dicts, info)
    #         anno = {
    #             'name': [],
    #             'truncated': [],
    #             'occluded': [],
    #             'alpha': [],
    #             'bbox': [],
    #             'dimensions': [],
    #             'location': [],
    #             'rotation_y': [],
    #             'score': []
    #         }
    #         if len(box_dict['bbox']) > 0:
    #             box_2d_preds = box_dict['bbox']
    #             box_preds = box_dict['box3d_camera']
    #             scores = box_dict['scores']
    #             box_preds_lidar = box_dict['box3d_lidar']
    #             label_preds = box_dict['label_preds']

    #             for box, box_lidar, bbox, score, label in zip(
    #                     box_preds, box_preds_lidar, box_2d_preds, scores,
    #                     label_preds):
    #                 bbox[2:] = np.minimum(bbox[2:], image_shape[::-1])
    #                 bbox[:2] = np.maximum(bbox[:2], [0, 0])
    #                 anno['name'].append(class_names[int(label)])
    #                 anno['truncated'].append(0.0)
    #                 anno['occluded'].append(0)
    #                 anno['alpha'].append(
    #                     -np.arctan2(-box_lidar[1], box_lidar[0]) + box[6])
    #                 anno['bbox'].append(bbox)
    #                 anno['dimensions'].append(box[3:6])
    #                 anno['location'].append(box[:3])
    #                 anno['rotation_y'].append(box[6])
    #                 anno['score'].append(score)

    #             anno = {k: np.stack(v) for k, v in anno.items()}
    #             annos.append(anno)
    #         else:
    #             anno = {
    #                 'name': np.array([]),
    #                 'truncated': np.array([]),
    #                 'occluded': np.array([]),
    #                 'alpha': np.array([]),
    #                 'bbox': np.zeros([0, 4]),
    #                 'dimensions': np.zeros([0, 3]),
    #                 'location': np.zeros([0, 3]),
    #                 'rotation_y': np.array([]),
    #                 'score': np.array([]),
    #             }
    #             annos.append(anno)

    #         if submission_prefix is not None:
    #             curr_file = f'{submission_prefix}/{sample_idx:06d}.txt'
    #             with open(curr_file, 'w') as f:
    #                 bbox = anno['bbox']
    #                 loc = anno['location']
    #                 dims = anno['dimensions']  # lhw -> hwl

    #                 for idx in range(len(bbox)):
    #                     print(
    #                         '{} -1 -1 {:.4f} {:.4f} {:.4f} {:.4f} '
    #                         '{:.4f} {:.4f} {:.4f} '
    #                         '{:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}'.format(
    #                             anno['name'][idx], anno['alpha'][idx],
    #                             bbox[idx][0], bbox[idx][1], bbox[idx][2],
    #                             bbox[idx][3], dims[idx][1], dims[idx][2],
    #                             dims[idx][0], loc[idx][0], loc[idx][1],
    #                             loc[idx][2], anno['rotation_y'][idx],
    #                             anno['score'][idx]),
    #                         file=f)

    #         annos[-1]['sample_idx'] = np.array(
    #             [sample_idx] * len(annos[-1]['score']), dtype=np.int64)

    #         det_annos += annos

    #     if pklfile_prefix is not None:
    #         if not pklfile_prefix.endswith(('.pkl', '.pickle')):
    #             out = f'{pklfile_prefix}.pkl'
    #         mmcv.dump(det_annos, out)
    #         print(f'Result is saved to {out}.')

    #     return det_annos



    
    

    def bbox2result_kitti(self,
                          net_outputs,
                          class_names,
                          pklfile_prefix=None,
                          submission_prefix=None):
        """Convert 3D detection results to kitti format for evaluation and test
        submission.

        Args:
            net_outputs (list[np.ndarray]): List of array storing the
                inferenced bounding boxes and scores.
            class_names (list[String]): A list of class names.
            pklfile_prefix (str): The prefix of pkl file.
            submission_prefix (str): The prefix of submission file.

        Returns:
            list[dict]: A list of dictionaries with the kitti format.
        """
        assert len(net_outputs) == len(self.data_infos), \
            'invalid list length of network outputs'
        if submission_prefix is not None:
            mmcv.mkdir_or_exist(submission_prefix)

        det_annos = []
        print('\nConverting prediction to KITTI format')
        for idx, pred_dicts in enumerate(
                mmcv.track_iter_progress(net_outputs)):
            annos = []
            info = self.data_infos[idx]
            sample_idx = info['token']
            
            boxes_3d_lidar = pred_dicts['boxes_3d']

            
            # drop velo
            boxes_3d_lidar = boxes_3d_lidar.tensor[:, :7]
            # repro: removed `boxes_3d_lidar[:,2] += 0.5 * boxes_3d_lidar[:,5]`. Boxes are bottom-centred (as the
            # GT in the info pkl, see GlobalRotScaleTrans) and KITTI locations are bottom centres too; the
            # shift moved every box up by h/2 (GT fed back as predictions scored Car AP 0).
            scores_3d = pred_dicts['scores_3d']
            labels_3d = pred_dicts['labels_3d']
            # repro: drop non-finite / zero-size boxes. They cannot match any GT, and the devkit's numba IoU
            # raises ZeroDivisionError on them (seen after epoch 1 at batch 64, when BN running stats with
            # momentum 0.01 have had only 81 updates and every predicted box was degenerate).
            keep = torch.isfinite(boxes_3d_lidar).all(dim=1) & (boxes_3d_lidar[:, 3:6] > 1e-3).all(dim=1)
            boxes_3d_lidar = boxes_3d_lidar[keep]
            scores_3d = scores_3d[keep] if torch.is_tensor(scores_3d) else scores_3d[keep.numpy()]
            labels_3d = labels_3d[keep] if torch.is_tensor(labels_3d) else labels_3d[keep.numpy()]

            camera2lidar_rot = info['cams']['Front_Cam']['sensor2lidar_rotation']
            camera2lidar_trans = info['cams']['Front_Cam']['sensor2lidar_translation']
            
            t_lidar_camera = np.eye(4)
            t_lidar_camera[:3, :3] = camera2lidar_rot
            t_lidar_camera[:3, 3] = camera2lidar_trans
            
            t_camera_lidar = np.linalg.inv(t_lidar_camera)
            
            boxes_3d_camera = transform_kitti_boxes(boxes_3d_lidar, t_camera_lidar)
            # repro: yaw = exact inverse of the camera->LiDAR conversion used for the GT
            # (tools/create_data_bevdet.py: yaw_l = -(yaw_c + off - pi/2), off from t_lidar_camera).
            # transform_kitti_boxes(.., t_camera_lidar) takes its offset from the inverse matrix instead,
            # which is not the inverse (pi + 4.3 deg off on VoD).
            off_lc = np.arctan2(t_lidar_camera[1, 0], t_lidar_camera[0, 0])
            if len(boxes_3d_camera):
                boxes_3d_camera[:, 6] = -boxes_3d_lidar[:, 6].numpy() - off_lc + np.pi / 2

            
            anno = {
                'name': [],
                'truncated': [],
                'occluded': [],
                'alpha': [],
                'bbox': [],
                'dimensions': [],
                'location': [],
                'rotation_y': [],
                'score': []
            }
            if len(boxes_3d_lidar) > 0:
                # box_2d_preds = box_dict['bbox']
                box_2d_preds = np.zeros([len(boxes_3d_lidar), 4])
                # create fake boxes with minumum height of 40
                box_2d_preds[:, 2] = 100
                box_2d_preds[:, 3] = 100
                
                box_preds = boxes_3d_camera
                scores = scores_3d
                box_preds_lidar = boxes_3d_lidar
                label_preds = labels_3d

                for box, box_lidar, bbox, score, label in zip(
                        box_preds, box_preds_lidar, box_2d_preds, scores,
                        label_preds):
                    # bbox[2:] = np.minimum(bbox[2:], image_shape[::-1])
                    # bbox[:2] = np.maximum(bbox[:2], [0, 0])
                    anno['name'].append(class_names[int(label)])
                    anno['truncated'].append(0.0)
                    anno['occluded'].append(0)
                    anno['alpha'].append(
                        -np.arctan2(-box_lidar[1], box_lidar[0]) + box[6])
                    anno['bbox'].append(bbox)
                    anno['dimensions'].append(box[3:6])
                    anno['location'].append(box[:3])
                    anno['rotation_y'].append(box[6])
                    anno['score'].append(score)

                anno = {k: np.stack(v) for k, v in anno.items()}
                annos.append(anno)
            else:
                anno = {
                    'name': np.array([]),
                    'truncated': np.array([]),
                    'occluded': np.array([]),
                    'alpha': np.array([]),
                    'bbox': np.zeros([0, 4]),
                    'dimensions': np.zeros([0, 3]),
                    'location': np.zeros([0, 3]),
                    'rotation_y': np.array([]),
                    'score': np.array([]),
                }
                annos.append(anno)

            if submission_prefix is not None:
                curr_file = f'{submission_prefix}/{sample_idx}.txt'
                with open(curr_file, 'w') as f:
                    bbox = anno['bbox']
                    loc = anno['location']
                    dims = anno['dimensions']  # lhw -> hwl

                    for idx in range(len(bbox)):
                        print(
                            '{} -1 -1 {:.4f} {:.4f} {:.4f} {:.4f} '
                            '{:.4f} {:.4f} {:.4f} '
                            '{:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}'.format(
                                anno['name'][idx], anno['alpha'][idx],
                                bbox[idx][0], bbox[idx][1], bbox[idx][2],
                                bbox[idx][3], dims[idx][1], dims[idx][2],
                                dims[idx][0], loc[idx][0], loc[idx][1],
                                loc[idx][2], anno['rotation_y'][idx],
                                anno['score'][idx]),
                            file=f)

            annos[-1]['sample_idx'] = np.array(
                [sample_idx] * len(annos[-1]['score']), dtype=np.int64)

            det_annos += annos

        if pklfile_prefix is not None:
            if not pklfile_prefix.endswith(('.pkl', '.pickle')):
                out = f'{pklfile_prefix}.pkl'
            mmcv.dump(det_annos, out)
            print(f'Result is saved to {out}.')

        return det_annos
    

    

    

    # Working but with wrong scale
    # def bbox2result_kitti(self,
    #                       net_outputs,
    #                       class_names,
    #                       pklfile_prefix=None,
    #                       submission_prefix=None):
    #     """Convert 3D detection results to kitti format for evaluation and test
    #     submission.

    #     Args:
    #         net_outputs (list[np.ndarray]): List of array storing the
    #             inferenced bounding boxes and scores.
    #         class_names (list[String]): A list of class names.
    #         pklfile_prefix (str): The prefix of pkl file.
    #         submission_prefix (str): The prefix of submission file.

    #     Returns:
    #         list[dict]: A list of dictionaries with the kitti format.
    #     """
    #     assert len(net_outputs) == len(self.data_infos), \
    #         'invalid list length of network outputs'
    #     if submission_prefix is not None:
    #         mmcv.mkdir_or_exist(submission_prefix)

    #     det_annos = []
    #     print('\nConverting prediction to KITTI format')
    #     for idx, pred_dicts in enumerate(
    #             mmcv.track_iter_progress(net_outputs)):
    #         annos = []
    #         info = self.data_infos[idx]
    #         sample_idx = info['token']
    #         image_shape = [1216, 1936]
            # box_dict = convert_valid_bboxes(self,pred_dicts, info)
    #         anno = {
    #             'name': [],
    #             'truncated': [],
    #             'occluded': [],
    #             'alpha': [],
    #             'bbox': [],
    #             'dimensions': [],
    #             'location': [],
    #             'rotation_y': [],
    #             'score': []
    #         }
    #         if len(box_dict['bbox']) > 0:
    #             box_2d_preds = box_dict['bbox']
    #             box_preds = box_dict['box3d_camera']
    #             scores = box_dict['scores']
    #             box_preds_lidar = box_dict['box3d_lidar']
    #             label_preds = box_dict['label_preds']

    #             for box, box_lidar, bbox, score, label in zip(
    #                     box_preds, box_preds_lidar, box_2d_preds, scores,
    #                     label_preds):
    #                 bbox[2:] = np.minimum(bbox[2:], image_shape[::-1])
    #                 bbox[:2] = np.maximum(bbox[:2], [0, 0])
    #                 anno['name'].append(class_names[int(label)])
    #                 anno['truncated'].append(0.0)
    #                 anno['occluded'].append(0)
    #                 anno['alpha'].append(
    #                     -np.arctan2(-box_lidar[1], box_lidar[0]) + box[6])
    #                 anno['bbox'].append(bbox)
    #                 anno['dimensions'].append(box[3:6])
    #                 anno['location'].append(box[:3])
    #                 anno['rotation_y'].append(box[6])
    #                 anno['score'].append(score)

    #             anno = {k: np.stack(v) for k, v in anno.items()}
    #             annos.append(anno)
    #         else:
    #             anno = {
    #                 'name': np.array([]),
    #                 'truncated': np.array([]),
    #                 'occluded': np.array([]),
    #                 'alpha': np.array([]),
    #                 'bbox': np.zeros([0, 4]),
    #                 'dimensions': np.zeros([0, 3]),
    #                 'location': np.zeros([0, 3]),
    #                 'rotation_y': np.array([]),
    #                 'score': np.array([]),
    #             }
    #             annos.append(anno)

    #         if submission_prefix is not None:
    #             # print("submission_prefix    ",submission_prefix)
    #             curr_file = f'{submission_prefix}/{int(sample_idx):06d}.txt'
    #             with open(curr_file, 'w') as f:
    #                 bbox = anno['bbox']
    #                 loc = anno['location']
    #                 dims = anno['dimensions']  # lhw -> hwl

    #                 for idx in range(len(bbox)):
    #                     print(
    #                         '{} -1 -1 {:.4f} {:.4f} {:.4f} {:.4f} '
    #                         '{:.4f} {:.4f} {:.4f} '
    #                         '{:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}'.format(
    #                             anno['name'][idx], anno['alpha'][idx],
    #                             bbox[idx][0], bbox[idx][1], bbox[idx][2],
    #                             bbox[idx][3], dims[idx][1], dims[idx][2],
    #                             dims[idx][0], loc[idx][0], loc[idx][1],
    #                             loc[idx][2], anno['rotation_y'][idx],
    #                             anno['score'][idx]),
    #                         file=f)

    #         annos[-1]['sample_idx'] = np.array(
    #             [sample_idx] * len(annos[-1]['score']), dtype=np.int64)

    #         det_annos += annos

    #     if pklfile_prefix is not None:
    #         if not pklfile_prefix.endswith(('.pkl', '.pickle')):
    #             out = f'{pklfile_prefix}.pkl'
    #         mmcv.dump(det_annos, out)
    #         print(f'Result is saved to {out}.')

    #     return det_annos

    # def evaluate(
    #     self,
    #     results,
    #     model,
    #     data_loader,
    #     prefix="test",
    #     metric="bbox",
    #     logger=None,
    #     jsonfile_prefix=None,
    #     result_names=["pts_bbox"],
    #     show=False,
    #     out_dir=None,
    #     pipeline=None,
    # ):
    #     """Evaluation in AiMotive protocol

    #     Args: TBD
    #     Returns: TBD
    #     """
    #     print("Here")
    #     evaluation = Evaluation(test_annotation_file=os.path.join('home/ge87din/bevradar2.1/data/view_of_delft_PUBLIC/', 'label'))

    #     # Using the evaluate method, the model can be evaluated on the detection labels.
    #     results = evaluation.evaluate(
    #     result_path=os.path.join('home/ge87din/bevradar2.1/data/view_of_delft_PUBLIC/', 'detection'),
    #     current_class=[0, 1, 2])

    #     print("Results: \n"
    #         f"Entire annotated area: \n"
    #         f"Car: {results['entire_area']['Car_3d_all']} \n"
    #         f"Pedestrian: {results['entire_area']['Pedestrian_3d_all']} \n"
    #         f"Cyclist: {results['entire_area']['Cyclist_3d_all']} \n"
    #         f"mAP: {(results['entire_area']['Car_3d_all'] + results['entire_area']['Pedestrian_3d_all'] + results['entire_area']['Cyclist_3d_all']) / 3} \n"
    #         f"Driving corridor area: \n"
    #         f"Car: {results['roi']['Car_3d_all']} \n"
    #         f"Pedestrian: {results['roi']['Pedestrian_3d_all']} \n"
    #         f"Cyclist: {results['roi']['Cyclist_3d_all']} \n"
    #         f"mAP: {(results['roi']['Car_3d_all'] + results['roi']['Pedestrian_3d_all'] + results['roi']['Cyclist_3d_all']) / 3} \n"
    #         )

        # prog_bar = mmcv.ProgressBar(len(self))
        # model.eval()
        # for batch_idx, batch in enumerate(data_loader):
        #     gt_boxes = [batch["gt_bboxes_3d"][0].data[0][0].tensor]
        #     gt_labels = [batch["gt_labels_3d"][0].data[0][0]]
        #     img_metas = img_metas = [
        #         {
        #             "path": transform_path(
        #                 batch["img_metas"][0].data[0][0]["pts_filename"]
        #             ),
        #             "box_type_3d": LiDARInstance3DBoxes,
        #         }
        #     ]

        #     with torch.no_grad():
        #         preds = model(return_loss=False, rescale=True, **batch)

        #     # no need as bevdet already extracts the boxes, conf_scores, and labels.
        #     # if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        #     #     results = self.model.module.get_bboxes(preds, img_metas)
        #     # else:
        #     #     # get_bboxes might not be defined for bevdet
        #     #     results = model.pts_bbox_head.get_bboxes(preds, img_metas)

        #     results = [list(pred["pts_bbox"].values()) for pred in preds]

        #     result_list = [
        #         [
        #             r[0].tensor.cpu().detach().numpy(),
        #             r[1].cpu().detach().numpy(),
        #             r[2].cpu().detach().numpy(),
        #         ]
        #         for r in results
        #     ]
        #     gt_boxes_cpu = list(map(lambda x: x.cpu().detach().numpy(), gt_boxes))
        #     gt_labels_cpu = list(map(lambda x: x.cpu().detach().numpy(), gt_labels))

        #     target_list = [
        #         [gt_box, gt_label]
        #         for gt_box, gt_label in zip(gt_boxes_cpu, gt_labels_cpu)
        #     ]

        #     self.map_calculator.update(
        #         target_list,
        #         result_list,
        #         [img_meta["path"] for img_meta in img_metas],
        #     )
        #     if prefix == "test":
        #         result_dict = self.result_list_to_dict(result_list)

        #         out = list(map(self.pred_dict_to_aimotive_dict, result_dict))
        #         self.save_results(out, img_metas)

        #     # # not sure why this is needed but the centerpoint head requires this format.
        #     # gt_boxes = [
        #     #     LiDARInstance3DBoxes(gt_boxes[0], box_dim=9)
        #     # ]  # only one sample in a batch for now.

        #     prog_bar.update()
        # eval_output_dict = self.map_calculator.compute_bev(
        #     iou_thr=0.3, x_range=point_cloud_range[3]
        # )
        # print(eval_output_dict)

        # self.map_calculator.reset()

    # def _evaluate_single(
    #     self, result_path, logger=None, metric="bbox", result_name="pts_bbox"
    # ):
    #     """Evaluation for a single model in nuScenes protocol.

    #     Args:
    #         result_path (str): Path of the result file.
    #         logger (logging.Logger | str, optional): Logger used for printing
    #             related information during evaluation. Default: None.
    #         metric (str, optional): Metric name used for evaluation.
    #             Default: 'bbox'.
    #         result_name (str, optional): Result name in the metric prefix.
    #             Default: 'pts_bbox'.

    #     Returns:
    #         dict: Dictionary of evaluation details.
    #     """
    #     from nuscenes import NuScenes
    #     from nuscenes.eval.detection.evaluate import NuScenesEval

    #     output_dir = osp.join(*osp.split(result_path)[:-1])
    #     aim = AiMotive("data/aiMotive", [-50, -50, -5, 50, 50, 3], split="val")
    #     eval_set_map = {
    #         "v1.0-mini": "mini_val",
    #         "v1.0-trainval": "val",
    #     }

    #     aim_eval = AiMotiveEval(
    #         aim,
    #         config=self.eval_detection_configs,
    #         result_path=result_path,
    #         eval_set="val",
    #         output_dir=output_dir,
    #         verbose=False,
    #     )

    #     aim_eval.main(render_curves=False)

    #     # record metrics
    #     metrics = mmcv.load(osp.join(output_dir, "metrics_summary.json"))
    #     detail = dict()
    #     metric_prefix = f"{result_name}_NuScenes"
    #     for name in self.CLASSES:
    #         for k, v in metrics["label_aps"][name].items():
    #             val = float("{:.4f}".format(v))
    #             detail["{}/{}_AP_dist_{}".format(metric_prefix, name, k)] = val
    #         for k, v in metrics["label_tp_errors"][name].items():
    #             val = float("{:.4f}".format(v))
    #             detail["{}/{}_{}".format(metric_prefix, name, k)] = val
    #         for k, v in metrics["tp_errors"].items():
    #             val = float("{:.4f}".format(v))
    #             detail["{}/{}".format(metric_prefix, self.ErrNameMapping[k])] = val

    #     detail["{}/NDS".format(metric_prefix)] = metrics["nd_score"]
    #     detail["{}/mAP".format(metric_prefix)] = metrics["mean_ap"]
    #     return detail


    #format_results with JSON file
    # def format_results(
    #     self, results, jsonfile_prefix=None, save_name="PointPillars_.json"
    # ):
    #     """Format the results to json (standard format for COCO evaluation).

    #     Args:
    #         results (list[dict]): Testing results of the dataset.
    #         jsonfile_prefix (str): The prefix of json files. It includes
    #             the file path and the prefix of filename, e.g., "a/b/prefix".
    #             If not specified, a temp file will be created. Default: None.

    #     Returns:
    #         tuple: Returns (result_files, tmp_dir), where `result_files` is a
    #             dict containing the json filepaths, `tmp_dir` is the temporal
    #             directory created for saving json files when
    #             `jsonfile_prefix` is not specified.
    #     """
    #     assert isinstance(results, list), "results must be a list"
    #     assert len(results) == len(
    #         self
    #     ), "The length of results is not equal to the dataset len: {} != {}".format(
    #         len(results), len(self)
    #     )

    #     if jsonfile_prefix is None:
    #         tmp_dir = tempfile.TemporaryDirectory()
    #         jsonfile_prefix = osp.join(tmp_dir.name, "results")
    #     else:
    #         tmp_dir = None

    #     # currently the output prediction results could be in two formats
    #     # 1. list of dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...)
    #     # 2. list of dict('pts_bbox' or 'img_bbox':
    #     #     dict('boxes_3d': ..., 'scores_3d': ..., 'labels_3d': ...))
    #     # this is a workaround to enable evaluation of both formats on nuScenes
    #     # refer to https://github.com/open-mmlab/mmdetection3d/issues/449
    #     if not ("pts_bbox" in results[0] or "img_bbox" in results[0]):
    #         result_files = self._format_bbox(results, jsonfile_prefix, save_name)
    #     else:
    #         # should take the inner dict out of 'pts_bbox' or 'img_bbox' dict
    #         result_files = dict()
    #         for name in results[0]:
    #             print(f"\nFormating bboxes of {name}")
    #             results_ = [out[name] for out in results]
    #             tmp_file_ = osp.join(jsonfile_prefix, name)
    #             result_files.update(
    #                 {name: self._format_bbox(results_, tmp_file_, save_name)}
    #             )
    #     return result_files, tmp_dir
    

    #This is used toget pkl fle -> It was commented in order to get json file:
    def format_results(self,
                       outputs,
                       pklfile_prefix=None,
                       submission_prefix=None):
        """Format the results to pkl file.

        Args:
            outputs (list[dict]): Testing results of the dataset.
            pklfile_prefix (str): The prefix of pkl files. It includes
                the file path and the prefix of filename, e.g., "a/b/prefix".
                If not specified, a temp file will be created. Default: None.
            submission_prefix (str): The prefix of submitted files. It
                includes the file path and the prefix of filename, e.g.,
                "a/b/prefix". If not specified, a temp file will be created.
                Default: None.

        Returns:
            tuple: (result_files, tmp_dir), result_files is a dict containing
                the json filepaths, tmp_dir is the temporal directory created
                for saving json files when jsonfile_prefix is not specified.
        """
        if pklfile_prefix is None:
            tmp_dir = tempfile.TemporaryDirectory()
            pklfile_prefix = osp.join(tmp_dir.name, 'results')
        else:
            tmp_dir = None

        if not isinstance(outputs[0], dict):
            result_files = self.bbox2result_kitti2d(outputs, self.CLASSES,
                                                    pklfile_prefix,
                                                    submission_prefix)
        elif 'pts_bbox' in outputs[0] or 'img_bbox' in outputs[0]:
            result_files = dict()
            for name in outputs[0]:
                results_ = [out[name] for out in outputs]
                pklfile_prefix_ = pklfile_prefix + name
                if submission_prefix is not None:
                    submission_prefix_ = submission_prefix + name
                else:
                    submission_prefix_ = None
                if 'img' in name:
                    result_files = self.bbox2result_kitti2d(
                        results_, self.CLASSES, pklfile_prefix_,
                        submission_prefix_)
                else:
                    result_files_ = self.bbox2result_kitti(
                        results_, self.CLASSES, pklfile_prefix_,
                        submission_prefix_)
                result_files[name] = result_files_
        else:
            result_files = self.bbox2result_kitti(outputs, self.CLASSES,
                                                  pklfile_prefix,
                                                  submission_prefix)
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
                if np.sqrt(nusc_box.velocity[0] ** 2 + nusc_box.velocity[1] ** 2) > 0.2:
                    if name in [
                        "car",
                        "construction_vehicle",
                        "bus",
                        "truck",
                        "trailer",
                    ]:
                        attr = "vehicle.moving"
                    elif name in ["bicycle", "motorcycle"]:
                        attr = "cycle.with_rider"
                    else:
                        # attr = self.DefaultAttribute[name]
                        attr = "test"
                else:
                    if name in ["pedestrian"]:
                        attr = "pedestrian.standing"
                    elif name in ["bus"]:
                        attr = "vehicle.stopped"
                    else:
                        # attr = self.DefaultAttribute[name]
                        attr = "test"
                nusc_anno = dict(
                    sample_token=sample_token,
                    translation=nusc_box.center.tolist(),
                    size=nusc_box.wlh.tolist(),
                    rotation=nusc_box.orientation.elements.tolist(),
                    velocity=nusc_box.velocity[:2],
                    detection_name=name,
                    detection_score=float(scores[i]),
                    attribute_name=attr,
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
    
def show(self, results, out_dir, show=True, pipeline=None):
    """Results visualization.

    Args:
        results (list[dict]): List of bounding boxes results.
        out_dir (str): Output directory of visualization result.
        show (bool): Whether to visualize the results online.
            Default: False.
        pipeline (list[dict], optional): raw data loading for showing.
            Default: None.
    """
    assert out_dir is not None, 'Expect out_dir, got none.'
    pipeline = self._get_pipeline(pipeline)
    for i, result in enumerate(results):
        if 'pts_bbox' in result.keys():
            result = result['pts_bbox']
        data_info = self.data_infos[i]
        pts_path = data_info['point_cloud']['velodyne_path']
        file_name = osp.split(pts_path)[-1].split('.')[0]
        points, img_metas, img = self._extract_data(
            i, pipeline, ['points', 'img_metas', 'img'])
        points = points.numpy()
        # for now we convert points into depth mode
        points = Coord3DMode.convert_point(points, Coord3DMode.LIDAR,
                                            Coord3DMode.DEPTH)
        gt_bboxes = self.get_ann_info(i)['gt_bboxes_3d'].tensor.numpy()
        show_gt_bboxes = Box3DMode.convert(gt_bboxes, Box3DMode.LIDAR,
                                            Box3DMode.DEPTH)
        pred_bboxes = result['boxes_3d'].tensor.numpy()
        show_pred_bboxes = Box3DMode.convert(pred_bboxes, Box3DMode.LIDAR,
                                                Box3DMode.DEPTH)
        show_result(points, show_gt_bboxes, show_pred_bboxes, out_dir,
                    file_name, show)

        # multi-modality visualization
        if self.modality['use_camera'] and 'lidar2img' in img_metas.keys():
            img = img.numpy()
            # need to transpose channel to first dim
            img = img.transpose(1, 2, 0)
            show_pred_bboxes = LiDARInstance3DBoxes(
                pred_bboxes, origin=(0.5, 0.5, 0))
            show_gt_bboxes = LiDARInstance3DBoxes(
                gt_bboxes, origin=(0.5, 0.5, 0))
            show_multi_modality_result(
                img,
                show_gt_bboxes,
                show_pred_bboxes,
                img_metas['lidar2img'],
                out_dir,
                file_name,
                box_mode='lidar',
                show=show)
def convert_valid_bboxes(self, box_dict, info):
        """Convert the predicted boxes into valid ones.

        Args:
            box_dict (dict): Box dictionaries to be converted.

                - boxes_3d (:obj:`LiDARInstance3DBoxes`): 3D bounding boxes.
                - scores_3d (torch.Tensor): Scores of boxes.
                - labels_3d (torch.Tensor): Class labels of boxes.
            info (dict): Data info.

        Returns:
            dict: Valid predicted boxes.

                - bbox (np.ndarray): 2D bounding boxes.
                - box3d_camera (np.ndarray): 3D bounding boxes in
                    camera coordinate.
                - box3d_lidar (np.ndarray): 3D bounding boxes in
                    LiDAR coordinate.
                - scores (np.ndarray): Scores of boxes.
                - label_preds (np.ndarray): Class label predictions.
                - sample_idx (int): Sample index.
        """
        # TODO: refactor this function
        box_preds = box_dict['boxes_3d']
        scores = box_dict['scores_3d']
        labels = box_dict['labels_3d']
        # sample_idx = info['image']['image_idx']
        sample_idx = info['token']
        box_preds.limit_yaw(offset=0.5, period=np.pi * 2)

        if len(box_preds) == 0:
            return dict(
                bbox=np.zeros([0, 4]),
                box3d_camera=np.zeros([0, 7]),
                box3d_lidar=np.zeros([0, 7]),
                scores=np.zeros([0]),
                label_preds=np.zeros([0, 4]),
                sample_idx=sample_idx)

        # rect = info['calib']['R0_rect'].astype(np.float32)
        # rect = info['cams']['Front_Cam']['sensor2lidar_rotation'].astype(np.float32)
        rect =  np.eye(4, dtype=np.float32)

        # # Trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
        # Trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)

        # Trv2c = np.array([[-0.0079802, -0.9998541, 0.0151049],
        #                     [0.151, 0.118497, -0.0159445],
        #                     [-0.9928264, 0.9929224, -0.0061331],
        #                     [0.1186069, -0.915, 0]], dtype=np.float32)

        Tr_velo_to_cam_str = "-0.007980200000000000 -0.999854100000000000 0.015104900000000000 0.151000000000000000 0.118497000000000000 -0.015944500000000000 -0.992826400000000000 -0.461000000000000000 0.992922400000000000 -0.006133100000000000 0.118606900000000000 -0.915000000000000000"
        Tr_velo_to_cam_values = np.array([float(x) for x in Tr_velo_to_cam_str.split()]).astype(np.float32)

        # Reshape to 3x4 matrix
        Trv2c = Tr_velo_to_cam_values.reshape(3, 4)

        # Append [0, 0, 0, 1] as the last row
        Trv2c = np.vstack([Trv2c, [0, 0, 0, 1]])

        
        # img_shape = info['image']['image_shape']
        img_shape = [1216, 1936]
        # P2 = info['calib']['P2'].astype(np.float32)
        # P2 = box_preds.tensor.new_tensor(P2)
        P2_str = "1495.468642 0.0 961.272442 0.0 0.0 1495.468642 624.89592 0.0 0.0 0.0 1.0 0.0"
        P2_values = np.array([float(x) for x in P2_str.split()]).astype(np.float32)
        # Reshape P2 to 3x4 matrix
        P2 = P2_values.reshape(3, 4)

        P2 = box_preds.tensor.new_tensor(P2)


        box_preds_camera = box_preds.convert_to(Box3DMode.CAM, rect @ Trv2c)

        box_corners = box_preds_camera.corners
        box_corners_in_image = points_cam2img(box_corners, P2)
        # box_corners_in_image: [N, 8, 2]
        minxy = torch.min(box_corners_in_image, dim=1)[0]
        maxxy = torch.max(box_corners_in_image, dim=1)[0]
        box_2d_preds = torch.cat([minxy, maxxy], dim=1)
        # Post-processing
        # check box_preds_camera
        image_shape = box_preds.tensor.new_tensor(img_shape)
        valid_cam_inds = ((box_2d_preds[:, 0] < image_shape[1]) &
                          (box_2d_preds[:, 1] < image_shape[0]) &
                          (box_2d_preds[:, 2] > 0) & (box_2d_preds[:, 3] > 0))
        # check box_preds
        limit_range = box_preds.tensor.new_tensor([0, -40, -3, 70.4, 40, 0.0] )#self.pcd_limit_range
        valid_pcd_inds = ((box_preds.center > limit_range[:3]) &
                          (box_preds.center < limit_range[3:]))
        valid_inds = valid_cam_inds & valid_pcd_inds.all(-1)

        if valid_inds.sum() > 0:
            return dict(
                bbox=box_2d_preds[valid_inds, :].numpy(),
                box3d_camera=box_preds_camera[valid_inds].tensor.numpy(),
                box3d_lidar=box_preds[valid_inds].tensor.numpy(),
                scores=scores[valid_inds].numpy(),
                label_preds=labels[valid_inds].numpy(),
                sample_idx=sample_idx)
        else:
            return dict(
                bbox=np.zeros([0, 4]),
                box3d_camera=np.zeros([0, 7]),
                box3d_lidar=np.zeros([0, 7]),
                scores=np.zeros([0]),
                label_preds=np.zeros([0, 4]),
                sample_idx=sample_idx)
