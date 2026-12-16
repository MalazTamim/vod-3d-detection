# nuScenes dev-kit.
# Code written by Oscar Beijbom, 2019.

import json
from typing import Dict, Tuple
import os
import numpy as np
import tqdm
from pyquaternion import Quaternion

from nuscenes import NuScenes
from nuscenes.eval.common.data_classes import EvalBoxes
from .aim_data_classes import DetectionBox

# from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.eval.tracking.data_classes import TrackingBox
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import points_in_box
from nuscenes.utils.splits import create_splits_scenes
from .annotation import Annotation
from .aim_data_classes import DetectionConfig
from mmdet3d.datasets.aimotive_.custom_utils import (
    combine_scene_with_frame_id,
    CATEGORY_MAPPING,
    CLASS_MAPPING,
)


def category_to_detection_name(category_name: str):
    """
    Default label mapping from nuScenes to nuScenes detection classes.
    Note that pedestrian does not include personal_mobility, stroller and wheelchair.
    :param category_name: Generic nuScenes class.
    :return: nuScenes detection class.
    """
    detection_mapping = {
        "car": "car",
        "truck/bus": "truck/bus",
        "motorcycle": "motorcycle",
        "pedestrian": "pedestrian",
    }

    if category_name in detection_mapping:
        return detection_mapping[category_name]
    else:
        return "other"


def find_index_of_frame(frame_id, paths_array):
    # Iterate over the paths array
    for index, path in enumerate(paths_array):
        # Check if the frame ID is in the current path
        if frame_id in path:
            return index  # Return the index if found
    return -1  # Return -1 if the frame ID is not found in any path


def load_prediction(
    result_path: str, max_boxes_per_sample: int, box_cls, verbose: bool = False
) -> Tuple[EvalBoxes, Dict]:
    """
    Loads object predictions from file.
    :param result_path: Path to the .json result file provided by the user.
    :param max_boxes_per_sample: Maximim number of boxes allowed per sample.
    :param box_cls: Type of box to load, e.g. DetectionBox or TrackingBox.
    :param verbose: Whether to print messages to stdout.
    :return: The deserialized results and meta data.
    """

    # Load from file and check that the format is correct.
    with open(result_path) as f:
        data = json.load(f)
    assert "results" in data, (
        "Error: No field `results` in result file. Please note that the result format changed."
        "See https://www.nuscenes.org/object-detection for more information."
    )

    # Deserialize results and get meta data.
    all_results = EvalBoxes.deserialize(data["results"], box_cls)
    meta = data["meta"]
    if verbose:
        print(
            "Loaded results from {}. Found detections for {} samples.".format(
                result_path, len(all_results.sample_tokens)
            )
        )

    # Check that each sample has no more than x predicted boxes.
    for sample_token in all_results.sample_tokens:
        assert len(all_results.boxes[sample_token]) <= max_boxes_per_sample, (
            "Error: Only <= %d boxes per sample allowed!" % max_boxes_per_sample
        )

    return all_results, meta


def load_gt(nusc, eval_split: str, box_cls, verbose: bool = False) -> EvalBoxes:
    """
    Loads ground truth boxes from DB.
    :param nusc: A NuScenes instance.
    :param eval_split: The evaluation split for which we load GT boxes.
    :param box_cls: Type of box to load, e.g. DetectionBox or TrackingBox.
    :param verbose: Whether to print messages to stdout.
    :return: The GT boxes.
    """
    # Init.
    # if box_cls == DetectionBox:
    #     attribute_map = {a['token']: a['name'] for a in nusc.attribute}

    if verbose:
        print(
            "Loading annotations for {} split from nuScenes version: {}".format(
                eval_split, nusc.version
            )
        )
    # Read out all sample_tokens in DB.
    sample_tokens = [
        combine_scene_with_frame_id(frame_path) for frame_path in nusc.dataset_index
    ]
    assert len(sample_tokens) > 0, "Error: Database has no samples!"

    # Only keep samples from this split.
    splits = create_splits_scenes()

    # # Check compatibility of split with nusc_version.
    # version = nusc.split
    # if eval_split in {'train', 'val', 'train_detect', 'train_track'}:
    #     assert version.endswith('trainval'), \
    #         'Error: Requested split {} which is not compatible with NuScenes version {}'.format(eval_split, version)
    # elif eval_split in {'mini_train', 'mini_val'}:
    #     assert version.endswith('mini'), \
    #         'Error: Requested split {} which is not compatible with NuScenes version {}'.format(eval_split, version)
    # elif eval_split == 'test':
    #     assert version.endswith('test'), \
    #         'Error: Requested split {} which is not compatible with NuScenes version {}'.format(eval_split, version)
    # else:
    #     raise ValueError('Error: Requested split {} which this function cannot map to the correct NuScenes version.'
    #                      .format(eval_split))

    if eval_split == "test":
        # Check that you aren't trying to cheat :).
        assert (
            len(nusc.sample_annotation) > 0
        ), "Error: You are trying to evaluate on the test set but you do not have the annotations!"

    # sample_tokens = []
    # for sample_token in sample_tokens_all:
    #     scene_token = get_scene_id(nusc.dataset_index[find_index_of_frame(sample_token, nusc.dataset_index)])
    #     scene_record = nusc.get('scene', scene_token)
    #     if scene_record['name'] in splits[eval_split]:
    #         sample_tokens.append(sample_token)

    all_annotations = EvalBoxes()

    # Load annotations and filter predictions and annotations.
    tracking_id_set = set()
    for frame_path in tqdm.tqdm(nusc.dataset_index, leave=verbose):
        sample_annotations = Annotation(frame_path)

        sample_boxes = []
        for object in sample_annotations.objects:
            cls = CLASS_MAPPING.get(CATEGORY_MAPPING.get(object["ObjectType"]))
            if box_cls == DetectionBox:
                if cls != "other":
                    # Get label name in detection task and filter unused labels.
                    detection_name = category_to_detection_name(
                        CLASS_MAPPING.get(CATEGORY_MAPPING.get(object["ObjectType"]))
                    )
                    if detection_name is None:
                        continue

                    sample_boxes.append(
                        box_cls(
                            sample_token=combine_scene_with_frame_id(frame_path),
                            translation=[
                                object["BoundingBox3D Origin X"],
                                object["BoundingBox3D Origin Y"],
                                object["BoundingBox3D Origin Z"],
                            ],
                            size=[
                                object["BoundingBox3D Extent X"],
                                object["BoundingBox3D Extent Y"],
                                object["BoundingBox3D Extent Z"],
                            ],
                            rotation=[
                                object["BoundingBox3D Orientation Quat W"],
                                object["BoundingBox3D Orientation Quat X"],
                                object["BoundingBox3D Orientation Quat Y"],
                                object["BoundingBox3D Orientation Quat Z"],
                            ],
                            velocity=[
                                object["Relative Velocity X"],
                                object["Relative Velocity Y"],
                            ],
                            attribute_name="",
                            detection_name=detection_name,
                            detection_score=-1.0,  # GT samples do not have a score.
                        )
                    )
            else:
                raise NotImplementedError("Error: Invalid box_cls %s!" % box_cls)

        all_annotations.add_boxes(combine_scene_with_frame_id(frame_path), sample_boxes)

    if verbose:
        print(
            "Loaded ground truth annotations for {} samples.".format(
                len(all_annotations.sample_tokens)
            )
        )

    return all_annotations


def add_center_dist(nusc: NuScenes, eval_boxes: EvalBoxes):
    """
    Adds the cylindrical (xy) center distance from ego vehicle to each box.
    :param nusc: The NuScenes instance.
    :param eval_boxes: A set of boxes, either GT or predictions.
    :return: eval_boxes augmented with center distances.
    """
    for sample_token in eval_boxes.sample_tokens:
        for box in eval_boxes[sample_token]:
            # Both boxes and ego pose are given in global coord system, so distance can be calculated directly.
            # Note that the z component of the ego pose is 0.
            ego_translation = (
                box.translation[0],
                box.translation[1],
                box.translation[2],
            )
            if isinstance(box, DetectionBox) or isinstance(box, TrackingBox):
                box.ego_translation = ego_translation
            else:
                raise NotImplementedError

    return eval_boxes


def filter_eval_boxes(
    nusc: NuScenes,
    eval_boxes: EvalBoxes,
    max_dist: Dict[str, float],
    verbose: bool = False,
) -> EvalBoxes:
    """
    Applies filtering to boxes. Distance, bike-racks and points per box.
    :param nusc: An instance of the NuScenes class.
    :param eval_boxes: An instance of the EvalBoxes class.
    :param max_dist: Maps the detection name to the eval distance threshold for that class.
    :param verbose: Whether to print to stdout.
    """
    class_field = _get_box_class_field(eval_boxes)
    for ind, sample_token in enumerate(eval_boxes.sample_tokens):
        eval_boxes.boxes[sample_token] = [
            box
            for box in eval_boxes[sample_token]
            if box.ego_dist < max_dist[box.__getattribute__(class_field)]
        ]
    return eval_boxes


def _get_box_class_field(eval_boxes: EvalBoxes) -> str:
    """
    Retrieve the name of the class field in the boxes.
    This parses through all boxes until it finds a valid box.
    If there are no valid boxes, this function throws an exception.
    :param eval_boxes: The EvalBoxes used for evaluation.
    :return: The name of the class field in the boxes, e.g. detection_name or tracking_name.
    """
    assert len(eval_boxes.boxes) > 0
    box = None
    for val in eval_boxes.boxes.values():
        if len(val) > 0:
            box = val[0]
            break
    if isinstance(box, DetectionBox):
        class_field = "detection_name"
    elif isinstance(box, TrackingBox):
        class_field = "tracking_name"
    else:
        raise Exception("Error: Invalid box type: %s" % box)

    return class_field


def config_factory(configuration_name: str) -> DetectionConfig:
    """
    Creates a DetectionConfig instance that can be used to initialize a NuScenesEval instance.
    Note that this only works if the config file is located in the nuscenes/eval/detection/configs folder.
    :param configuration_name: Name of desired configuration in eval_detection_configs.
    :return: DetectionConfig instance.
    """

    # Check if config exists.
    this_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_path = os.path.join(this_dir, "%s.json" % configuration_name)
    assert os.path.exists(cfg_path), "Requested unknown configuration {}".format(
        configuration_name
    )

    # Load config file and deserialize it.
    with open(cfg_path, "r") as f:
        data = json.load(f)
    cfg = DetectionConfig.deserialize(data)

    return cfg
