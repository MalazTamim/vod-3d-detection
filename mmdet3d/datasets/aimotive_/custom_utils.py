import open3d as o3d
import threading
import re
import numpy as np
import json
import cv2
import os
from scipy.spatial.transform import Rotation as R
from pyquaternion import Quaternion
from PIL import Image
import torch
from mmdet3d.datasets.aimotive_.camera_params import CameraParams
from mmdet3d.datasets.aimotive_.sensor_models import (
    CameraPinhole,
    CameraMei,
    CameraPinholeDistorted,
)
from collections import OrderedDict
import copy
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes as LB

debug_frames = [
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/val/urban/20210728-063719-00.08.30-00.08.45@Yoda/dynamic/box/3d_body/frame_0007746.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/val/urban/20210728-063719-00.08.30-00.08.45@Yoda/dynamic/box/3d_body/frame_0007747.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/val/highway/20210401-074452-00.01.30-00.01.45@Jarvis/dynamic/box/3d_body/frame_0011110.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/val/highway/20210401-074452-00.01.30-00.01.45@Jarvis/dynamic/box/3d_body/frame_0011111.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/val/urban/20210728-063719-00.08.00-00.08.15@Yoda/dynamic/box/3d_body/frame_0007417.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/val/urban/20210728-063719-00.08.00-00.08.15@Yoda/dynamic/box/3d_body/frame_0007418.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/urban/20210727-144024-00.04.15-00.04.30@Yoda/dynamic/box/3d_body/frame_0003992.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/urban/20210727-144024-00.04.15-00.04.30@Yoda/dynamic/box/3d_body/frame_0003993.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/highway/20210401-093047-00.15.00-00.15.15@Jarvis/dynamic/box/3d_body/frame_0013575.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/highway/20210401-093047-00.15.00-00.15.15@Jarvis/dynamic/box/3d_body/frame_0013576.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/night/20210810-223037-00.20.45-00.21.00@Yoda/dynamic/box/3d_body/frame_0018888.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/night/20210810-223037-00.20.45-00.21.00@Yoda/dynamic/box/3d_body/frame_0018889.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/urban/20210727-144024-00.04.15-00.04.30@Yoda/dynamic/box/3d_body/frame_0004013.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/urban/20210727-144024-00.04.15-00.04.30@Yoda/dynamic/box/3d_body/frame_0004013.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/highway/20210401-093047-00.33.30-00.33.45@Jarvis/dynamic/box/3d_body/frame_0030237.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/highway/20210512-140820-01.04.30-01.04.45@Yoda/dynamic/box/3d_body/frame_0058123.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/rain/20210427-130007-00.54.00-00.54.15@Jarvis/dynamic/box/3d_body/frame_0048664.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/night/20210723-222803-00.17.45-00.18.00@Yoda/dynamic/box/3d_body/frame_0016192.json",
    "/home/ge23gaz/workspace/BEVDet/data/aiMotive/train/night/20210817-210650-00.14.30-00.14.45@Yoda/dynamic/box/3d_body/frame_0013124.json",
]

nus_to_aim_cls_mapping = {
    0: 0,
    1: 1,
    2: 1,
    3: 1,
    4: 4,
    5: 4,
    6: 2,
    7: 4,
    8: 3,
    9: 4,
}

color_map = {
    "car": (0, 0, 255),  # red
    "truck/bus": (255, 0, 0),  # blue
    "motorcycle": (0, 255, 0),  # green
    "pedestrian": (0, 255, 255),  # yellow
    "other": (128, 0, 128),  # purple
}

CATEGORY_MAPPING = {
    "CAR": 0,
    "Size_vehicle_m": 0,
    "TRUCK": 1,
    "BUS": 1,
    "TRUCK/BUS": 1,
    "TRAIN": 1,
    "Size_vehicle_xl": 1,
    "VAN": 1,
    "PICKUP": 1,
    "MOTORCYCLE": 2,
    "RIDER": 2,
    "BICYCLE": 2,
    "BIKE": 2,
    "Two_wheel_without_rider": 2,
    "Rider": 2,
    "OTHER_RIDEABLE": 2,
    "OTHER-RIDEABLE": 2,
    "PEDESTRIAN": 3,
    "BABY_CARRIAGE": 3,
    "SHOPPING-CART": 4,
    "OTHER-OBJECT": 4,
    "TRAILER": 1,
}

CLASS_MAPPING = {
    0: "car",
    1: "truck/bus",
    2: "motorcycle",
    3: "pedestrian",
    4: "other",
}

virtual_cams = [
    "F_MIDLONGRANGECAM_CL",
    "B_MIDRANGECAM_C",
    "MF_FISHEYE_L",
    "MB_FISHEYE_L",
    "MF_FISHEYE_R",
    "MB_FISHEYE_R",
]

R_Z_forward_to_body = R.from_matrix(
    np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
)


def run_visualizer(point_clouds, colors):
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

    vis = o3d.visualization.Visualizer()
    vis.create_window()

    for points, color in zip(point_clouds, colors):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3].astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(np.tile(color, (len(points), 1)))
        vis.add_geometry(pcd)

    vis.add_geometry(axis)
    vis.run()
    vis.destroy_window()


def visualize_point_clouds(point_clouds, colors):
    if len(point_clouds) != len(colors):
        raise ValueError("The number of point clouds and colors must be the same")

    vis_thread = threading.Thread(target=run_visualizer, args=(point_clouds, colors))
    vis_thread.start()

    input("Press Enter to continue...")

    vis_thread.join()


def visualize_transforms(transforms):
    """
    Visualize a list of 3D transformations using Open3D.

    :param transforms: A list of 4x4 transformation matrices.
    """

    vis = o3d.visualization.Visualizer()
    vis.create_window()

    main_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=2.0, origin=[0, 0, 0]
    )
    vis.add_geometry(main_frame)

    for i, transform in enumerate(transforms):
        if transform.shape != (4, 4):
            raise ValueError(f"Transform {i} must be a 4x4 matrix.")

        # Create an axis frame for the transformed frame
        transformed_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.8, origin=[0, 0, 0]
        )

        transformed_frame.transform(transform)

        vis.add_geometry(transformed_frame)

    while True:
        vis.poll_events()
        vis.update_renderer()


def visualize_depth(depth_image, output_path="depth_image.png"):
    """
    Visualize a depth image and save it as an RGB image.

    Parameters:
    depth_image (numpy.ndarray): A single depth image.
    output_path (str): Path to save the RGB image.
    """
    # Normalize the depth image
    depth_image = depth_image.cpu().numpy()
    normalized_depth = (depth_image - depth_image.min()) / (
        depth_image.max() - depth_image.min()
    )
    normalized_depth = (normalized_depth * 255).astype(np.uint8)

    # Apply a colormap for better visualization (optional)
    colored_depth = cv2.applyColorMap(normalized_depth, cv2.COLORMAP_JET)

    cv2.imwrite(output_path, colored_depth)

    print(f"Depth image saved to {output_path}")


def apply_gamma_correction(image, gamma=0.5):
    # Build a lookup table mapping pixel values [0, 255] to their adjusted gamma values
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]).astype(
        np.uint8
    )

    return cv2.LUT(image, table)


def visualize_depth_images(depth_images, save_path):
    if len(depth_images) not in [4, 6]:
        raise ValueError(
            "Expected 4 or 6 depth images, got {}".format(len(depth_images))
        )

    max_height = max(image.shape[0] for image in depth_images)
    max_width = max(image.shape[1] for image in depth_images)
    canvas = np.zeros((3 * max_height, 3 * max_width, 3), dtype=np.uint8)

    if len(depth_images) == 4:
        blank_image = np.zeros((max_height, max_width), dtype=np.uint8)
        depth_images.insert(3, blank_image)
        depth_images.append(blank_image)

    positions = [
        (0, 1),
        (2, 1),
        (1, 0),
        (2, 0),
        (1, 2),
        (2, 2),  # Positions for up to 6 images
    ]

    for pos, depth_image in zip(positions, depth_images):
        if np.any(depth_image):  # Check if the image is not blank
            min_val, max_val = depth_image.min(), depth_image.max()

            normalized_depth = np.zeros_like(depth_image, dtype=np.float32)
            if max_val != min_val:  # Avoid division by zero if there's no range
                normalized_depth = (depth_image - min_val) / (max_val - min_val)
                normalized_depth = (normalized_depth * 255).astype(np.uint8)

            gamma_corrected_depth = apply_gamma_correction(normalized_depth, 3.0)

            colored_depth = cv2.applyColorMap(gamma_corrected_depth, cv2.COLORMAP_JET)
        else:
            colored_depth = np.stack((depth_image,) * 3, axis=-1)

        start_y, start_x = pos[0] * max_height, pos[1] * max_width
        canvas[
            start_y : start_y + colored_depth.shape[0],
            start_x : start_x + colored_depth.shape[1],
        ] = colored_depth

    cv2.imwrite(save_path, canvas)
    print(f"Depth image canvas saved to {save_path}")


def create_camera_canvas(images, save_path):
    """
    Create a canvas with images from up to six different cameras placed in specified bins.
    If only four images are provided, fill the missing positions with blank images.

    :param images: Array of up to six images.
    :param save_path: Path to save the output canvas image.
    """

    if len(images) == 1:
        cv2.imwrite(save_path, images[0])
        return
    if len(images) not in [4, 6]:
        raise ValueError("Expected 4 or 6 images, got {}".format(len(images)))


    max_height = max(image.shape[0] for image in images)
    max_width = max(image.shape[1] for image in images)

    canvas = np.zeros((3 * max_height, 3 * max_width, 3), dtype=np.uint8)

    if len(images) == 4:
        blank_image = np.zeros((max_height, max_width, 3), dtype=np.uint8)
        images.insert(3, blank_image)
        images.append(blank_image)

    positions = [
        (0, 1),  # Front camera
        (2, 1),  # Back camera
        (1, 0),  # Front left camera
        (2, 0),  # Back left camera (blank if only 4 images)
        (1, 2),  # Front right camera
        (2, 2),  # Back right camera (blank if only 4 images)
    ]

    for pos, image in zip(positions, images):
        start_y = pos[0] * max_height
        start_x = pos[1] * max_width
        canvas[
            start_y : start_y + image.shape[0], start_x : start_x + image.shape[1]
        ] = image

    cv2.imwrite(save_path, canvas)


def create_depth_color_map():
    colormap = np.zeros((256, 1, 3), dtype=np.uint8)

    for i in range(256):
        colormap[i, 0, 0] = 255 - i  # Red channel decreases with distance
        colormap[i, 0, 2] = i  # Blue channel increases with distance

    return colormap


def apply_custom_colormap(depth_image):
    normalized_depth = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
    normalized_depth = np.clip(normalized_depth, 0, 255).astype(np.uint8)

    custom_colormap = create_depth_color_map()

    colored_depth = cv2.applyColorMap(normalized_depth, custom_colormap)

    return colored_depth


def create_fused_images_with_depth(images, depth_images, alpha=0.5):
    if len(images) != len(depth_images):
        raise ValueError("Number of images and depth images must be the same")

    fused_images = []
    for img, depth in zip(images, depth_images):
        min_val, max_val = depth.min(), depth.max()

        normalized_depth = np.zeros_like(depth, dtype=np.float32)
        if max_val != min_val:
            normalized_depth = (depth - min_val) / (max_val - min_val)
            normalized_depth = (normalized_depth * 255).astype(np.uint8)

        gamma_corrected_depth = apply_gamma_correction(normalized_depth, 3.0)

        colored_depth = cv2.applyColorMap(gamma_corrected_depth, cv2.COLORMAP_JET)

        alpha_mask = cv2.cvtColor(gamma_corrected_depth, cv2.COLOR_GRAY2BGR) / 255.0

        fused_img = (img * (1 - alpha_mask) + alpha_mask * colored_depth).astype(
            np.uint8
        )
        fused_images.append(fused_img)

    return fused_images


def get_ego2global(frame_id, frame_path):
    folder_path = frame_path.split("/")[:-4]
    egomotion_path = os.path.join(
        "/".join(folder_path), "sensor", "gnssins", "egomotion.json"
    )
    with open(egomotion_path) as f:
        egomotion = json.load(f)
    RT_main_frame = np.array(egomotion[str(int(frame_id))]).reshape(4, 4)
    return RT_main_frame


def get_egomotion(data_folder):
    egomotion_path = os.path.join(data_folder, "sensor", "gnssins", "egomotion.json")
    with open(egomotion_path) as f:
        egomotion = json.load(f)
    return egomotion


def get_rot(h):
    return torch.Tensor(
        [
            [np.cos(h), np.sin(h)],
            [-np.sin(h), np.cos(h)],
        ]
    )


def virtualize_cameras(cam_infos, cam_images, reference_intrinsic, zero_rot):
    cam_images = [np.array(jpeg_image) for jpeg_image in cam_images]
    new_images = []
    cam_names = virtual_cams

    for idx, virtual_cam_name in enumerate(cam_names):
        if virtual_cam_name in cam_infos:
            # Existing camera info is used
            camera = cam_infos[virtual_cam_name]
        else:
            # For virtual cameras, use the base camera info and modify
            base_cam_name = next(
                (
                    name
                    for name in cam_infos.keys()
                    if all(sub in virtual_cam_name for sub in name.split("_"))
                ),
                None,
            )
            camera = cam_infos.get(base_cam_name, dict())  # Get the base camera info

        cam_infos[virtual_cam_name] = copy.deepcopy(camera)

        is_pinhole = (
            cam_infos[virtual_cam_name]["camera_params"].camera_model
            == "opencv_pinhole"
        )
        if idx == 3 or idx == 4:
            image = cam_images[idx - 1]
        elif idx == 5:
            image = cam_images[idx - 2]
        else:
            image = cam_images[idx]
        if is_pinhole:
            new_img, new_intrinsic, new_extrinsic = create_virtual_image(
                image,
                cam_infos[virtual_cam_name]["camera_params"],
                reference_intrinsic[:3, :],
                zero_rot,
            )
            cam_infos[virtual_cam_name]["cam_intrinsic"] = new_intrinsic[:3, :3]
            (
                sensor2ego_translation,
                sensor2ego_quaternion,
            ) = matrix_to_translation_quaternion(np.linalg.inv(new_extrinsic))
            cam_infos[virtual_cam_name][
                "sensor2ego_translation"
            ] = sensor2ego_translation
            cam_infos[virtual_cam_name]["sensor2ego_rotation"] = sensor2ego_quaternion
            cam_infos[virtual_cam_name]["sensor2lidar_rotation"] = np.linalg.inv(
                new_extrinsic
            )[:3, :3]
            cam_infos[virtual_cam_name][
                "sensor2lidar_translation"
            ] = sensor2ego_translation
            new_images.append(new_img)
        else:
            if cam_infos[virtual_cam_name]["name"] == "back_cam":
                new_img, new_intrinsic, new_extrinsic = create_virtual_image(
                    image,
                    cam_infos[virtual_cam_name]["camera_params"],
                    reference_intrinsic[:3, :],
                    zero_rot,
                )
                cam_infos[virtual_cam_name]["cam_intrinsic"] = new_intrinsic[:3, :3]
                (
                    sensor2ego_translation,
                    sensor2ego_quaternion,
                ) = matrix_to_translation_quaternion(np.linalg.inv(new_extrinsic))
                cam_infos[virtual_cam_name][
                    "sensor2ego_translation"
                ] = sensor2ego_translation
                cam_infos[virtual_cam_name][
                    "sensor2ego_rotation"
                ] = sensor2ego_quaternion
                cam_infos[virtual_cam_name]["sensor2lidar_rotation"] = np.linalg.inv(
                    new_extrinsic
                )[:3, :3]
                cam_infos[virtual_cam_name][
                    "sensor2lidar_translation"
                ] = sensor2ego_translation
                new_images.append(new_img)

            else:
                # Handling for fisheye cameras
                yaw = get_yaw_from_params(cam_infos[virtual_cam_name]["camera_params"])
                angle_offset = -30 if "F_F" in virtual_cam_name else 30

                new_img, new_intrinsic, new_extrinsic = create_virtual_image(
                    image,
                    cam_infos[virtual_cam_name]["camera_params"],
                    reference_intrinsic[:3, :],
                    zero_rot,
                    yaw + angle_offset,
                )

                cam_infos[virtual_cam_name]["cam_intrinsic"] = new_intrinsic[:3, :3]
                (
                    sensor2ego_translation,
                    sensor2ego_quaternion,
                ) = matrix_to_translation_quaternion(np.linalg.inv(new_extrinsic))
                cam_infos[virtual_cam_name][
                    "sensor2ego_translation"
                ] = sensor2ego_translation
                cam_infos[virtual_cam_name][
                    "sensor2ego_rotation"
                ] = sensor2ego_quaternion
                new_images.append(new_img)

    cam_infos = {k: v for k, v in cam_infos.items() if k in virtual_cams}

    cam_infos = OrderedDict(
        (cam_name, cam_infos[cam_name])
        for cam_name in virtual_cams
        if cam_name in cam_infos
    )

    return cam_infos, new_images


def create_virtual_image(
    img: np.ndarray,
    params: CameraParams,
    new_intrinsic: np.ndarray,
    zero_roll_pitch: bool = False,
    new_yaw: float = None,
):
    ext = np.linalg.inv(params.extrinsic)

    rot = R.from_matrix(ext[:3, :3])
    translation = ext[:3, 3]

    if params.xi is None:
        source_cam = CameraPinholeDistorted(
            params.intrinsic[:3, :3],
            params.dist_coeffs,
            [img.shape[0], img.shape[0]],
            rot,
            translation,
        )
    else:
        source_cam = CameraMei(
            params.intrinsic[:3, :3],
            params.xi,
            params.dist_coeffs,
            [img.shape[0], img.shape[0]],
            rot,
            translation,
        )

    if zero_roll_pitch:
        rot_euler = (rot * R_Z_forward_to_body.inv()).as_euler("XYZ", degrees=True)
        rot_euler[[0, 1]] = 0
        rot_euler[2] = rot_euler[2] if new_yaw is None else new_yaw
        rot = R.from_euler("XYZ", rot_euler, degrees=True) * R_Z_forward_to_body

    target_cam = CameraPinhole(new_intrinsic[:, :3], [704, 1280], rot, translation)

    out_img = target_cam.convert_from_cam(img, source_cam, store_cvtFunction=True)

    new_intrinsic = np.eye(4)
    new_intrinsic[:3, :3] = target_cam.intrinsic

    new_extrinsic = target_cam.RT_cam_body
    return out_img, new_intrinsic, new_extrinsic


def get_yaw_from_params(params: CameraParams) -> float:
    ext = np.linalg.inv(params.extrinsic)
    rot = R.from_matrix(ext[:3, :3])
    rot_euler = (rot * R_Z_forward_to_body.inv()).as_euler("XYZ", degrees=True)
    return rot_euler[2]


def matrix_to_translation_quaternion(matrix):
    if isinstance(matrix, np.ndarray):
        matrix_np = matrix
    elif isinstance(matrix, torch.Tensor):
        assert matrix.shape == (4, 4), "Input must be a 4x4 tensor."
        matrix_np = matrix.numpy()
    else:
        raise TypeError("Input must be either a numpy array or a torch tensor.")

    translation = matrix_np[:3, 3]

    rotation_matrix = matrix_np[:3, :3]
    quaternion = Quaternion._from_matrix(rotation_matrix, rtol=1e-04, atol=1e-04)

    # Convert the quaternion to the format [w, x, y, z]
    quaternion_nuscenes = np.array(
        [quaternion.w, quaternion.x, quaternion.y, quaternion.z]
    )

    return translation, quaternion_nuscenes


def get_frame_id(input_string):
    pattern = r"(\d+)\.json$"

    match = re.search(pattern, input_string)

    if match:
        frame_id = match.group(1)
        return frame_id
    else:
        return None


def get_scene_id(path):
    parts = path.split("/")
    for part in parts:
        if "@" in part:
            return part
    return None


def scipy_to_nuscenes(quat_scipy):
    return np.array([quat_scipy[3], quat_scipy[0], quat_scipy[1], quat_scipy[2]])


def translation_quaternion_to_matrix(translation, quaternion):
    quat = Quaternion(quaternion)
    rotation_matrix = quat.rotation_matrix
    transformation_matrix = np.zeros((4, 4))
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = translation
    transformation_matrix[3, 3] = 1
    return transformation_matrix


def process_camera_images(info, cam_names, raw_imgs):
    reference_intrinsic = info["cams"][cam_names[0]]["camera_params"].intrinsic

    use_rot = True

    cam_infos = info["cams"]

    virtualized_cameras, new_images = virtualize_cameras(
        cam_infos, raw_imgs, reference_intrinsic, use_rot
    )

    info["cams"] = virtualized_cameras

    pil_images = [Image.fromarray(image_array) for image_array in new_images]

    return info, pil_images


def get_inputs(info, cam_names, virtualize=False, dataset="aimotive"):
    if dataset == "aimotive":
        imgs = []
        result_cams = list(info["cams"].keys())
        if set(result_cams) != set(cam_names):
            cam_names = result_cams
        for idx, cam_name in enumerate(cam_names):
            cam_data = info["cams"][cam_name]
            filename = cam_data["data_path"]
            img = Image.open(filename)
            imgs.append(img)

        if virtualize:
            info, new_curr_images = process_camera_images(
                copy.deepcopy(info), cam_names, imgs
            )

            imgs = new_curr_images
    else:
        imgs = []
        result_cams = list(info["cams"].keys())
        for idx, cam_name in enumerate(result_cams):
            cam_data = info["cams"][cam_name]
            filename = cam_data["data_path"]
            img = Image.open(filename)
            imgs.append(img)

    return info, imgs


def transform_path(input_path):
    parts = input_path.split("/")

    last_part = parts[-1]
    frame_id = last_part.split(".")[0]

    new_last_part = f"box/3d_body/{frame_id}.json"
    new_path = "/".join(parts[:-2] + [new_last_part])

    return new_path


def combine_scene_with_frame_id(path):
    segments = path.split("/")
    aimotive_index = segments.index("aiMotive")

    scene_string = segments[aimotive_index + 3]

    frame_id = segments[-1].split("_")[-1].split(".")[0]

    combined_identifier = f"{scene_string}_{frame_id}"

    return combined_identifier


def check_point_in_img(points, height, width):
    valid = np.logical_and(points[:, 0] >= 0, points[:, 1] >= 0)
    valid = np.logical_and(
        valid, np.logical_and(points[:, 0] < width, points[:, 1] < height)
    )
    return valid


def clip_line_to_image(x0, y0, x1, y1, img_width, img_height):
    """
    Clip the line defined by (x0, y0) and (x1, y1) to fit within the image boundaries.
    """
    # Ensure x0, x1 are within [0, img_width] and y0, y1 are within [0, img_height]
    x0, x1 = max(0, min(x0, img_width)), max(0, min(x1, img_width))
    y0, y1 = max(0, min(y0, img_height)), max(0, min(y1, img_height))
    return int(x0), int(y0), int(x1), int(y1)


def contains(x, y, fov=60):
    coef = np.tan((fov / 2.0) * np.pi / 180)
    in_cone = (-coef * x < y) & (y < coef * x)
    return in_cone & (x > 0.5)


def ego2img_from_info(points_lidar, info, camera_name):

    lidar2lidarego = np.eye(4, dtype=np.float32)
    lidar2lidarego[:3, :3] = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
    lidar2lidarego[:3, 3] = info["lidar2ego_translation"]

    lidarego2global = np.eye(4, dtype=np.float32)
    lidarego2global[:3, :3] = Quaternion(info["ego2global_rotation"]).rotation_matrix
    lidarego2global[:3, 3] = info["ego2global_translation"]

    camego2global = np.eye(4, dtype=np.float32)
    camego2global[:3, :3] = Quaternion(
        info["cams"][camera_name]["ego2global_rotation"]
    ).rotation_matrix
    camego2global[:3, 3] = info["cams"][camera_name]["ego2global_translation"]

    cam2camego = np.eye(4, dtype=np.float32)
    cam2camego[:3, :3] = Quaternion(
        info["cams"][camera_name]["sensor2ego_rotation"]
    ).rotation_matrix
    cam2camego[:3, 3] = info["cams"][camera_name]["sensor2ego_translation"]

    lidar2cam = np.linalg.inv(camego2global @ cam2camego) @ (
        lidarego2global @ lidar2lidarego
    )

    points_camera = points_lidar[:, :3] @ lidar2cam[:3, :3].T + lidar2cam[:3, 3]

    valid = contains(points_camera[:, 2], points_camera[:, 0])

    points_camera = points_camera / points_camera[:, 2:3]

    camera2img = np.eye(4, dtype=np.float32)
    camera2img[:3, :3] = info["cams"][camera_name]["cam_intrinsic"]

    points_img = points_camera[:, :3] @ camera2img[:3, :3].T + camera2img[:3, 3]

    points_img = points_img[:, :2]

    return points_img, valid


def ego2img(points_ego, camera2ego, intrinsic, post_rot2, post_tran2):
    points_ego_homogeneous = np.concatenate(
        [points_ego, np.ones((points_ego.shape[0], 1), dtype=points_ego.dtype)], axis=1
    )

    ego2camera = np.linalg.inv(camera2ego)

    points_camera_homogeneous = points_ego_homogeneous @ ego2camera.T
    points_camera = points_camera_homogeneous[:, :3]

    valid = points_camera[:, 2] > 0.5

    points_camera = points_camera / points_camera[:, 2:3]

    camera2img = intrinsic
    points_img = points_camera @ camera2img.T
    points_img = points_img[:, :2]

    points_img = points_img @ post_rot2.T + post_tran2

    return points_img, valid


def visualize_ground_truth_boxes_from_info(
    infos,
    save_path,
    scale_factor=2,
    color_map={0: (255, 255, 0), 1: (0, 255, 255)},
    dataset="aiMotive",
):
    gt_labels = infos["gt_names"]
    gt_boxes = infos["gt_boxes"]

    if dataset == "aiMotive":
        color_map = {
            "car": (0, 0, 255),  # red
            "truck/bus": (255, 0, 0),  # blue
            "motorcycle": (0, 255, 0),  # green
            "pedestrian": (0, 255, 255),  # yellow
            "other": (128, 0, 128),  # purple
        }
        views = [
            "F_MIDLONGRANGECAM_CL",
            "B_MIDRANGECAM_C",
            "MF_FISHEYE_L",
            "MB_FISHEYE_L",
            "MF_FISHEYE_R",
            "MB_FISHEYE_R",
        ]
    elif dataset == "viewOfDelft":
        color_map = {
            "car": (255, 255, 255),  # Red
            "truck/bus": (0, 255, 0),  # Green
            "motorcycle": (255, 0, 0),  # Blue
            "Pedestrian": (0, 255, 255),  # Yellow
            "bicycle_rack": (255, 0, 0),  # Blue
            "Cyclist": (255, 0, 0),  # Blue
            "bycicle": (255, 0, 0),  # Blue
        }
        views = [
            "Front_Cam",
        ]
        gt_labels, removed_indices = filter_list_with_indices(
            gt_labels, ["Car", "Pedestrian", "Cyclist"]
        )
        gt_boxes = remove_boxes_by_indices(gt_boxes, removed_indices)

    draw_boxes_indexes_img_view = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]

    gt_boxes[:, -1] = gt_boxes[:, -1] + np.pi / 2
    width = gt_boxes[:, 4].copy()
    gt_boxes[:, 4] = gt_boxes[:, 3]
    gt_boxes[:, 3] = width
    corners_ego_gt = LB(gt_boxes, origin=(0.5, 0.5, 0.5)).corners.numpy().reshape(-1, 3)

    if dataset == "aiMotive":
        infos, imgs = get_inputs(infos, views)
    elif dataset == "viewOfDelft":
        imgs = [Image.open(infos["cams"][views[0]]["data_path"])]
    imgs = [np.array(img) for img in imgs]

    for idx, view in enumerate(views):
        corners_img, valid = ego2img_from_info(corners_ego_gt, infos["cams"][view])
        valid = np.logical_and(
            valid,
            check_point_in_img(corners_img, imgs[idx].shape[0], imgs[idx].shape[1]),
        )
        valid = valid.reshape(-1, 8)
        corners_img = corners_img.reshape(-1, 8, 2).astype(np.int)

        for aid in range(valid.shape[0]):
            for index in draw_boxes_indexes_img_view:
                x0, y0 = corners_img[aid, index[0]]
                x1, y1 = corners_img[aid, index[1]]

                x0, y0, x1, y1 = clip_line_to_image(
                    x0, y0, x1, y1, imgs[idx].shape[1], imgs[idx].shape[0]
                )

                if valid[aid, index[0]] or valid[aid, index[1]]:
                    cv2.line(
                        imgs[idx],
                        (x0, y0),
                        (x1, y1),
                        color=color_map[infos["gt_names"][aid]],
                        # color=(255, 0, 0),
                        thickness=scale_factor,
                    )
    create_camera_canvas(imgs, f"{save_path}")


def visualize_ground_truth_boxes(
    data, images, scale_factor=2, color_map={0: (255, 255, 0), 1: (0, 255, 255)}
):
    imgs = images
    color_map = {
        0: (255, 255, 255),
        1: (0, 255, 0),
        2: (255, 0, 0),
        3: (255, 255, 0),
        4: (0, 255, 255),
        5: (0, 255, 0),
        6: (0, 255, 0),
        7: (0, 255, 0),
        8: (0, 255, 0),
        9: (0, 255, 0),
        10: (0, 255, 0),
        11: (0, 255, 0),
    }
    views = [
        "F_MIDLONGRANGECAM_CL",
        "B_MIDRANGECAM_C",
        "MF_FISHEYE_L",
        "MB_FISHEYE_L",
        "MF_FISHEYE_R",
        "MB_FISHEYE_R",
    ]
    draw_boxes_indexes_img_view = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    if isinstance(data["gt_bboxes_3d"], list):
        gt_boxes = data["gt_bboxes_3d"][0].data[0][0].tensor.cpu().numpy()[:, :7]
    else:
        gt_boxes = data["gt_bboxes_3d"].data[0][0].tensor.cpu().numpy()[:, :7]
    gt_boxes[:, -1] = gt_boxes[:, -1] + np.pi / 2
    width = gt_boxes[:, 4].copy()
    gt_boxes[:, 4] = gt_boxes[:, 3]
    gt_boxes[:, 3] = width
    corners_ego_gt = LB(gt_boxes, origin=(0.5, 0.5, 0.0)).corners.numpy().reshape(-1, 3)
    if isinstance(data["gt_labels_3d"], list):
        gt_labels = data["gt_labels_3d"][0].data[0][0]
    else:
        gt_labels = data["gt_labels_3d"].data[0][0]

    for idx, img_idx in zip(
        range(
            0,
            data["img_inputs"][0][0].shape[1]
            if isinstance(data["gt_bboxes_3d"], list)
            else data["img_inputs"][0].shape[1],
            1,
        ),
        range(len(imgs)),
    ):
        if isinstance(data["img_inputs"][0], list):
            sensor2ego = data["img_inputs"][0][1][0, idx, :, :].cpu().numpy()
            intrinsic = data["img_inputs"][0][3][0, idx, :, :].cpu().numpy()
            post_rot2 = data["img_inputs"][0][4][0, idx, :, :].cpu().numpy()[:2, :2]
            post_tran2 = data["img_inputs"][0][5][0, idx, :].cpu().numpy()[:2]
        else:
            sensor2ego = data["img_inputs"][1][0, idx, :, :].cpu().numpy()
            intrinsic = data["img_inputs"][3][0, idx, :, :].cpu().numpy()
            post_rot2 = data["img_inputs"][4][0, idx, :, :].cpu().numpy()[:2, :2]
            post_tran2 = data["img_inputs"][5][0, idx, :].cpu().numpy()[:2]
        corners_img, valid = ego2img(
            corners_ego_gt, sensor2ego, intrinsic, post_rot2, post_tran2
        )
        valid = np.logical_and(
            valid,
            check_point_in_img(
                corners_img, imgs[img_idx].shape[0], imgs[img_idx].shape[1]
            ),
        )
        valid = valid.reshape(-1, 8)
        corners_img = corners_img.reshape(-1, 8, 2).astype(np.int)

        for aid in range(valid.shape[0]):
            for index in draw_boxes_indexes_img_view:
                x0, y0 = corners_img[aid, index[0]]
                x1, y1 = corners_img[aid, index[1]]

                x0, y0, x1, y1 = clip_line_to_image(
                    x0, y0, x1, y1, imgs[img_idx].shape[1], imgs[img_idx].shape[0]
                )

                if valid[aid, index[0]] or valid[aid, index[1]]:
                    umat_img = cv2.UMat(imgs[img_idx])

                    cv2.line(
                        umat_img,
                        (x0, y0),
                        (x1, y1),
                        # color=color_map[int(gt_labels[aid].item())],
                        color=(255, 0, 0),
                        thickness=scale_factor,
                    )
                    imgs[img_idx] = umat_img.get()
    return imgs


def normalize_angle(angle):
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def get_gt_boxes_array(dict_list):
    # KITTI box format: [x, y, z, h, w, l, rotation]
    num_boxes = len(dict_list)
    gt_boxes = np.zeros((num_boxes, 7))

    for i, d in enumerate(dict_list):
        gt_boxes[i] = [
            d["x"],
            d["y"],
            d["z"],
            d["h"],
            d["w"],
            d["l"],
            normalize_angle(d["rotation"]),
        ]

    return gt_boxes


def get_gt_labels_array(dict_list):
    gt_labels = np.array([d["label_class"] for d in dict_list])

    return gt_labels


def transform_kitti_boxes(boxes, transformation_matrix):
    """
    Transforms a list of 3D bounding boxes in KITTI format to another frame of reference.

    :param boxes: A numpy array of shape (num_boxes, 7),
                  each box in the format [x, y, z, h, w, l, yaw].
    :param transformation_matrix: A 4x4 numpy array representing the transformation matrix.
    :return: Numpy array of transformed boxes in the new frame of reference.
    """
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


def filter_list_with_indices(original_array, valid_list):
    mask = np.isin(original_array, valid_list)
    filtered_array = original_array[mask]
    removed_indices = np.where(~mask)[0].tolist()
    return filtered_array, removed_indices


def remove_boxes_by_indices(gt_boxes, removed_indices):
    """
    Removes rows from gt_boxes corresponding to the removed indices.

    Parameters:
        gt_boxes (np.array): The original array of gt_boxes with shape (num_boxes, 7).
        removed_indices (list): Indices of the rows to be removed.

    Returns:
        np.array: The gt_boxes array with the specified rows removed.
    """
    all_indices = np.arange(gt_boxes.shape[0])

    keep_indices = np.setdiff1d(all_indices, removed_indices)

    filtered_gt_boxes = gt_boxes[keep_indices]

    return filtered_gt_boxes


def visualize_tensor(tensor):
    H, W, D = tensor.shape
    voxel_size = 1
    separation = 100
    mesh = o3d.geometry.TriangleMesh()

    for h in range(H):
        for w in range(W):
            for d in range(D):
                value = tensor[h, w, d]
                color = np.array([value, 0, 1 - value])
                # Adjust the center position for depth dimension with spacing
                center = np.array([w, h, d * (voxel_size + separation)])
                cube = o3d.geometry.TriangleMesh.create_box(
                    width=voxel_size, height=voxel_size, depth=voxel_size
                )
                cube.translate(center - np.array([0.5, 0.5, 0.5]) * voxel_size)
                cube.paint_uniform_color(color)
                mesh += cube

    o3d.visualization.draw_geometries([mesh])


def visualize_bounding_boxes_3d(boxes, transform):
    box_geometries = []
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
    for box in boxes:
        center = np.array(box[:3])
        extents = np.array(box[3:6])
        yaw = box[6]
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, yaw])

        bounding_box = o3d.geometry.OrientedBoundingBox(
            center,
            rotation,
            extents,
        )
        bounding_box.color = np.array([0, 0, 1])
        box_geometries.append(bounding_box)
        transformed_box = o3d.geometry.OrientedBoundingBox(
            bounding_box.center + transform[:3, 3],
            bounding_box.R,
            bounding_box.extent,
        )
        transformed_box.rotate(transform[:3, :3])
        transformed_box.color = np.array([1, 0, 0])
        box_geometries.append(transformed_box)
    box_geometries.append(axis)

    o3d.visualization.draw_geometries(box_geometries)


def combined_visualizer(point_clouds, colors, curr_boxes,  prev_boxes, transform):
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

    vis = o3d.visualization.Visualizer()
    vis.create_window()

    for points, point_colors in zip(point_clouds, colors):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3].astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(point_colors)  # Set individual colors
        vis.add_geometry(pcd)

    for box in prev_boxes:
        center = np.array(box[:3])
        extents = np.array(box[3:6])
        yaw = box[6]
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, yaw])

        bounding_box = o3d.geometry.OrientedBoundingBox(
            center,
            rotation,
            extents,
        )
        bounding_box.color = np.array([0, 0, 1])


        transformed_box = o3d.geometry.OrientedBoundingBox(
            bounding_box.center + transform[:3, 3],
            bounding_box.R,
            bounding_box.extent,
        )
        transformed_box.rotate(transform[:3, :3])
        transformed_box.color = np.array([1, 0, 0]) 
        vis.add_geometry(transformed_box)
    for box in curr_boxes:
        center = np.array(box[:3])
        extents = np.array(box[3:6])
        yaw = box[6]
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, yaw])

        bounding_box = o3d.geometry.OrientedBoundingBox(
            center,
            rotation,
            extents,
        )
        bounding_box.color = np.array([0, 1, 0]) 
        vis.add_geometry(bounding_box)

    vis.add_geometry(axis)
    vis.run()
    vis.destroy_window()


def combined_visualize(point_clouds, colors, curr_boxes, prev_boxes, transform):
    if len(point_clouds) != len(colors):
        raise ValueError("The number of point clouds and colors must be the same")

    vis_thread = threading.Thread(
        target=combined_visualizer,
        args=(point_clouds, colors, curr_boxes, prev_boxes, transform),
    )
    vis_thread.start()

    input("Press Enter to continue...")

    vis_thread.join()


def color_points_from_cameras(point_cloud, camera_images, info):
    all_colors = np.zeros((point_cloud.shape[0], 3), dtype=np.float32)
    color_counts = np.zeros(point_cloud.shape[0], dtype=np.int)

    for camera_image, camera_info in zip(camera_images, info["cams"]):
        points_img, valid = ego2img_from_info(point_cloud, info, camera_info)

        colors = retrieve_colors_from_image(camera_image, points_img, valid)

        for i in range(len(valid)):
            if valid[i]:
                all_colors[i] += colors[i]
                color_counts[i] += 1

    valid_points = color_counts > 0
    all_colors[valid_points] /= color_counts[valid_points][:, np.newaxis]

    return all_colors.astype(np.float32) / 255.0


def retrieve_colors_from_image(image, points_img, valid):
    colors = np.zeros((points_img.shape[0], 3), dtype=np.uint8)
    height, width, _ = image.shape

    for i, (u, v) in enumerate(points_img):
        if valid[i] and 0 <= u < width and 0 <= v < height:
            colors[i] = image[int(v), int(u)]

    return colors
