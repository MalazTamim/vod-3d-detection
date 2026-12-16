"""Qualitative VoD results: ground-truth vs predicted 3D boxes of several models on one frame (README figure).

Predictions are the KITTI-format txt files that the VoD evaluation reads (camera frame, one file per frame), e.g.
  tools/test.py <cfg> <ckpt> --eval mAP --eval-options submission_prefix=<dir>/      -> <dir>/<frame>.txt
(models whose outputs are nested under 'pts_bbox', BEVDet and LXL via tools/test_v2.py, write to <dir>/pts_bbox/).
For each model the figure shows the image with the projected boxes and a bird's-eye view (LiDAR points in grey for
context, the 5-scan radar points in black for models that use radar).

Usage:
  python tools/analysis_tools/vis_vod.py --frame 00315 --out resources/vod/qualitative_00315.png \
      --model "BEVDet-R50" camera <dir>/pts_bbox --model "PointPillars" radar5 <dir>/pts_bbox ...
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from mmdet3d.datasets.vod.configuration import KittiLocations
from mmdet3d.datasets.vod.frame import FrameDataLoader, FrameTransformMatrix, homogeneous_transformation

CLASSES = ('Car', 'Pedestrian', 'Cyclist')
GT_COLOR, PRED_COLOR = '#257de0', '#f47230'  # validated categorical slots 1 and 2 (blue / orange)
INPUT_NAMES = {'camera': 'Camera', 'radar1': 'Radar, 1 scan', 'radar5': 'Radar, 5 scans', 'lidar': 'LiDAR',
               'camera+radar5': 'Camera + radar, 5 scans'}
BEV_X, BEV_Z = (-25.6, 25.6), (0, 51.2)  # camera frame: x right, z forward (the models' point-cloud range)


def read_boxes(path, score_thr=None):
    """KITTI label/prediction file -> list of (name, h, w, l, x, y, z, ry, score); only Car / Pedestrian / Cyclist."""
    boxes = []
    if not os.path.exists(path):
        return boxes
    for line in open(path):
        v = line.split()
        if len(v) < 15 or v[0] not in CLASSES:
            continue
        score = float(v[15]) if len(v) > 15 else 1.0
        if score_thr is not None and score < score_thr:
            continue
        boxes.append((v[0], *map(float, v[8:15]), score))
    return boxes


def corners(box):
    """8 corners (3x8) in the camera frame; KITTI convention: location = bottom centre, ry about the camera y axis."""
    _, h, w, l, x, y, z, ry, _ = box
    xc = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    yc = np.array([0, 0, 0, 0, -h, -h, -h, -h])
    zc = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    rot = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    return rot @ np.vstack([xc, yc, zc]) + np.array([[x], [y], [z]])


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_image_boxes(ax, boxes, proj, color, lw, shape):
    for b in boxes:
        c = corners(b)
        if c[2].min() < 0.5:  # (partly) behind the camera
            continue
        uvw = proj @ np.vstack([c, np.ones(8)])
        uv = uvw[:2] / uvw[2]
        if uv[0].max() < 0 or uv[0].min() > shape[1] or uv[1].max() < 0 or uv[1].min() > shape[0]:
            continue
        for i, j in EDGES:
            ax.plot(uv[0, [i, j]], uv[1, [i, j]], color=color, lw=lw, solid_capstyle='round')


def draw_bev_boxes(ax, boxes, color, lw):
    for b in boxes:
        c = corners(b)[:, [0, 1, 2, 3, 0]]  # bottom face, closed
        ax.plot(c[0], c[2], color=color, lw=lw)
        front = corners(b)[:, [0, 1]].mean(axis=1)  # heading: centre of the +x (front) face
        ax.plot([b[4], front[0]], [b[6], front[2]], color=color, lw=lw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/view_of_delft_PUBLIC')
    p.add_argument('--frame', required=True, help='frame id, e.g. 00315')
    p.add_argument('--model', nargs=3, action='append', required=True, metavar=('NAME', 'INPUT', 'PRED_DIR'),
                   help=f'INPUT is one of {list(INPUT_NAMES)}')
    p.add_argument('--score-thr', type=float, default=0.3)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    loc = KittiLocations(root_dir=args.data_root)
    frame = FrameDataLoader(loc, args.frame)
    tf = FrameTransformMatrix(frame)
    image = frame.image
    lidar = homogeneous_transformation(np.c_[frame.lidar_data[:, :3], np.ones(len(frame.lidar_data))],
                                       tf.t_camera_lidar)
    radar5 = np.fromfile(os.path.join(args.data_root, 'radar_5frames/training/velodyne', f'{args.frame}.bin'),
                         dtype=np.float32).reshape(-1, 7)
    radar5 = homogeneous_transformation(np.c_[radar5[:, :3], np.ones(len(radar5))], tf.t_camera_radar)
    radar1 = homogeneous_transformation(np.c_[frame.radar_data[:, :3], np.ones(len(frame.radar_data))],
                                        tf.t_camera_radar)
    gt = read_boxes(os.path.join(loc.label_dir, f'{args.frame}.txt'))

    n = len(args.model)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7.3), gridspec_kw=dict(height_ratios=[0.63, 1]))
    axes = np.asarray(axes).reshape(2, n)
    for k, (name, inp, pred_dir) in enumerate(args.model):
        pred = read_boxes(os.path.join(pred_dir, f'{args.frame}.txt'), args.score_thr)
        ax = axes[0, k]
        ax.imshow(image)
        draw_image_boxes(ax, gt, tf.camera_projection_matrix, GT_COLOR, 1.4, image.shape)
        draw_image_boxes(ax, pred, tf.camera_projection_matrix, PRED_COLOR, 1.4, image.shape)
        ax.set_xlim(0, image.shape[1])
        ax.set_ylim(image.shape[0], 0)
        ax.set_title(f'{name}\n{INPUT_NAMES[inp]}', fontsize=11, color='#1f1f1f')
        ax.axis('off')

        ax = axes[1, k]
        keep = (lidar[:, 0] > BEV_X[0]) & (lidar[:, 0] < BEV_X[1]) & (lidar[:, 2] > BEV_Z[0]) & (lidar[:, 2] < BEV_Z[1])
        ax.scatter(lidar[keep, 0], lidar[keep, 2], s=0.3, color='#bdbdbd', linewidths=0, rasterized=True)
        radar = {'radar1': radar1, 'radar5': radar5, 'camera+radar5': radar5}.get(inp)
        if radar is not None:
            ax.scatter(radar[:, 0], radar[:, 2], s=4, color='#1f1f1f', linewidths=0, zorder=2)
        draw_bev_boxes(ax, gt, GT_COLOR, 1.3)
        draw_bev_boxes(ax, pred, PRED_COLOR, 1.3)
        ax.set_xlim(*BEV_X)
        ax.set_ylim(*BEV_Z)
        ax.set_aspect('equal')
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.tick_params(labelsize=7.5, colors='#555555')
        for s in ax.spines.values():
            s.set_color('#b0b0b0')
        if k == 0:
            ax.set_ylabel('forward (m)', fontsize=8.5, color='#555555')
        ax.set_xlabel('right (m)', fontsize=8.5, color='#555555')

    handles = [plt.Line2D([], [], color=GT_COLOR, lw=2, label='Ground truth'),
               plt.Line2D([], [], color=PRED_COLOR, lw=2, label=f'Prediction (score ≥ {args.score_thr})'),
               plt.Line2D([], [], marker='o', ls='', color='#1f1f1f', ms=4, label='Radar points (model input)'),
               plt.Line2D([], [], marker='o', ls='', color='#bdbdbd', ms=4, label='LiDAR points')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f'VoD validation frame {args.frame}', fontsize=12, color='#1f1f1f', x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=110, facecolor='white')
    print('saved', args.out)


if __name__ == '__main__':
    main()
