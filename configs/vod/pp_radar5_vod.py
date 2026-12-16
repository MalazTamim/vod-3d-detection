# Reproduction: PointPillars, 4D radar, 5 scans, VoD (report Table 1, row "PointPillars R (5 Sweeps)").
# Identical to pp_radar1_vod.py except the loader reads the official accumulated scans (radar_5frames/).
# The pipelines are copied verbatim from configs/_base_/datasets/vod-3d-radar.py with sweeps_num=5
# (mmcv configs cannot edit an inherited list in place).
_base_ = ['./pp_radar1_vod.py']

point_cloud_range = [0, -25.6, -3.0, 51.2, 25.6, 2.0]
class_names = ['Car', 'Pedestrian', 'Cyclist']
file_client_args = dict(backend='disk')
radar_loader = dict(
    type='LoadRadarPointsMultiSweepsVoD',
    sweeps_num=5,
    load_dim=7,
    use_dim=[0, 1, 2, 3, 4, 5, 6],
    file_client_args=file_client_args)

train_pipeline = [
    radar_loader,
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='GlobalRotScaleTrans', rot_range=[0, 0], scale_ratio_range=[1, 1],
         translation_std=[0, 0, 0]),
    dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
    dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='PointShuffle'),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'])
]
test_pipeline = [
    radar_loader,
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
            dict(type='Collect3D', keys=['points'])
        ])
]
eval_pipeline = [
    radar_loader,
    dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
    dict(type='Collect3D', keys=['points'])
]

data = dict(
    train=dict(pipeline=train_pipeline),
    val=dict(pipeline=test_pipeline),
    test=dict(pipeline=test_pipeline))
evaluation = dict(pipeline=eval_pipeline)

log_config = dict(
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='WandbLoggerHook',
             init_kwargs=dict(project='BEVDetViewofDelft-repro', name='pp_radar5_vod'),
             log_artifact=False),
    ])
