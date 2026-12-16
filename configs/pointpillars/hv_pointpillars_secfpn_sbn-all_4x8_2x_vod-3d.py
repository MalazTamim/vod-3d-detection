_base_ = [
    '../_base_/models/hv_pointpillars_secfpn_vod.py',
    '../_base_/datasets/vod-3d.py', 
    '../_base_/schedules/cyclic_40e_lidar.py',
    '../_base_/default_runtime.py'
]

# point_cloud_range = [0, -25.6, -3.0, 51.2, 25.6, 2.0]

# # dataset settings
# class_names = [
#         "Car",

#         "Pedestrian",
#         "Cyclist",


# ]
# data_root = "/home/ge87din/bevradar2.1/data/view_of_delft_PUBLIC/"
# # PointPillars adopted a different sampling strategies among classes

# file_client_args = dict(backend='disk')
# # Uncomment the following if use ceph or other file clients.
# # See https://mmcv.readthedocs.io/en/latest/api.html#mmcv.fileio.FileClient
# # for more details.
# # file_client_args = dict(
# #     backend='petrel',
# #     path_mapping=dict({
# #         './data/kitti/':
# #         's3://openmmlab/datasets/detection3d/kitti/',
# #         'data/kitti/':
# #         's3://openmmlab/datasets/detection3d/kitti/'
# #     }))

 

# # PointPillars uses different augmentation hyper parameters
# train_pipeline = [
#     dict(
#         type='LoadPointsFromFile',
#         coord_type='LIDAR',
#         load_dim=4,
#         use_dim=4,
#         file_client_args=file_client_args),
#     dict(
#         type='LoadAnnotations3D',
#         with_bbox_3d=True,
#         with_label_3d=True,
#         file_client_args=file_client_args),
#     # dict(type='ObjectSample', db_sampler=db_sampler, use_ground_plane=True),
#     # dict(type='RandomFlip3D', flip_ratio_bev_horizontal=0.5),
#     dict(
#         type='GlobalRotScaleTrans',
#         rot_range=[-0.78539816, 0.78539816],
#         scale_ratio_range=[0.95, 1.05]),
#     dict(type='PointsRangeFilter', point_cloud_range=point_cloud_range),
#     dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
#     dict(type='PointShuffle'),
#     dict(type='DefaultFormatBundle3D', class_names=class_names),
#     dict(type='Collect3D', keys=['points', 'gt_bboxes_3d', 'gt_labels_3d'])
# ]
# test_pipeline = [
#     dict(
#         type='LoadPointsFromFile',
#         coord_type='LIDAR',
#         load_dim=4,
#         use_dim=4,
#         file_client_args=file_client_args),
#     dict(
#         type='MultiScaleFlipAug3D',
#         img_scale=(1333, 800),
#         pts_scale_ratio=1,
#         flip=False,
#         transforms=[
#             dict(
#                 type='GlobalRotScaleTrans',
#                 rot_range=[0, 0],
#                 scale_ratio_range=[1., 1.],
#                 translation_std=[0, 0, 0]),
#             dict(type='RandomFlip3D'),
#             dict(
#                 type='PointsRangeFilter', point_cloud_range=point_cloud_range),
#             dict(
#                 type='DefaultFormatBundle3D',
#                 class_names=class_names,
#                 with_label=False),
#             dict(type='Collect3D', keys=['points'])
#         ])
# ]

# data = dict(
#     train=dict(pipeline=train_pipeline, classes=class_names),
#     val=dict(pipeline=test_pipeline, classes=class_names),
#     test=dict(pipeline=test_pipeline, classes=class_names))

# # In practice PointPillars also uses a different schedule
# # optimizer
# lr = 0.003/2
# optimizer = dict(lr=lr)
# # max_norm=35 is slightly better than 10 for PointPillars in the earlier
# # development of the codebase thus we keep the setting. But we does not
# # specifically tune this parameter.
# optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
# # PointPillars usually need longer schedule than second, we simply double
# # the training schedule. Do remind that since we use RepeatDataset and
# # repeat factor is 2, so we actually train 160 epochs.
# runner = dict(max_epochs=80)

# # Use evaluation interval=2 reduce the number of evaluation timese
# evaluation = dict(interval=2)