# model settings
# Voxel size for voxel encoder
# Usually voxel size is changed consistently with the point cloud range
# If point cloud range is modified, do remember to change all related
# keys in the config.
# voxel_size = [0.16, 0.16, 5]

# model = dict(
#     type='MVXFasterRCNN',
#     pts_voxel_layer=dict(
#         max_num_points=20,
#         point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
#         voxel_size=voxel_size,
#         max_voxels=(16000, 40000)),

#     pts_voxel_encoder=dict(
#         type='HardVFE',
#         in_channels=4,
#         feat_channels=[64],
#         with_distance=False,
#         voxel_size=voxel_size,
#         with_cluster_center=True,
#         with_voxel_center=True,
#         point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
#         norm_cfg=dict(type='naiveSyncBN1d', eps=1e-3, momentum=0.01)),
#     pts_middle_encoder=dict(
#         type='PointPillarsScatter', in_channels=64, output_shape=[468, 468]),
#     pts_backbone=dict(
#         type='SECOND',
#         in_channels=64,
#         norm_cfg=dict(type='naiveSyncBN2d', eps=1e-3, momentum=0.01),
#         layer_nums=[3, 5, 5],
#         layer_strides=[1, 2, 2],
#         out_channels=[64, 128, 256]),
#     pts_neck=dict(
#         type='SECONDFPN',
#         norm_cfg=dict(type='naiveSyncBN2d', eps=1e-3, momentum=0.01),
#         in_channels=[64, 128, 256],
#         upsample_strides=[1, 2, 4],
#         out_channels=[128, 128, 128]),
#     pts_bbox_head=dict(
#         type='Anchor3DHead',
#         num_classes=3,
#         in_channels=384,
#         feat_channels=384,
#         use_direction_classifier=True,
#         anchor_generator=dict(
#             type='AlignedAnchor3DRangeGenerator',
#                  ranges=[
#                 [0, -39.68, -0.6, 69.12, 39.68, -0.6],#Pedestrian
#                 [0, -39.68, -0.6, 69.12, 39.68, -0.6],#Cyclist
#                 [0, -39.68, -1.78, 69.12, 39.68, -1.78],#Car

#             ],
#             sizes=[
#                     [0.8, 0.6, 1.73], #Pedestrian
#                     [1.76, 0.6, 1.73],#Cyclist
#                     [3.9, 1.6, 1.56],  #Car                    

#                    ],
#             rotations=[0, 1.57],
#             reshape_out=False),
#         diff_rad_by_sin=True,
#         dir_offset=-0.7854,  # -pi / 4
#         bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder', code_size=7),
#         loss_cls=dict(
#             type='FocalLoss',
#             use_sigmoid=True,
#             gamma=2.0,
#             alpha=0.25,
#             loss_weight=1.0),
#         loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=1.0),
#         loss_dir=dict(
#             type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2)),
#     # model training and testing settings
#     train_cfg=dict(
#         pts=dict(
#             assigner=[

#                 dict(  # pedestrian
#                     type='MaxIoUAssigner',
#                     iou_calculator=dict(type='BboxOverlapsNearest3D'),
#                     pos_iou_thr=0.5,
#                     neg_iou_thr=0.3,
#                     min_pos_iou=0.3,
#                     ignore_iof_thr=-1),
                
#                 dict(  # cyclist
#                     type='MaxIoUAssigner',
#                     iou_calculator=dict(type='BboxOverlapsNearest3D'),
#                     pos_iou_thr=0.5,
#                     neg_iou_thr=0.3,
#                     min_pos_iou=0.3,
#                     ignore_iof_thr=-1),
                
#                 dict(  # car
#                     type='MaxIoUAssigner',
#                     iou_calculator=dict(type='BboxOverlapsNearest3D'),
#                     pos_iou_thr=0.55,
#                     neg_iou_thr=0.4,
#                     min_pos_iou=0.4,
#                     ignore_iof_thr=-1),
#             ],
#             allowed_border=0,
#             code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
#             pos_weight=-1,
#             debug=False)),
#     test_cfg=dict(
#         pts=dict(
#             use_rotate_nms=True,
#             nms_across_levels=False,
#             nms_pre=4096,
#             nms_thr=0.2,
#             score_thr=0.1,
#             min_bbox_size=0,
#             max_num=500)))


voxel_size = [0.16, 0.16, 5]

model = dict(
    type='VoxelNet',
    voxel_layer=dict(
        max_num_points=32,
        point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
        voxel_size=voxel_size,
        max_voxels=(16000, 40000)),
      voxel_encoder=dict(
        feat_channels=[64],
        in_channels=4,
        point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
        type='PillarFeatureNet',
        voxel_size=voxel_size,
        with_distance=False),
    # middle_encoder=dict(
    #     type='SparseEncoder',
    #     in_channels=4,
    #     sparse_shape=[41, 1600, 1408],
    #     order=('conv', 'norm', 'act')),
     middle_encoder=dict(
        in_channels=64, output_shape=[320,320], type='PointPillarsScatter'), # original 496,432, pcd range / voxel size
    
    # backbone=dict(
    #     type='SECOND',
    #     in_channels=256,
    #     layer_nums=[5, 5],
    #     layer_strides=[1, 2],
    #     out_channels=[128, 256]),
    backbone=dict(
        in_channels=64,
        layer_nums=[3,5,5],
        layer_strides=[2,2,2],
        out_channels=[64,128,256],
        type='SECOND'),
    # neck=dict(
    #     type='SECONDFPN',
    #     in_channels=[128, 256],
    #     upsample_strides=[1, 2],
    #     out_channels=[256, 256]),
    neck=dict(
        in_channels=[64, 128, 256],
        out_channels=[128, 128, 128],
        type='SECONDFPN',
        upsample_strides=[1, 2, 4]),
    bbox_head=dict(
        type='Anchor3DHead',
        num_classes=3,
        in_channels=384,
        feat_channels=384,
        use_direction_classifier=True,
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',#Aligned
             ranges=[       
                    [0, -25.6, -1.78, 51.2, 25.6, -1.78 ],#-1.78
                    [0, -25.6, -0.6, 51.2, 25.6, -0.6],
                    [0, -25.6, -0.6, 51.2, 25.6, -0.6],
            ],
            sizes=[ [3.9, 1.6, 1.56], [0.8, 0.6, 1.73], [1.76, 0.6, 1.73],],
            rotations=[0, 1.57],
            reshape_out=False),
        diff_rad_by_sin=True,
        assign_per_class=True,#Added

        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=2.0),
        loss_dir=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2)),
    # model training and testing settings
    train_cfg=dict(
        assigner=[
              dict(  # for Car
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.6,
                neg_iou_thr=0.45,
                min_pos_iou=0.45,
                ignore_iof_thr=-1),
            dict(  # for Pedestrian
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,
                neg_iou_thr=0.35,
                min_pos_iou=0.35,
                ignore_iof_thr=-1),
            dict(  # for Cyclist
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,
                neg_iou_thr=0.35,
                min_pos_iou=0.35,
                ignore_iof_thr=-1),          
        ],
        allowed_border=0,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        use_rotate_nms=True,
        nms_across_levels=False,
        nms_thr=0.01,
        score_thr=0.1,#0.333333333333333333333
        min_bbox_size=0,
        nms_pre=100,
        max_num=50))
