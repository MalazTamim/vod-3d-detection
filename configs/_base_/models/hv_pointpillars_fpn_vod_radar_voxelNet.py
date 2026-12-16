voxel_size = [0.16, 0.16, 5]
model = dict(
    type='VoxelNet',
    voxel_layer=dict(
        max_num_points=10,#64
        point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
        voxel_size=[0.16, 0.16, 5],
        max_voxels=(16000, 40000)),
    voxel_encoder=dict(
        type='Radar7PillarVFE',#HardVFE,
        in_channels=7,
        feat_channels=[64, 64],
        with_distance=False,
        voxel_size=[0.16, 0.16, 5],
        with_cluster_center=True,
        with_voxel_center=True,
        point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
        norm_cfg=dict(type='naiveSyncBN1d', eps=1e-3, momentum=0.01)),
    middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=[320, 320]),#output_shape=[400, 400]
    backbone=dict(
        type='SECOND',
        in_channels=64,
        norm_cfg=dict(type='naiveSyncBN2d', eps=1e-3, momentum=0.01),#eps=1e-3, Modified to 0.001
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256]),
    # neck=dict(
    #     type='FPN',
    #     norm_cfg=dict(type='naiveSyncBN2d', eps=1e-3, momentum=0.01),
    #     act_cfg=dict(type='ReLU'),
    #     in_channels=[64, 128, 256],
    #     out_channels=256,
    #     start_level=0,
    #     num_outs=3),
    neck=dict(
        in_channels=[64, 128, 256],
        out_channels=[128, 128, 128],
        type='SECONDFPN',
        upsample_strides=[1, 2, 4]),
#     bbox_head=dict(
#         type='Anchor3DHead',
#         num_classes=3,
#         in_channels=256,
#         feat_channels=256,
#         use_direction_classifier=True,
#         anchor_generator=dict(
#             type='AlignedAnchor3DRangeGenerator',
# ranges=[
#                     [0, -25.6, -1.78, 51.2, 25.6, -1.78 ],#-1.78

#                     [0, -25.6, -0.6, 51.2, 25.6, -0.6],
#                     [0, -25.6, -0.6, 51.2, 25.6, -0.6],
#                     ],
#             scales=[1,2,4],
#             sizes=[ 
#                 [3.9, 1.6, 1.56], 
#                 [0.8, 0.6, 1.73], 
#                 [1.76, 0.6, 1.73],
#                 ],#2nd one was [0.8, 0.6, 1.73],
#             rotations=[0, 1.57],


#             reshape_out=True),
#         assigner_per_size=False,
#         diff_rad_by_sin=True,
#         dir_offset=-0.7854,
#         bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder', code_size=7),
#         loss_cls=dict(
#             type='FocalLoss',
#             use_sigmoid=True,
#             gamma=2.0,
#             alpha=0.25,
#             loss_weight=1.0),
#         loss_bbox=dict(
#             type='SmoothL1Loss', beta=0.1111111111111111, loss_weight=1.0),
#         loss_dir=dict(
#             type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2)),

    bbox_head=dict(
        anchor_generator=dict(
            ranges=[
                [0, -25.6, -1.78, 51.2, 25.6, -1.78],

                [0, -25.6, -0.6, 51.2, 25.6, -0.6],
                [0, -25.6, -0.6, 51.2, 25.6, -0.6],
            ],
            reshape_out=False,
            rotations=[0,1.57],
            sizes=[
                [3.9, 1.6, 1.56],

                [0.8, 0.6, 1.73],
                [1.76, 0.6, 1.73],
            ],
            type='AlignedAnchor3DRangeGenerator'),
        # assign_per_class=True, uncommenting produces error 'ConfigDict' object has no attribute 'sampler'
        # assigner_per_size=False,
        assigner_per_size=True,

        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder',  code_size=7),
        diff_rad_by_sin=True,
        dir_offset=-0.7854,
        feat_channels=384,
        in_channels=384,
        loss_bbox=dict(
            beta=0.1111111111111111,
            loss_weight=2.0,
            type='SmoothL1Loss'),
        loss_cls=dict(
            alpha=0.25,
            gamma=2.0,
            loss_weight=1.0,
            type='FocalLoss',
            use_sigmoid=True),
        loss_dir=dict(
            loss_weight=0.2, type='CrossEntropyLoss', use_sigmoid=False),
        num_classes=3,
        type='Anchor3DHead',
        use_direction_classifier=True),


    train_cfg=dict(
        # pts=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.5,
                neg_iou_thr=0.35,
                min_pos_iou=0.35,
                ignore_iof_thr=-1
                ),
            allowed_border=0,
            code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            pos_weight=-1,
            debug=False),
    #  train_cfg=dict(
    #       pts=dict(
    #     assigner=[
    #         dict(  # for Car
    #             type='MaxIoUAssigner',
    #             iou_calculator=dict(type='BboxOverlapsNearest3D'),
    #             pos_iou_thr=0.6,
    #             neg_iou_thr=0.45,
    #             min_pos_iou=0.45,
    #             ignore_iof_thr=-1),
    #         dict(  # for Pedestrian
    #             type='MaxIoUAssigner',
    #             iou_calculator=dict(type='BboxOverlapsNearest3D'),
    #             pos_iou_thr=0.5,
    #             neg_iou_thr=0.35,
    #             min_pos_iou=0.35,
    #             ignore_iof_thr=-1),
    #         dict(  # for Cyclist
    #             type='MaxIoUAssigner',
    #             iou_calculator=dict(type='BboxOverlapsNearest3D'),
    #             pos_iou_thr=0.5,
    #             neg_iou_thr=0.35,
    #             min_pos_iou=0.35,
    #             ignore_iof_thr=-1),
            
    #     ],
    #     allowed_border=0,
    #     code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    #     pos_weight=-1,
    #     debug=False)),
    test_cfg=dict(
        # pts=dict(
            use_rotate_nms=True,
            nms_across_levels=False,
            nms_pre=1000,#100
            nms_thr=0.01,
            score_thr=0.1,#0.11111111111111111111111111111111111111111111111111111111111111111
            # nms_thr=0.2,
            # score_thr=0.05,
            min_bbox_size=0,
            max_num=500
    # )
            ))