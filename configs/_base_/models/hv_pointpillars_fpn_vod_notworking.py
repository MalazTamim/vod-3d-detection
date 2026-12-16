# model settings
# Voxel size for voxel encoder
# Usually voxel size is changed consistently with the point cloud range
# If point cloud range is modified, do remember to change all related
# keys in the config.

voxel_size = [0.16, 0.16, 5]# [0.25,0.25, 8]#0.25,0.25  -> Double voxel size -> Reduce BEV Size by half
model = dict(
    type='MVXFasterRCNN',
    pts_voxel_layer=dict(
        max_num_points=64,
        point_cloud_range= [0, -25.6, -3, 51.2, 25.6, 2],#[0, -25, -3.0, 50, 25, 2.0],#point_cloud_range
        voxel_size=voxel_size,
        # max_voxels=(30000, 40000)),
        max_voxels=(16000, 40000)),
    pts_voxel_encoder=dict(
        type='HardVFE',
        in_channels=4,
        feat_channels=[64, 64],#[64, 64],
        with_distance=False,
        voxel_size=voxel_size,
        with_cluster_center=True,
        with_voxel_center=True,
        point_cloud_range= [0, -25.6, -3, 51.2, 25.6, 2],#[0, -25, -3.0, 50, 25, 2.0],
        norm_cfg=dict(type='naiveSyncBN1d', eps=1e-3, momentum=0.01)),#requires_grad=False,
    pts_middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=[400, 400]),#64          400
    pts_backbone=dict(
        type='SECOND',
        in_channels=64,
        norm_cfg=dict(type='naiveSyncBN2d', eps=1e-3, momentum=0.01),#requires_grad=False,
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256]),
    pts_neck=dict(
        type='FPN',
        norm_cfg=dict(type='naiveSyncBN2d', eps=1e-3, momentum=0.01),#requires_grad=False,
        act_cfg=dict(type='ReLU'),
        in_channels=[64, 128, 256],
        out_channels=256,
        start_level=0,
        num_outs=3),
    pts_bbox_head=dict(
        type='Anchor3DHead',
        num_classes=3,#10
        in_channels=256,
        feat_channels=256,
        use_direction_classifier=True,
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            # ranges=[[-50, -50, -1.8, 50, 50, -1.8]],
            ranges=[
        #         "Car",
        # "Pedestrian",
        # "Cyclist",
                    [0, -25.6, -0.6, 51.2, 25.6, -0.6],
                    [0, -25.6, -0.6, 51.2, 25.6, -0.6],
                     [0, -25.6, -1.78, 51.2, 25.6, -1.78],#Car

                    ],
            scales=[1, 2, 4],
            sizes=[ 
                    [0.8, 0.6, 1.73],
                    [1.76, 0.6, 1.73],
                    [3.9, 1.6, 1.56], #Car
                    
                    ],
            # sizes=[
            #     [2.5981, 0.8660, 1.],  # 1.5 / sqrt(3)
            #     [1.7321, 0.5774, 1.],  # 1 / sqrt(3)
            #     [1., 1., 1.],
            #     [0.4, 0.4, 1],
            # ],
            # custom_values=[0, 0],
            rotations=[0, 1.57],
            reshape_out=True),
        assigner_per_size=False,
        diff_rad_by_sin=True,
        dir_offset=-0.7854,  # -pi / 4
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder', code_size=7),#Chnage code size from 9 to 7 (Nuscens to kitti)
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=1.0),
        loss_dir=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2)),
    # model training and testing settings
    train_cfg=dict(
        pts=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.6,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                ignore_iof_thr=-1),
        #     assigner=[
        #     dict(  # for Car
        #         type='MaxIoUAssigner',
        #         iou_calculator=dict(type='BboxOverlapsNearest3D'),
        #         pos_iou_thr=0.6,
        #         neg_iou_thr=0.45,
        #         min_pos_iou=0.45,
        #         ignore_iof_thr=-1),
        #     dict(  # for Pedestrian
        #         type='MaxIoUAssigner',
        #         iou_calculator=dict(type='BboxOverlapsNearest3D'),
        #         pos_iou_thr=0.5,
        #         neg_iou_thr=0.35,
        #         min_pos_iou=0.35,
        #         ignore_iof_thr=-1),
        #     dict(  # for Cyclist
        #         type='MaxIoUAssigner',
        #         iou_calculator=dict(type='BboxOverlapsNearest3D'),
        #         pos_iou_thr=0.5,
        #         neg_iou_thr=0.35,
        #         min_pos_iou=0.35,
        #         ignore_iof_thr=-1),            
        # ],
            allowed_border=0,
            code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],#, 0.2, 0.2 removed last 2 beause nus to kitti
            pos_weight=-1,
            debug=False)),
    test_cfg=dict(
        pts=dict(
            use_rotate_nms=True,
            nms_across_levels=False,
            nms_pre=1000,
            nms_thr=0.2,#0.01
            score_thr=0.05,#0.05 originally - set it to 0.1 for better visualization
            min_bbox_size=0,
            max_num=500)))
