voxel_size = [0.16, 0.16, 5]
model = dict(
    type='MVXFasterRCNN',
    pts_voxel_layer=dict(
        max_num_points=64,
        point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
        voxel_size=[0.16, 0.16, 5],
        max_voxels=(16000, 40000)),
    pts_voxel_encoder=dict(
        type='HardVFE',
        in_channels=4,
        feat_channels=[64, 64],
        with_distance=False,
        voxel_size=[0.16, 0.16, 5],
        with_cluster_center=True,
        with_voxel_center=True,
        point_cloud_range=[0, -25.6, -3, 51.2, 25.6, 2],
        norm_cfg=dict(type='naiveSyncBN1d', eps=0.001, momentum=0.01)),
    pts_middle_encoder=dict(
        type='PointPillarsScatter', in_channels=64, output_shape=[400, 400]),
    pts_backbone=dict(
        type='SECOND',
        in_channels=64,
        norm_cfg=dict(type='naiveSyncBN2d', eps=0.001, momentum=0.01),#eps=1e-3,
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        out_channels=[64, 128, 256]),
    pts_neck=dict(
        type='FPN',
        norm_cfg=dict(type='naiveSyncBN2d', eps=0.001, momentum=0.01),
        act_cfg=dict(type='ReLU'),
        in_channels=[64, 128, 256],
        out_channels=256,
        start_level=0,
        num_outs=3),
    pts_bbox_head=dict(
        type='Anchor3DHead',
        num_classes=3,
        in_channels=256,
        feat_channels=256,
        use_direction_classifier=True,
        anchor_generator=dict(
            type='AlignedAnchor3DRangeGenerator',
            # 45 mAP for Pedestrian and  0 for the rest
            # ranges=[
            #     [0, -25.6, -1.78, 51.2, 25.6, -1.78],#car

            #         [0, -25.6, -0.6, 51.2, 25.6, -0.6],
            #         [0, -25.6, -0.6, 51.2, 25.6, -0.6],
            #         ]
            #         ,
            # scales=[1, 2, 4],
            # sizes=[ [3.9, 1.6, 1.56], [0.8, 0.6, 1.73], [1.76, 0.6, 1.73]],



#             Driving corridor area:
# Car: 31.00802605745145
# Pedestrian: 45.16464116223054
# Cyclist: 47.58192015668591
# mAP: 41.25152912545597
            #  ranges=[[0, -25.6, -0.6, 51.2, 25.6, -0.6],
            #         [0, -25.6, -1.78, 51.2, 25.6, -1.78],
            #         [0, -25.6, -0.6, 51.2, 25.6, -0.6]],
            # scales=[1, 2, 4],
            # sizes=[[1.76, 0.6, 1.73], [3.9, 1.6, 1.56], [0.8, 0.6, 1.73]],

            #30 cyclist and rest 0
            #  ranges=[[0, -25.6, -0.6, 51.2, 25.6, -0.6],
            #         [0, -25.6, -0.6, 51.2, 25.6, -0.6],
            #         [0, -25.6, -1.78, 51.2, 25.6, -1.78],
            #         ],
            # scales=[1, 2, 4],
            # sizes=[ [0.8, 0.6, 1.73], [1.76, 0.6, 1.73], [3.9, 1.6, 1.56],],




#Cyclist Car Pedestrian?



# Best RESULTS
# mAP 3D BBox finished
# Evaluating kitti by ROI
# mAP Image BBox finished
# mAP bev BBox finished
# mAP 3D BBox finished
# Results:
# Entire annotated area:
# Car: 20.996060538431653
# Pedestrian: 27.15928480276836
# Cyclist: 38.455231182916044
# mAP: 28.870192174705352
# Driving corridor area:
# Car: 28.746167294030826
# Pedestrian: 61.3749256300288
# Cyclist: 43.62818577172684
# mAP: 44.58309289859549
ranges=[
                    [0, -25.6, -0.6, 51.2, 25.6, -0.6],
                    [0, -25.6, -1.78, 51.2, 25.6, -1.78 ],#-1.78
                    [0, -25.6, -0.6, 51.2, 25.6, -0.6]],
            scales=[1,2,4],
            sizes=[[1.76, 0.6, 1.73], [3.9, 1.6, 1.56], [0.8, 0.6, 1.73]],#
            rotations=[0, 1.57],




# Driving corridor area: 
# Car: 20.939889571219865 
# Pedestrian: 52.301107764705314 
# Cyclist: 43.62818577172684 
# mAP: 38.95639436921734 
# ranges=[
#                     [0, -25.6, -0.6, 51.2, 25.6, -0.6],
#                     [0, -25.6, -1.78, 51.2, 25.6, -1.78 ],#-1.78
#                     [0, -25.6, -0.6, 51.2, 25.6, -0.6]],
#             scales=[1,1,4],
#             sizes=[[1.76, 0.6, 1.73], [3.9, 1.6, 1.56], [0.8, 0.6, 1.73]],#
#             rotations=[0, 1.57],
            reshape_out=True),
        assigner_per_size=False,
        diff_rad_by_sin=True,
        dir_offset=-0.7854,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder', code_size=7),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(
            type='SmoothL1Loss', beta=0.1111111111111111, loss_weight=1.0),
        loss_dir=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.2)),
    train_cfg=dict(
        pts=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                iou_calculator=dict(type='BboxOverlapsNearest3D'),
                pos_iou_thr=0.6,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                ignore_iof_thr=-1),
            allowed_border=0,
            code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            pos_weight=-1,
            debug=False)),
    test_cfg=dict(
        pts=dict(
            use_rotate_nms=True,
            nms_across_levels=False,
            nms_pre=1000,
            nms_thr=0.01,
            score_thr=0.1,
            # nms_thr=0.2,
            # score_thr=0.05,
            min_bbox_size=0,
            max_num=500)))