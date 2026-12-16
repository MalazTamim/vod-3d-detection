# Reproduction: BEVDet-R50, front camera, VoD (report Table 1, row "BEVDet C"), initialised from nuScenes.
# Inherits the released config (configs/bevdet/bevdet-r50-vod.py); changes: data paths, nuScenes checkpoint,
# input size, batch / lr, eval + checkpoint every epoch, logging.
_base_ = ['../../configs/bevdet/bevdet-r50-vod.py']

# nuScenes-pretrained BEVDet-R50-CBGS (user 2026-12-09). Same architecture; only the head's task branches differ
# (10 nuScenes classes in 6 tasks -> 3 VoD classes in 1 task) and are skipped with a shape-mismatch warning.
load_from = 'ckpts/bevdet-r50-cbgs.pth'

# Report Sec. 4.3 / Tab. 2: with the nuScenes checkpoint the best setting is the downscaled image (352 x 864,
# same downsampling ratio as nuScenes 900x1600 -> 256x704), not the full 1216 x 1936 of the released config.
data_config = dict(
    cams=['Front_Cam'],
    Ncams=1,
    input_size=(352, 864),
    src_size=(1216, 1936),
    resize=(-0.06, 0.11),
    rot=(-5.4, 5.4),
    flip=True,
    crop_h=(0.0, 0.0),
    resize_test=0.00,
)
model = dict(img_view_transformer=dict(input_size=data_config['input_size']))

# 0.19 GiB/sample (+1.2 GiB) measured with repro/profile_memory.py (gradient checkpointing on) -> 64 needs ~13.5 GiB.
# 64 = BEVDet's own nuScenes batch (8 GPUs x 8) and the batch of the PointPillars runs.
batch_size = 64
# Released / report convention: BEVDet's nuScenes lr 2e-4 at batch 64, scaled linearly (bs 6 -> 0.09375*2e-4,
# bs 16 -> 0.25*2e-4 in the report) -> at 64 the original 2e-4.
lr = 2e-4 * batch_size / 64
max_epochs = 24      # released schedule (report Fig. 1: pretrained model peaks around epoch 10, then overfits)

class_names = ['Car', 'Pedestrian', 'Cyclist']
grid_config = {'x': [0, 51.2, 0.8], 'y': [-51.2 / 2, 51.2 / 2, 0.8], 'z': [-3, 2, 5], 'depth': [1.0, 60.0, 1.0]}
point_cloud_range = [0, -25.6, -3.0, 51.2, 25.6, 2.0]
file_client_args = dict(backend='disk')
bda_aug_conf = dict(rot_lim=(-22.5, 22.5), scale_lim=(0.95, 1.05), flip_dx_ratio=0.5, flip_dy_ratio=0.5)

# Released pipelines with the new data_config (lists are not merged by mmcv). Train: the LiDAR scan is no longer
# loaded. It only produced gt_depth, which BEVDet ignores (BEVDepth's depth loss uses it), and it was most of the
# loading time (3.6 MB/frame, ~120 ms cold vs ~45 ms for the image).
train_pipeline = [
    dict(type='PrepareImageInputs', is_train=True, data_config=data_config, virtualize_cams=False),
    dict(type='LoadAnnotationsBEVDepth', bda_aug_conf=bda_aug_conf, classes=class_names),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img_inputs', 'gt_bboxes_3d', 'gt_labels_3d']),
]
test_pipeline = [
    dict(type='PrepareImageInputs', data_config=data_config, virtualize_cams=False),
    dict(type='LoadAnnotationsBEVDepth', bda_aug_conf=bda_aug_conf, classes=class_names, is_train=False),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=4, use_dim=4, file_client_args=file_client_args),
    dict(type='PointToMultiViewDepth', downsample=1, grid_config=grid_config),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='MultiScaleFlipAug3D', img_scale=(1333, 800), pts_scale_ratio=1, flip=False,
         transforms=[
             dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
             dict(type='Collect3D', keys=['points', 'img_inputs', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_depth']),
         ]),
]

data_root = 'data/view_of_delft_PUBLIC/'
data = dict(
    samples_per_gpu=batch_size,
    train=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_train.pkl',
               pipeline=train_pipeline),
    val=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_val.pkl',
             pipeline=test_pipeline),
    test=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_val.pkl',
              pipeline=test_pipeline))

optimizer = dict(lr=lr)
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
evaluation = dict(interval=1)            # VoD devkit eval every epoch (needs train.py --validate)
checkpoint_config = dict(interval=1)     # keep every epoch: final and best epoch are both reported

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='WandbLoggerHook',
             init_kwargs=dict(project='BEVDetViewofDelft-repro', name='bevdet_r50_vod'),
             log_artifact=False),
    ])
