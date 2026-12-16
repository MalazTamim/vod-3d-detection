# LXL (4D radar, 5 accumulated scans + front camera) on VoD, official recipe (user 2026-12-14).
# Inherits the released config unchanged: batch 6, AdamW lr 1e-3 (wd 0.01), 80 epochs, step decay at epochs 35/45,
# YOLOX-s image backbone + neck from COCO, frozen. Paper (Table II, VoD val): 56.31 entire / 72.93 RoI mAP.
# Changes here: data paths, YOLOX checkpoint path, logging, eval + checkpoint every epoch.
_base_ = ['../../plugin/lxl/configs/LXL/LXL_vod.py']

data_root = 'data/view_of_delft_PUBLIC/'   # VoD_infos_*.pkl from tools/create_data_vod.py
model = dict(
    pretrained_img='ckpts/yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth',
    # fp32 view transform (user 2026-12-14): the released fp16 path runs under autocast with no loss scaling; the
    # first run (job 2083599) went NaN in epoch 4, and at its epoch-3 checkpoint conv0 already reached 50,464 of
    # fp16's 65,504 (repro/README.md change 14).
    view_cfg=dict(fp16_enabled=False))
data = dict(
    workers_per_gpu=4,
    train=dict(data_root=data_root, ann_file=data_root + 'VoD_infos_train.pkl'),
    val=dict(data_root=data_root, ann_file=data_root + 'VoD_infos_val.pkl'),
    test=dict(data_root=data_root, ann_file=data_root + 'VoD_infos_val.pkl'))

# LXL's config expects mmdet3d's default_runtime (train-only workflow); in this repo that path resolves to
# configs/_base_/default_runtime.py, which adds a val-loss pass and another wandb project. Restore train-only.
workflow = [('train', 1)]
checkpoint_config = dict(interval=1)     # keep every epoch: final and best epoch are both reported
evaluation = dict(interval=1, save_best='pts_bbox/entire_area/mAP_3d_all')
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='WandbLoggerHook',
             init_kwargs=dict(project='BEVDetViewofDelft-repro', name='lxl_vod'),
             log_artifact=False),
    ])
