# Reproduction: PointPillars, LiDAR, VoD (report Table 1, row "PointPillars L").
# Inherits the released config unchanged; only data paths, batch size / lr, schedule length and logging differ.
_base_ = ['../../configs/pointpillars/hv_pointpillars_secfpn_sbn-all_4x8_2x_vod-3d.py']

batch_size = 64      # largest that fits one A40: 0.53 GiB/sample measured -> ~34 GiB (README)
# Released setting: lr 0.0015 at batch 8 (report Sec. 3.2). AdamW -> square-root scaling with the batch size;
# the cyclic policy peaks at 10x this value.
lr = 0.0015 * (batch_size / 8) ** 0.5
max_epochs = 40      # user decision 2026-12-08 (configs said 80, report said 20)

data_root = 'data/view_of_delft_PUBLIC/'
data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=12,
    train=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_train.pkl'),
    val=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_val.pkl'),
    test=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_val.pkl'))

optimizer = dict(lr=lr)
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
evaluation = dict(interval=1)            # VoD devkit eval every epoch (needs train.py --validate)
checkpoint_config = dict(interval=1)     # keep every epoch: final and best epoch are both reported

# wandb like LXL (plugin/lxl/configs/_base_/default_runtime.py): text log + WandbLoggerHook
log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='WandbLoggerHook',
             init_kwargs=dict(project='BEVDetViewofDelft-repro', name='pp_lidar_vod'),
             log_artifact=False),
    ])
