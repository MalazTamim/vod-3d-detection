# Reproduction: PointPillars, 4D radar, 1 scan, VoD (report Table 1, row "PointPillars R (1 Sweep)").
# Inherits the released config unchanged (Radar7PillarVFE, 7 features, no rotation aug, max 10 points/pillar);
# only data paths, batch size / lr, schedule length and logging differ.
_base_ = ['../../configs/pointpillars/hv_pointpillars_secfpn_sbn-all_4x8_2x_vod-3d-radar.py']

batch_size = 64      # same as LiDAR (user 2026-12-08); 0.39 GiB/sample measured -> ~25 GiB on the A40
# Same per-sample setting as LiDAR (report: "similar settings"; released radar config: lr 0.003 at batch 16,
# i.e. linear-scaled 0.0015 at batch 8). AdamW -> square-root scaling; cyclic policy peaks at 10x.
lr = 0.0015 * (batch_size / 8) ** 0.5
max_epochs = 40

data_root = 'data/view_of_delft_PUBLIC/'
data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=12,
    train=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_train.pkl'),
    val=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_val.pkl'),
    test=dict(data_root=data_root, ann_file=data_root + 'bevdetv2-view-of-delft_infos_val.pkl'))

optimizer = dict(lr=lr)
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
evaluation = dict(interval=1)
checkpoint_config = dict(interval=1)

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='WandbLoggerHook',
             init_kwargs=dict(project='BEVDetViewofDelft-repro', name='pp_radar1_vod'),
             log_artifact=False),
    ])
