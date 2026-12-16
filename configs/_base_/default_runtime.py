checkpoint_config = dict(interval=1)
# yapf:disable push
# By default we use textlogger hook and tensorboard
# For more loggers see
# https://mmcv.readthedocs.io/en/latest/api.html#mmcv.runner.LoggerHook
# load_from = "checkpoints/hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d.pth"

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
         dict(
            type="WandbLoggerHook",
            init_kwargs={'project': 'Report - Radar PointPillars 1.2'},#, 'id': 'hn4th93j', 'resume': 'allow'
            log_artifact=False,#Report - Radar PointPillars 1.2
        ),
    ])
# yapf:enable
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = None
load_from = None
resume_from = None
workflow = [('train', 1), ('val', 1)]

# disable opencv multithreading to avoid system being overloaded
opencv_num_threads = 0
# set multi-process start method as `fork` to speed up the training
mp_start_method = 'fork'
