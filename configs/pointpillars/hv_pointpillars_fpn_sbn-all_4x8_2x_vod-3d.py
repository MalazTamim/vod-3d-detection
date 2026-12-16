_base_ = [
    '../_base_/models/hv_pointpillars_fpn_vod.py',#secfpn vod
    '../_base_/datasets/vod-3d.py',  
    # '../_base_/schedules/cyclic_40e.py',
    '../_base_/schedules/schedule_2x.py',

    '../_base_/default_runtime.py'
]
