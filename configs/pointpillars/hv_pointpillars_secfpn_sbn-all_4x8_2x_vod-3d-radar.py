_base_ = [
    '../_base_/models/hv_pointpillars_secfpn_vod_radar_nov.py',
    '../_base_/datasets/vod-3d-radar.py', 
    '../_base_/schedules/cyclic_40e.py',
    '../_base_/default_runtime.py'
]
