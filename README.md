# Camera, 4D Radar and LiDAR 3D Object Detection on View-of-Delft

3D object detection on the [View-of-Delft (VoD)](https://tudelft-iv.github.io/view-of-delft-dataset/) dataset with one
code base for every sensor setup:

- **Camera:** [BEVDet](https://github.com/HuangJunJie2017/BEVDet) (ResNet-50), adapted to the single front camera of VoD.
- **4D radar:** [PointPillars](https://arxiv.org/abs/1812.05784) on one radar scan and on five accumulated scans, with a
  7-channel pillar encoder (range, azimuth, elevation, RCS, Doppler, compensated Doppler, time).
- **LiDAR:** PointPillars on the 64-layer LiDAR.
- **Camera + 4D radar:** [LXL](https://github.com/XiongWeiyi/LXL), integrated as a plugin (`plugin/lxl`).

The code base is BEVDet (dev2.0, MMDetection3D 1.0.0rc4) extended with a VoD dataset, the official VoD evaluation,
a multi-scan radar loader and the LXL model. All models below were trained on one NVIDIA A40 (48 GB).

## Results

VoD validation set (1,296 frames), final training epoch of every model.

| Model | Input | Config | Weights | Epochs | Batch | FPS ↑ | mAP entire area ↑ | mAP RoI ↑ |
|---|---|---|---|---|---|---|---|---|
| BEVDet-R50 | Camera | [bevdet_r50_vod.py](configs/vod/bevdet_r50_vod.py) | [download](https://drive.google.com/file/d/1yyp_goMWpBm08ssg7-fVe0SomlzotSra/view) | 24 | 64 | 39.2 | 13.48 | 32.69 |
| PointPillars | Radar, 1 scan | [pp_radar1_vod.py](configs/vod/pp_radar1_vod.py) | [download](https://drive.google.com/file/d/16wDC2OlZjaVsX4alGYHn09-tNnTvZkqV/view) | 40 | 64 | **88.8** | 41.39 | 64.85 |
| PointPillars | Radar, 5 scans | [pp_radar5_vod.py](configs/vod/pp_radar5_vod.py) | [download](https://drive.google.com/file/d/1uNIPRK8mgHWeUCj-VeO-ddVNeAN5AS7X/view) | 40 | 64 | 86.0 | 45.34 | 67.62 |
| PointPillars | LiDAR | [pp_lidar_vod.py](configs/vod/pp_lidar_vod.py) | [download](https://drive.google.com/file/d/1AOiK1jD1cvKn36wFl7ZmdE7RhtsXt3Al/view) | 40 | 64 | 27.1 | **58.85** | **79.40** |
| LXL<sup>†</sup> | Camera + radar, 5 scans | [lxl_vod.py](configs/vod/lxl_vod.py) | [download](https://drive.google.com/file/d/1OagJZ4VL_ZRvDMW9e6Lo7S4XwCpTRRsZ/view) | 80 | 6 | 13.3 | 54.23 | 70.78 |
| *LXL, as reported in the paper* | *Camera + radar, 5 scans* | | | | | | *56.31* | *72.93* |

Average precision per class (%):

| Model | Input | Car entire ↑ | Ped. entire ↑ | Cyc. entire ↑ | Car RoI ↑ | Ped. RoI ↑ | Cyc. RoI ↑ |
|---|---|---|---|---|---|---|---|
| BEVDet-R50 | Camera | 17.60 | 3.53 | 19.31 | 48.66 | 6.18 | 43.23 |
| PointPillars | Radar, 1 scan | 34.93 | 29.06 | 60.18 | 68.57 | 42.01 | 83.99 |
| PointPillars | Radar, 5 scans | 38.91 | 34.09 | 63.00 | 71.11 | 47.36 | 84.40 |
| PointPillars | LiDAR | **60.69** | 46.79 | 69.08 | **90.53** | **59.43** | **88.23** |
| LXL<sup>†</sup> | Camera + radar, 5 scans | 43.20 | **49.98** | **69.51** | 72.17 | 52.24 | 87.91 |
| *LXL, as reported in the paper* | *Camera + radar, 5 scans* | *42.33* | *49.48* | *77.12* | *72.18* | *58.30* | *88.31* |

- **Metric:** official VoD evaluation, 3D AP with 11 recall points; IoU 0.5 for cars and 0.25 for pedestrians and
  cyclists. *Entire area* covers all annotated objects; the *RoI* is the driving corridor in front of the vehicle
  (camera frame: −4 m < x < 4 m, z < 25 m).
- **Final epoch:** VoD has no public test labels, so we report the last epoch of training for every model instead of
  selecting the best validation epoch. The released LXL configuration keeps the best validation epoch.
- **FPS:** one A40, batch size 1, forward pass of the model including voxelization and NMS, without data loading;
  500 validation frames (the first five as warm-up), median of three runs, all models on the same GPU.
- <sup>†</sup>LXL follows its official recipe, with one change: the view transformation runs in FP32 instead of the
  released FP16, which overflowed and diverged to NaN in epoch 4 of our run.
- **Checkpoints:** the *Weights* links ([all on Google Drive](https://drive.google.com/drive/folders/1HAHbv5HuL9MWri9eD-5EjN3sWV3QaGpX))
  are the final checkpoints behind these numbers. Save one as `work_dirs/<config name>/epoch_<epochs>.pth`, e.g.
  `work_dirs/pp_lidar_vod/epoch_40.pth`, and the commands in [Train and evaluate](#train-and-evaluate) run unchanged.
- **Reproducing the numbers:** the table shows the evaluation run during training. Evaluating the same final
  checkpoints again with `tools/test.py` / `tools/test_v2.py` gives identical results for LXL and differs by at most
  0.05 mAP for PointPillars and 0.23 mAP for BEVDet.

## Visualizations

![Accuracy vs. speed](resources/vod/accuracy_vs_fps.png)

Ground truth (blue) and predictions with a score of at least 0.3 (orange) on three validation frames from different
sequences, chosen by their ground truth (several cars, pedestrians and cyclists within 35 m). Top: camera image;
bottom: bird's-eye view with the LiDAR points in grey and, for the models that use radar, the five accumulated radar
scans in black.

![VoD validation frame 00183](resources/vod/qualitative_00183.png)
![VoD validation frame 05074](resources/vod/qualitative_05074.png)
![VoD validation frame 08275](resources/vod/qualitative_08275.png)

To reproduce them, write the predictions in the KITTI format that the VoD evaluation reads, then draw them:

```shell
python tools/analysis_tools/plot_vod_speed_accuracy.py resources/vod/accuracy_vs_fps.png

python tools/test.py configs/vod/pp_lidar_vod.py work_dirs/pp_lidar_vod/epoch_40.pth --eval mAP \
    --eval-options submission_prefix=vis/pp_lidar_vod/           # -> vis/pp_lidar_vod/<frame>.txt
python tools/test_v2.py configs/vod/lxl_vod.py work_dirs/lxl_vod/epoch_80.pth --eval mAP \
    --eval-options submission_prefix=vis/lxl_vod/                # -> vis/lxl_vod/pts_bbox/<frame>.txt
# (BEVDet also writes to <dir>/pts_bbox/; the radar models like the LiDAR one)
python tools/analysis_tools/vis_vod.py --frame 00183 --out resources/vod/qualitative_00183.png \
    --model BEVDet-R50 camera vis/bevdet_r50_vod/pts_bbox --model PointPillars radar5 vis/pp_radar5_vod \
    --model PointPillars lidar vis/pp_lidar_vod --model LXL camera+radar5 vis/lxl_vod/pts_bbox
```

## Installation

Tested with Python 3.8, CUDA 11.3, PyTorch 1.10.0, mmcv-full 1.5.3, mmdet 2.25.1 and mmsegmentation 0.25.0.

```shell
conda create -n bevdet-vod python=3.8 -y
conda activate bevdet-vod
pip install torch==1.10.0+cu113 torchvision==0.11.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.5.3 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html
pip install mmdet==2.25.1 mmsegmentation==0.25.0
pip install "numpy<1.21" numba==0.53.0 "networkx>=2.2,<2.3" "trimesh>=2.35.39,<2.35.40" \
    nuscenes-devkit lyft_dataset_sdk plyfile scikit-image tensorboard "setuptools<60" ninja "pillow<10" \
    "wandb<0.19" laspy open3d yapf==0.40.1
pip install -v -e .   # builds the CUDA ops; nvcc 11.3 needs gcc <= 10
```

## Data

Request and download VoD from the [dataset website](https://tudelft-iv.github.io/view-of-delft-dataset/) and place it
(or a link to it) at `data/view_of_delft_PUBLIC`:

```
data/view_of_delft_PUBLIC/
├── lidar/           # ImageSets/, training/, testing/
├── radar/           # single radar scan
├── radar_3frames/
└── radar_5frames/   # five accumulated radar scans
```

Create the info files (written into the dataset folder). BEVDet and PointPillars use the first, LXL the second:

```shell
export PYTHONPATH=$PWD
python tools/create_data_bevdet.py --root-path data/view_of_delft_PUBLIC --split train
python tools/create_data_bevdet.py --root-path data/view_of_delft_PUBLIC --split val
python tools/create_data_vod.py --root-path data/view_of_delft_PUBLIC/
```

Pretrained weights, in `ckpts/`:

- `bevdet-r50-cbgs.pth`: BEVDet-R50-CBGS trained on nuScenes, from the
  [BEVDet model zoo](https://github.com/HuangJunJie2017/BEVDet#main-results). BEVDet is initialised from it.
- `yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth`: YOLOX-S trained on COCO, the frozen image backbone of LXL
  ([download](https://download.openmmlab.com/mmdetection/v2.0/yolox/yolox_s_8x8_300e_coco/yolox_s_8x8_300e_coco_20211121_095711-4592a793.pth)).

## Train and evaluate

Run all commands from the repository root with `export PYTHONPATH=$PWD`. The configs log to Weights & Biases; run
`wandb login` first or set `WANDB_MODE=offline`.

```shell
# BEVDet and PointPillars (evaluation on the validation set after every epoch)
python tools/train.py configs/vod/pp_lidar_vod.py --work-dir work_dirs/pp_lidar_vod --validate --seed 0
# LXL (validates after every epoch by default)
python tools/train_v2.py configs/vod/lxl_vod.py --work-dir work_dirs/lxl_vod --seed 0

# Evaluate a checkpoint (entire area and RoI)
python tools/test.py configs/vod/pp_lidar_vod.py work_dirs/pp_lidar_vod/epoch_40.pth --eval mAP
python tools/test_v2.py configs/vod/lxl_vod.py work_dirs/lxl_vod/epoch_80.pth --eval mAP

# Inference speed
python tools/analysis_tools/benchmark.py configs/vod/pp_lidar_vod.py work_dirs/pp_lidar_vod/epoch_40.pth
```

## Repository layout

| Path | Content |
|---|---|
| `configs/vod/` | One config per model in the results table |
| `configs/bevdet/`, `configs/pointpillars/`, `configs/_base_/` | Base configs the VoD configs inherit from (plus the original BEVDet configs) |
| `mmdet3d/datasets/view_of_delft_dataset.py`, `mmdet3d/datasets/vod/` | VoD dataset and the official VoD evaluation |
| `mmdet3d/models/voxel_encoders/radar_7pillar_vfe.py` | 7-channel radar pillar encoder |
| `plugin/lxl/`, `tools/{train_v2,test_v2,create_data_vod}.py` | LXL, from the [official code](https://github.com/XiongWeiyi/LXL) |
| `tools/analysis_tools/vis_vod.py`, `tools/analysis_tools/plot_vod_speed_accuracy.py`, `resources/vod/` | The figures above |

## Acknowledgements

This repository builds on [BEVDet](https://github.com/HuangJunJie2017/BEVDet),
[MMDetection3D](https://github.com/open-mmlab/mmdetection3d), [LXL](https://github.com/XiongWeiyi/LXL),
[OpenPCDet](https://github.com/open-mmlab/OpenPCDet) and the
[View-of-Delft devkit](https://github.com/tudelft-iv/view-of-delft-dataset).

## Citation

```
@article{palffy2022multi,
  title   = {Multi-class road user detection with 3+1D radar in the View-of-Delft dataset},
  author  = {Palffy, Andras and Pool, Ewoud and Baratam, Srimannarayana and Kooij, Julian FP and Gavrila, Dariu M},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {7}, number = {2}, pages = {4961--4968}, year = {2022}
}
@article{huang2021bevdet,
  title   = {BEVDet: High-performance Multi-camera 3D Object Detection in Bird-Eye-View},
  author  = {Huang, Junjie and Huang, Guan and Zhu, Zheng and Yun, Ye and Du, Dalong},
  journal = {arXiv preprint arXiv:2112.11790}, year = {2021}
}
@inproceedings{lang2019pointpillars,
  title     = {PointPillars: Fast Encoders for Object Detection from Point Clouds},
  author    = {Lang, Alex H and Vora, Sourabh and Caesar, Holger and Zhou, Lubing and Yang, Jiong and Beijbom, Oscar},
  booktitle = {CVPR}, pages = {12697--12705}, year = {2019}
}
@article{xiong2023lxl,
  title   = {LXL: LiDAR Excluded Lean 3D Object Detection with 4D Imaging Radar and Camera Fusion},
  author  = {Xiong, Weiyi and Liu, Jianan and Huang, Tao and Han, Qing-Long and Xia, Yuxuan and Zhu, Bing},
  journal = {IEEE Transactions on Intelligent Vehicles}, year = {2023}
}
```

## License

Apache 2.0, see [LICENSE](LICENSE).
