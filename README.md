# Dairy Cow Estrus Mounting Detection and Tracking

*Which dairy cow shows signs of estrus? Identifying mounting roles with supervision from interaction regions and tracking of both cows*

## 1. Abstract

During mounting, the two cows overlap, which makes their roles difficult to distinguish. We combine PMFDNet, a detector that predicts the interaction region and both role-specific boxes, with MCATrack, which follows both cows after initialization. PMFDNet achieved 93.60% mAP50 and 93.04% F1 on the detection test split. On the tracking test sequences, MCATrack achieved 84.82% success AUC and 85.77% HOTA.

## 2. What we do

We detect the mounting interaction, identify the mounting cow and the mounted cow, and follow both animals as they separate.

![Figure 6. PMFDNet mounting-interaction detection and MCATrack tracking of both cows](figure-6.png)

*Figure 6. Detection and tracking of the two participants in a mounting event.*

## 3. Why we do it

1. Mounting is a behavioral cue for estrus monitoring. Identifying which cow performs the mounting and which cow is mounted helps staff follow up on the observed event.
2. The two cows often occlude each other during mounting. After they separate, tracking preserves the role assigned at detection.

## 4. What we accomplished

1. PMFDNet uses partial-channel dual-branch residual blocks and combines DEIM detection supervision with multi-scale feature distillation in IRSD.
2. MCATrack fine-tunes ODTrack on farm videos. Two tracker instances use the same checkpoint and maintain separate states for the mounting and mounted cows.

## 5. Environment

The experimental platform ran Linux and used an NVIDIA GeForce RTX 3090 graphics processing unit (GPU). The PMFDNet software environment comprised Python 3.8.10, PyTorch 1.12.1, and CUDA 11.3.

```bash
conda create -n pmfdnet python=3.8.10 -y
conda activate pmfdnet
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install numpy==1.24.3 opencv-python==4.10.0.84 albumentations==1.3.1
pip install scipy pandas matplotlib PyYAML tqdm pycocotools thop
```

## 6. Quick Start

1. Prepare the mounting detection dataset and its YAML file.
2. Set the dataset and RT-DETR-R50 teacher checkpoint paths in `my_train.py`.
3. Train PMFDNet with `python my_train.py`.
4. Set the ODTrack configuration and MCATrack checkpoint in `my_predict.py`.
5. Set the PMFDNet checkpoint and video path, then run `python my_predict.py`.

## 7. Dataset

We used CowMount-Track to evaluate tracking. Related data: [Google Drive](https://drive.google.com/drive/folders/141ugLESIekckWuz_2YrEqxBS9Tpjxx-i?usp=drive_link) or [Baidu Netdisk](https://pan.baidu.com/s/1OpxwcvfrQ8b0rWomOy7WIg) (Code: ed35)

## 8. Results

PMFDNet achieved 88.11% AP50 for the mounted cow at 141.16 FPS. In the proposed workflow, PMFDNet's two role-specific detection boxes initialize separate MCATrack instances. For the tracking evaluation, both ODTrack and MCATrack used annotated first-frame boxes and a search factor of 4. MCATrack improved HOTA from 79.56% to 85.77% compared with ODTrack.

[**Performance display**](https://raw.githubusercontent.com/xiaoxxp/MountDT/main/Effect%20display.mp4)
