# Dairy Cow Estrus Mounting Detection and Tracking

**奶牛发情爬跨检测与跟踪 · PMSDNet + MCATrack**

Research companion for *Which dairy cow shows signs of estrus? Identifying mounting roles with interaction-region supervision and tracking of both cows*.

Haowen Pan, Xingshi Xu, Seri Azi, Xiangfeng Kong, Xiaopeng Du, and Huaibo Song.

## Method

PMSDNet detects the mounting interaction and identifies the two participants. It uses a partial-channel dual-branch residual block in stages 4 and 5, DEIM annotation supervision, and three-scale Pearson correlation coefficient-based knowledge distillation (PKD). The final distillation configuration uses a frozen RT-DETR-R50 teacher for 200 epochs. Inference uses the student EMA weights.

MCATrack fine-tunes ODTrack on farm footage. The detection-to-tracking workflow initializes two independent single-object tracker instances with the role-specific boxes and shares the same weights across both instances.

```mermaid
flowchart LR
    A["Farm video"] --> B["PMSDNet"]
    B --> I["Mounting interaction box"]
    B --> C["Mounting cow box"]
    B --> D["Mounted cow box"]
    C --> E["MCATrack for mounting cow"]
    D --> F["MCATrack for mounted cow"]
    E --> G["Role-labelled trajectories"]
    F --> G
```

| Label | Meaning |
| --- | --- |
| `Mounting` | Interaction region containing the mounting pair |
| `oestrus-1` | Cow performing the mounting |
| `oestrus-2` | Cow being mounted |

These labels describe observed mounting roles. An observed role is a behavioral cue and requires additional evidence to establish reproductive status.

## Environment

The detector experiments used Linux, Python 3.8.10, PyTorch 1.12.1 and CUDA 11.3 on an NVIDIA RTX 3090. This is the manuscript environment.

## Quick start

The repository currently provides two integration components:

- [PKD loss](pmsdnet/pkd.py) accepts aligned P3, P4 and P5 features in NCHW format from the student and frozen teacher. Training used a distillation coefficient of 6 over 200 epochs. The method follows the PKD formulation by Cao et al. (2022).
- [Dual-role tracking](pmsdnet/role_tracking.py) accepts the first frame, preselected `oestrus-1` and `oestrus-2` boxes in pixel `(x, y, width, height)` format, and a factory that creates independent tracker instances. Running it on farm footage requires an ODTrack-compatible MCATrack adapter and checkpoint.

The standalone training, evaluation and video demo entry points are pending release. Full video inference requires the PMSDNet detector and MCATrack weights.

## Results

### Detection on the manuscript validation split (Table 2)

| Model | mAP50 (%) | AP50 for mounted cow (%) | Parameters (M) | GFLOPs per image |
| --- | ---: | ---: | ---: | ---: |
| RT-DETR-R18 | 87.47 | 78.98 | 20.09 | 59.34 |
| PMSDNet | 93.35 | 87.65 | 16.05 | 53.72 |

Table 2 reports a fixed comparison run on the manuscript validation split.

### Tracking on CowMount-Track (Table 7)

| Tracker | Success AUC (%) | F1 (%) | HOTA (%) | IDF1 (%) |
| --- | ---: | ---: | ---: | ---: |
| ODTrack | 80.33 | 80.45 | 79.56 | 97.00 |
| MCATrack | 84.82 | 86.14 | 85.77 | 99.23 |

Both trackers used annotated first-frame boxes and a search factor of 4 for this comparison. In the proposed detection-to-tracking workflow, PMSDNet supplies the two initial boxes.

## Data and weights

CowMount-Track has 81 sequences and 162 role-labelled trajectories. The main tracking evaluation used 18 sequences. The detection dataset contains frame-level interaction and participant boxes.

Access to the original farm frames, annotations and trained checkpoints is pending.

## Citation

For attribution, use the manuscript title and author list above. Publication venue and DOI are pending.
