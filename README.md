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

## Quick start

Run from the repository root. The table summary and demonstration use Python 3.8 or later and the standard library.

```bash
python scripts/summarize_table5.py
python -m examples.synthetic_tracking
```

The first command recomputes the means and sample standard deviations across the three runs in Table 5. The second demonstrates how two role-labelled detection boxes are delivered to independent trackers using synthetic coordinates. [PKD and the tracker interface](docs/reproduction.md) describes model integration, study settings, and release status.

## Results

### Detection on the manuscript validation split (Table 2)

| Model | mAP50 (%) | AP50 for mounted cow (%) | Parameters (M) | GFLOPs per image |
| --- | ---: | ---: | ---: | ---: |
| RT-DETR-R18 | 87.47 | 78.98 | 20.09 | 59.34 |
| PMSDNet | 93.35 | 87.65 | 16.05 | 53.72 |

Table 2 reports a fixed comparison run. In the three-run Table 5 comparison with a frozen R50 teacher, CWD achieved the highest mean mAP50 (93.90%) and mounted-cow AP50 (88.61%). PKD achieved the highest mounting-cow AP50 (96.96%) and 93.60% mean mAP50. [Detector comparison](results/table2_detection.csv) · [Table 5 per-run results](results/table5_distillation_runs.csv) · [Teacher comparison](results/table6_teacher_selection.csv)

### Tracking on CowMount-Track (Table 7)

| Tracker | Success AUC (%) | F1 (%) | HOTA (%) | IDF1 (%) |
| --- | ---: | ---: | ---: | ---: |
| ODTrack | 80.33 | 80.45 | 79.56 | 97.00 |
| MCATrack | 84.82 | 86.14 | 85.77 | 99.23 |

Both trackers used annotated first-frame boxes and a search factor of 4 for this comparison. [Full Table 7](results/table7_tracking.csv)

## Data and weights

CowMount-Track has 81 sequences and 162 role-labelled trajectories. The main tracking evaluation used 18 sequences. The detection dataset contains frame-level interaction and participant boxes.

This companion includes the PKD loss, an interface for independent role tracking, and selected aggregate experiment records. Access to the original farm frames, annotations, trained checkpoints, and complete training and evaluation pipelines is pending.

## Citation

For attribution, use the manuscript title and author list above. Publication venue and DOI are pending.
