# Reproduction notes

## Detection

The manuscript reports Linux, Python 3.8.10, PyTorch 1.12.1, CUDA 11.3, and an NVIDIA GeForce RTX 3090 for detector experiments. Train and evaluate with the manuscript split and fixed epoch-200 student EMA endpoint for the corresponding experiment. Table 2 is a fixed comparison run. Table 5 is a separate comparison using three paired seeds and one frozen R50 teacher across Mimic, MGD, CWD, and PKD. Table 6 compares teachers using PKD.

The loss in `pmsdnet/pkd.py` implements the three-scale component of the training objective. Pass already-aligned floating point NCHW tensors in P3, P4, P5 order. Standardization uses the sample standard deviation over batch and spatial positions for each channel. Pass the raw loss into the training runner with the same batch reduction convention as its annotation loss. The paper's distillation coefficient is 6. Teacher features are detached in the loss. The original PKD formulation is credited to Cao et al. (2022) and its MMRazor implementation.

```python
from pmsdnet.pkd import pkd_loss

distillation_loss = pkd_loss(student_features, frozen_teacher_features)
```

Use a compatible PyTorch environment to import this component. The complete detector topology, DEIM integration, and exact train/evaluation configuration require the original experiment bundle.

## Tracking

`pmsdnet/role_tracking.py` takes a frame, two preselected role-specific boxes in pixel `(x, y, width, height)` format, and a factory that creates a fresh tracker instance for each role. Put box filtering and participant selection upstream. Supply an adapter that initializes and updates the original ODTrack-compatible backend with the MCATrack checkpoint. The two trackers keep separate state across subsequent frames. `examples/synthetic_tracking.py` shows the expected protocol.

The manuscript's standalone tracking comparison starts from annotated boxes. In the proposed detection-to-tracking workflow, the two role boxes come from the detector. Keeping track of that initialization source matters when comparing results.

## Results provenance

The CSV for Table 5 contains the method, seed, and six endpoint metrics from the final per-run export underlying manuscript §3.1.3. Values are percentages. The summary script computes mean and sample standard deviation across three runs per method. Tables 2, 6, and 7 are transcribed from the English fourth manuscript draft. The empty PMSDNet FPS cell in Table 2 reflects the missing value in the manuscript. The repository currently supports regeneration of the Table 5 summary from exported metrics.
