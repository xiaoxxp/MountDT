"""Three-scale, channel-normalized PKD loss used in PMFDNet training."""

import torch
from torch.nn import functional as F


def _standardize(feature):
    batch, channels, height, width = feature.shape
    values = feature.permute(1, 0, 2, 3).reshape(channels, -1)
    standardized = (values - values.mean(dim=1, keepdim=True)) / (
        values.std(dim=1, keepdim=True, unbiased=True) + 1e-6
    )
    return standardized.reshape(channels, batch, height, width).permute(1, 0, 2, 3)


def pkd_loss(student_features, teacher_features):
    """Return unweighted PKD for aligned P3, P4, P5 tensors."""
    if len(student_features) != 3 or len(teacher_features) != 3:
        raise ValueError("Expected exactly three feature levels for each model")

    terms = []
    for level, (student, teacher) in enumerate(zip(student_features, teacher_features), 3):
        if not isinstance(student, torch.Tensor) or not isinstance(teacher, torch.Tensor):
            raise TypeError(f"P{level} must contain tensors")
        if student.ndim != 4 or student.shape != teacher.shape:
            raise ValueError(f"P{level} tensors must have identical NCHW shapes")
        batch, channels, height, width = student.shape
        if not channels or batch * height * width < 2:
            raise ValueError(f"P{level} needs at least one channel and two samples per channel")
        if not student.is_floating_point() or student.dtype != teacher.dtype or student.device != teacher.device:
            raise ValueError(f"P{level} needs matching floating-point dtype and device")
        term = F.mse_loss(_standardize(student), _standardize(teacher.detach())) / 2
        if not torch.isfinite(term):
            raise FloatingPointError(f"Non-finite PKD loss at P{level}")
        terms.append(term)
    total = sum(terms)
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite PKD loss across the three levels")
    return total
