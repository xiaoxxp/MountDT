import torch
from torch.nn import functional as F


def _standardize(x):
    dims = (0, 2, 3)
    return (x - x.mean(dims, keepdim=True)) / (x.std(dims, unbiased=True, keepdim=True) + 1e-6)


def pkd_loss(student_features, teacher_features):
    if len(student_features) != 3 or len(teacher_features) != 3:
        raise ValueError("Expected P3, P4 and P5 from both models")

    total = 0.0
    for student, teacher in zip(student_features, teacher_features):
        if student.ndim != 4 or student.shape != teacher.shape:
            raise ValueError("PKD requires matching NCHW features")
        total = total + F.mse_loss(_standardize(student), _standardize(teacher.detach())) / 2
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite PKD loss")
    return total
