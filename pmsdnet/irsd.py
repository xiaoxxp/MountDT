import torch
from torch.nn import functional as F
from ultralytics import RTDETR
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.utils.loss import RTDETRDetectionLoss

from a1_student_architecture import R55PartialChannelBlock
from .pkd import pkd_loss


class MatchabilityLoss(RTDETRDetectionLoss):
    def _get_loss_class(self, pred_scores, targets, gt_scores, num_gts, postfix=""):
        labels = F.one_hot(targets.long(), self.nc + 1)[..., :self.nc].to(pred_scores)
        scores = gt_scores.reshape(*targets.shape, 1).clamp(0, 1).pow(1.5) * labels
        weights = labels + (1 - labels) * pred_scores.detach().sigmoid().pow(1.5)
        loss = F.binary_cross_entropy_with_logits(pred_scores, scores, weights, reduction="sum")
        return {"loss_class" + postfix: loss * self.loss_gain["class"] / max(num_gts, 1)}


def decoder_features(model, forward):
    features = []
    handle = model.model[-1].register_forward_pre_hook(
        lambda module, args: features.extend(args[0])
    )
    try:
        return forward(), features
    finally:
        handle.remove()


def attach_irsd(trainer):
    student = trainer.model
    teacher = RTDETR(trainer.teacher_path).model.float().to(trainer.device)
    teacher.eval().requires_grad_(False)
    student.criterion = MatchabilityLoss(nc=3, use_vfl=False, use_sl=False,
                                        use_emasl=False, use_svfl=False, use_emasvfl=False)
    detection_loss = student.loss

    def loss(batch, preds=None):
        if preds is not None or not student.training:
            return detection_loss(batch, preds=preds)
        images = batch["img"]
        with torch.no_grad():
            _, reference = decoder_features(teacher, lambda: teacher.predict(images))
        (total, items), features = decoder_features(student, lambda: detection_loss(batch))
        return total + len(images) * 6 * pkd_loss(features, reference), items

    student.loss = loss


class IRSDTrainer(RTDETRTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        student = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        for index, channels in ((6, 256), (7, 512)):
            student.model[index].blocks[1] = R55PartialChannelBlock(channels)
        if sum(p.numel() for p in student.parameters()) != 16053340:
            raise ValueError("Expected the three-class PMFDNet architecture")
        return student

    def train(self):
        self.add_callback("on_train_start", attach_irsd)
        return super().train()

    def save_model(self):
        # Keep the teacher and training-only loss out of student checkpoints.
        loss = self.model.__dict__.pop("loss")
        criterion = self.model.criterion
        del self.model.criterion
        try:
            return super().save_model()
        finally:
            self.model.criterion = criterion
            self.model.loss = loss
