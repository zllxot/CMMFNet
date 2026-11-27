"""Training-only collaborative depth and foreground consistency objectives."""

import math
import torch
from torch.nn import functional as F

from opencood.loss.point_pillar_loss import PointPillarLoss


def foreground_cosine(camera: torch.Tensor, lidar: torch.Tensor, positives: torch.Tensor):
    # Select corresponding BEV sites before normalization. The teacher still
    # receives its ordinary gradients from the detection objective.
    foreground = positives.gt(0).any(dim=-1)
    student = camera.permute(0, 2, 3, 1)[foreground].float()
    teacher = lidar.detach().permute(0, 2, 3, 1)[foreground].float()
    valid = teacher.square().sum(dim=-1) > 0
    distance = 1 - F.cosine_similarity(student, teacher, dim=-1, eps=1e-6)
    return distance.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def depth_focal(probs: torch.Tensor, labels: torch.Tensor):
    labels = labels.flatten(0, 1)
    if labels.shape != probs.shape[:1] + probs.shape[2:]:
        raise ValueError("CDS labels and LSS depth predictions must share a camera grid")
    valid = labels >= 0
    prob = probs.float().gather(1, labels.clamp_min(0).unsqueeze(1)).squeeze(1)
    focal = -0.25 * (1 - prob).square() * prob.clamp_min(1e-7).log()
    return focal.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


class ShiftedAuxLoss(PointPillarLoss):
    def __init__(self, args: dict):
        super().__init__(args)
        self.mode = args['auxiliary']
        if self.mode == 'cds_mcl':
            self.weights = {'Depth_loss': args['cds_weight'], 'Consistency_loss': args['mcl_weight']}
        elif self.mode in ('cds', 'mcl'):
            tag = 'Depth_loss' if self.mode == 'cds' else 'Consistency_loss'
            self.weights = {tag: args['aux_weight']}
        else:
            raise ValueError("Unknown auxiliary objective: " + self.mode)
        if any(not math.isfinite(w) or w <= 0 for w in self.weights.values()):
            raise ValueError("Auxiliary weights must be finite and positive")

    def forward(self, output_dict: dict, target_dict: dict) -> torch.Tensor:
        detection = super().forward(output_dict, target_dict)
        if not self.training:
            return detection
        losses = {}
        if 'Depth_loss' in self.weights:
            losses['Depth_loss'] = depth_focal(output_dict['depth_probs'], output_dict['depth_targets'])
        if 'Consistency_loss' in self.weights:
            losses['Consistency_loss'] = foreground_cosine(
                output_dict['cam_feats'], output_dict['lid_feats'], target_dict['pos_equal_one'])
        total = detection
        for tag, value in losses.items():
            total = total + self.weights[tag] * value
            self.loss_dict[tag] = value.detach()
        self.loss_dict['total_loss'] = total
        if len(losses) == 1:
            self.loss_dict['auxiliary_loss'] = next(iter(losses.values())).detach()
        return total

    def logging(self, epoch, batch_id, batch_len, writer, pbar=None):
        super().logging(epoch, batch_id, batch_len, writer, pbar)
        for tag in self.weights:
            writer.add_scalar(tag, self.loss_dict[tag].item(), epoch * batch_len + batch_id)
