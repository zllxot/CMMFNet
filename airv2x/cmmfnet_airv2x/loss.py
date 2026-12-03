"""The final CMMFNet objective on heterogeneous AirV2X camera grids."""

import torch
import torch.distributed as dist
from torch.nn import functional as F

from opencood.loss.point_pillar_loss import PointPillarLoss


def distributed_mean(total, count):
    # DDP averages gradients across ranks; a global valid-element count gives
    # an element-wise mean even when agent counts differ across devices.
    if dist.is_available() and dist.is_initialized():
        count = count.detach().clone()
        dist.all_reduce(count)
        return total * dist.get_world_size() / count.clamp_min(1)
    return total / count.clamp_min(1)


def collaborative_depth(supervision):
    sums, counts = [], []
    for probs, labels in supervision:
        if labels.shape != probs.shape[:1] + probs.shape[2:]:
            raise ValueError("CDS targets and predictions must have identical view and image grids")
        valid = labels >= 0
        prob = probs.float().gather(1, labels.long().clamp_min(0).unsqueeze(1)).squeeze(1)
        focal = -0.25 * (1 - prob).square() * prob.clamp_min(1e-7).log()
        sums.append(focal.masked_fill(~valid, 0).sum())
        counts.append(valid.sum())
    return distributed_mean(torch.stack(sums).sum(), torch.stack(counts).sum())


def foreground_consistency(camera, teacher, positives):
    foreground = positives.gt(0).any(dim=-1)
    student = camera.permute(0, 2, 3, 1)[foreground].float()
    reference = teacher.detach().permute(0, 2, 3, 1)[foreground].float()
    valid = reference.square().sum(-1) > 0
    distance = 1 - F.cosine_similarity(student, reference, dim=-1, eps=1e-6)
    return distributed_mean(distance.masked_fill(~valid, 0).sum(), valid.sum())


class AirV2XCMMFNetLoss(PointPillarLoss):
    def __init__(self, args):
        super().__init__(args)
        self.cds_weight = args["cds_weight"]
        self.mcl_weight = args["mcl_weight"]
        if (args["auxiliary"] != "cds_mcl" or self.cds_weight != 0.5
                or self.mcl_weight != 0.01):
            raise ValueError("The final CMMFNet requires CDS 0.5 and MCL 0.01")

    def forward(self, output, labels):
        detection = super().forward(output, labels)
        if not self.training:
            return detection
        depth = collaborative_depth(output["depth_supervision"])
        consistency = foreground_consistency(output["cam_feats"], output["lid_feats"],
                                             labels["pos_equal_one"])
        total = detection + self.cds_weight * depth + self.mcl_weight * consistency
        self.loss_dict.update(Depth_loss=depth.detach(), Consistency_loss=consistency.detach(),
                              total_loss=total.detach())
        return total
