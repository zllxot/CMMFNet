"""Depth-weighted LSS pooling into an already aligned ego grid."""

import torch


def projection_indices(camera_pose, intrinsic, post_rotation, post_translation,
                       depths, image_size, feature_size, roi, voxel_size, grid_size):
    """Return flat depth, image-pixel and BEV-cell indices for visible frustum samples."""
    height, width = feature_size
    image_h, image_w = image_size
    device = camera_pose.device
    y, x = torch.meshgrid(torch.linspace(0, image_h - 1, height, device=device),
                          torch.linspace(0, image_w - 1, width, device=device), indexing="ij")
    uv = torch.stack([x.flatten(), y.flatten()], 1)
    raw = torch.linalg.solve(post_rotation[:, :2, :2],
                             (uv[None] - post_translation[:, None, :2]).transpose(1, 2))
    pixels = torch.cat((raw, torch.ones_like(raw[:, :1])), 1)
    rays = (camera_pose[:, :3, :3] @ torch.linalg.solve(intrinsic, pixels)).transpose(1, 2)
    xyz = (rays[:, None] * depths[None, :, None, None] +
           camera_pose[:, None, None, :3, 3])
    xidx = ((xyz[..., 0] - roi[0]) / voxel_size[0]).floor().long()
    yidx = ((xyz[..., 1] - roi[1]) / voxel_size[1]).floor().long()
    nx, ny = grid_size
    keep = ((xidx >= 0) & (xidx < nx) & (yidx >= 0) & (yidx < ny) &
            (xyz[..., 2] >= roi[2]) & (xyz[..., 2] < roi[5]))
    sample = keep.flatten().nonzero(as_tuple=True)[0]
    pixels_per_view = height * width
    view = torch.div(sample, depths.numel() * pixels_per_view, rounding_mode="floor")
    pixel = view * pixels_per_view + sample % pixels_per_view
    return sample, pixel, (yidx[keep] * nx + xidx[keep])


class Splat(torch.autograd.Function):
    """Pool one agent's views without materializing a views x depth x pixels x C volume."""

    chunk_size = 32768

    @staticmethod
    def forward(ctx, features, probabilities, sample, pixel, voxel, num_cells):
        ctx.save_for_backward(features, probabilities, sample, pixel, voxel)
        output = features.new_zeros((num_cells, features.shape[1]))
        for start in range(0, sample.numel(), Splat.chunk_size):
            rows = slice(start, start + Splat.chunk_size)
            weighted = features[pixel[rows]] * probabilities[sample[rows], None]
            output.index_add_(0, voxel[rows], weighted)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        features, probabilities, sample, pixel, voxel = ctx.saved_tensors
        grad_features = torch.zeros_like(features)
        grad_probabilities = torch.zeros_like(probabilities)
        for start in range(0, sample.numel(), Splat.chunk_size):
            rows = slice(start, start + Splat.chunk_size)
            grad = grad_output[voxel[rows]]
            grad_features.index_add_(0, pixel[rows], grad * probabilities[sample[rows], None])
            grad_probabilities[sample[rows]] = (grad * features[pixel[rows]]).sum(dim=1)
        return grad_features, grad_probabilities, None, None, None, None
