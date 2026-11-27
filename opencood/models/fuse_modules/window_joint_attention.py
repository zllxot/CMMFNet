"""Full-resolution joint camera/LiDAR attention inside spatial windows."""

from typing import Tuple

import torch
from torch.nn import functional as F

from opencood.models.fuse_modules.clfm import CrossLinearFusion, LinearFusionAttention


class WindowJointAttention(LinearFusionAttention):
    def __init__(
        self, dim: int, input_resolution: Tuple[int, int], num_heads: int,
        window_size: int, shifted_windows: bool = False,
    ):
        if window_size < 1 or dim % num_heads:
            raise ValueError("Window size must be positive and channels divisible by heads")
        super().__init__(dim, input_resolution, num_heads)
        self.window_size = window_size
        self.shifted_windows = shifted_windows
        valid = torch.ones(1, *input_resolution, 1, dtype=torch.bool)
        valid_windows = self.partition(valid).squeeze(-1)
        self.register_buffer(
            "valid_keys", torch.cat((valid_windows, valid_windows), dim=1),
            persistent=False,
        )
        if shifted_windows:
            shifted_valid = self.partition(valid, window_size // 2).squeeze(-1)
            self.register_buffer(
                "shifted_valid_keys", torch.cat((shifted_valid, shifted_valid), dim=1),
                persistent=False,
            )

    def partition(self, feature: torch.Tensor, shift: int = 0) -> torch.Tensor:
        batch, height, width, channels = feature.shape
        window = self.window_size
        pad_height = (-(height + shift)) % window
        pad_width = (-(width + shift)) % window
        feature = F.pad(feature, (0, 0, shift, pad_width, shift, pad_height))
        height, width = feature.shape[1:3]
        return (
            feature.reshape(batch, height // window, window, width // window, window, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, window * window, channels)
        )

    def restore(self, windows: torch.Tensor, batch: int, shift: int = 0) -> torch.Tensor:
        height, width = self.input_resolution
        window = self.window_size
        padded_height = height + shift + (-(height + shift)) % window
        padded_width = width + shift + (-(width + shift)) % window
        return (
            windows.reshape(
                batch, padded_height // window, padded_width // window,
                window, window, self.dim,
            )
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, padded_height, padded_width, self.dim)
            [:, shift:shift + height, shift:shift + width]
        )

    def attend(
        self, queries: Tuple[torch.Tensor, torch.Tensor],
        keys: Tuple[torch.Tensor, torch.Tensor],
        values: Tuple[torch.Tensor, torch.Tensor], shift: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, _, _, channels = queries[0].shape
        queries = torch.cat((
            self.partition(queries[0], shift),
            self.partition(queries[1], shift),
        ), dim=1)
        keys = torch.cat((
            self.partition(keys[0], shift),
            self.partition(keys[1], shift),
        ), dim=1)
        values = torch.cat((self.partition(values[0], shift), self.partition(values[1], shift)), dim=1)
        tokens = 2 * self.window_size * self.window_size
        head_dim = channels // self.num_heads
        queries = queries.reshape(-1, tokens, self.num_heads, head_dim).transpose(1, 2)
        keys = keys.reshape(-1, tokens, self.num_heads, head_dim).transpose(1, 2)
        values = values.reshape(-1, tokens, self.num_heads, head_dim).transpose(1, 2)
        scores = (queries @ keys.transpose(-2, -1)) * head_dim ** -0.5
        valid = self.valid_keys if shift == 0 else self.shifted_valid_keys
        valid = valid.repeat(batch, 1)[:, None, None, :]
        scores = scores.masked_fill(~valid, float("-inf"))
        output = (scores.softmax(dim=-1) @ values).transpose(1, 2)
        lidar_windows, camera_windows = output.reshape(-1, tokens, channels).chunk(2, dim=1)
        return self.restore(lidar_windows, batch, shift), self.restore(camera_windows, batch, shift)

    def forward(
        self, lidar: torch.Tensor, camera: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, count, channels = lidar.shape
        height, width = self.input_resolution
        if camera.shape != lidar.shape or count != height * width or channels != self.dim:
            raise ValueError("Attention inputs must match the configured BEV grid and channels")
        lidar_map = lidar.reshape(batch, height, width, channels)
        camera_map = camera.reshape(batch, height, width, channels)
        lidar_query, lidar_key = self.qk_l(lidar_map).chunk(2, dim=-1)
        camera_query, camera_key = self.qk_i(camera_map).chunk(2, dim=-1)
        queries = (self.rope(lidar_query), self.rope(camera_query))
        keys = (self.rope(lidar_key), self.rope(camera_key))
        values = (lidar_map, camera_map)
        lidar_output, camera_output = self.attend(queries, keys, values)
        if self.shifted_windows:
            shifted_lidar, shifted_camera = self.attend(queries, keys, values, self.window_size // 2)
            lidar_output = (lidar_output + shifted_lidar) * 0.5
            camera_output = (camera_output + shifted_camera) * 0.5
        lidar_output = lidar_output + self.lepe_l(lidar_map.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        camera_output = camera_output + self.lepe_i(camera_map.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return lidar_output.reshape(batch, count, channels), camera_output.reshape(batch, count, channels)


class WindowTransformerFusion(CrossLinearFusion):
    def __init__(self, args: dict):
        nx, ny, _ = args["point_pillar_scatter"]["grid_size"]
        stride = args["base_bev_backbone"]["layer_strides"][0]
        super().__init__(feature_size=(ny // stride, nx // stride))
        attention = self.fusion.fusion
        self.fusion.fusion = WindowJointAttention(
            attention.dim, tuple(attention.input_resolution),
            attention.num_heads, args["window_size"], args.get("shifted_windows", False),
        )

    def forward(self, camera: torch.Tensor, lidar: torch.Tensor, return_projected: bool = False):
        fused, projected = super().forward(camera, lidar)
        return (fused, projected) if return_projected else fused
