"""Cross-modal fusion on the aligned AirV2X grid."""

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.

    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob, 3):0.3f}'


class RoPE(torch.nn.Module):
    r"""Rotary Positional Embedding.
    """

    def __init__(self, shape, base=10000):
        super(RoPE, self).__init__()

        channel_dims, feature_dim = shape[:-1], shape[-1]
        k_max = feature_dim // (2 * len(channel_dims))

        assert feature_dim % k_max == 0

        # angles
        theta_ks = 1 / (base ** (torch.arange(k_max) / k_max))
        angles = torch.cat([t.unsqueeze(-1) * theta_ks for t in
                            torch.meshgrid([torch.arange(d) for d in channel_dims], indexing='ij')], dim=-1)

        # rotation
        rotations_re = torch.cos(angles).unsqueeze(dim=-1)
        rotations_im = torch.sin(angles).unsqueeze(dim=-1)
        rotations = torch.cat([rotations_re, rotations_im], dim=-1)
        self.register_buffer('rotations', rotations)

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        x = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
        pe_x = torch.view_as_complex(self.rotations) * x
        return torch.view_as_real(pe_x).flatten(-2)


class WindowJointAttention(nn.Module):
    def __init__(
        self, dim: int, input_resolution: Tuple[int, int], num_heads: int,
        window_size: int, shifted_windows: bool = False,
    ):
        if window_size < 1 or dim % num_heads:
            raise ValueError("Window size must be positive and channels divisible by heads")
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.rope = RoPE(shape=(input_resolution[0], input_resolution[1], dim))

        self.qk_l = nn.Linear(dim, dim * 2, bias=True)
        self.lepe_l = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

        self.qk_i = nn.Linear(dim, dim * 2, bias=True)
        self.lepe_i = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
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


class LinearFusion(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, out_channel, window_size, mlp_ratio=4., drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.out_channel = out_channel

        # for lidar_features
        self.cpe_l1 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm_l1 = norm_layer(dim)
        self.in_proj_l = nn.Linear(dim, dim)
        self.act_proj_l = nn.Linear(dim, dim)
        self.dwc_l = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act_l = nn.SiLU()
        self.out_proj_l = nn.Linear(dim, dim)
        self.drop_path_l = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.cpe_l2 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm_l2 = norm_layer(dim)
        self.mlp_l = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

        # for img_features
        self.cpe_i1 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm_i1 = norm_layer(dim)
        self.in_proj_i = nn.Linear(dim, dim)
        self.act_proj_i = nn.Linear(dim, dim)
        self.dwc_i = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act_i = nn.SiLU()
        self.out_proj_i = nn.Linear(dim, dim)
        self.drop_path_i = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.cpe_i2 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm_i2 = norm_layer(dim)
        self.mlp_i = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

        self.fusion = WindowJointAttention(dim, input_resolution, num_heads, window_size, True)

        self.conv1 = nn.Sequential(
            nn.Conv2d(self.dim * 2, self.out_channel, 1, padding=0),
            nn.BatchNorm2d(self.out_channel),
            nn.ReLU(True)
        )

    def forward(self, lidar, img):
        H, W = self.input_resolution
        B, L, C = lidar.shape
        assert L == H * W, "input feature has wrong size"
        assert lidar.shape == img.shape, "inputs should have the same shape"

        lidar = lidar + self.cpe_l1(lidar.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        shortcut_l = lidar
        lidar = self.norm_l1(lidar)
        act_res_l = self.act_l(self.act_proj_l(lidar))
        lidar = self.in_proj_l(lidar).view(B, H, W, C)
        lidar = self.act_l(self.dwc_l(lidar.permute(0, 3, 1, 2))).permute(0, 2, 3, 1).view(B, L, C)

        img = img + self.cpe_i1(img.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        shortcut_i = img
        img = self.norm_i1(img)
        act_res_i = self.act_i(self.act_proj_i(img))
        img = self.in_proj_i(img).view(B, H, W, C)
        img = self.act_i(self.dwc_i(img.permute(0, 3, 1, 2))).permute(0, 2, 3, 1).view(B, L, C)

        lidar, img = self.fusion(lidar, img)

        lidar = self.out_proj_l(lidar * act_res_l)
        lidar = shortcut_l + self.drop_path_l(lidar)
        lidar = lidar + self.cpe_l2(lidar.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        lidar = lidar + self.drop_path_l(self.mlp_l(self.norm_l2(lidar)))
        lidar = lidar.reshape(B, H, W, C).permute(0, 3, 1, 2)

        img = self.out_proj_i(img * act_res_i)
        img = shortcut_i + self.drop_path_i(img)
        img = img + self.cpe_i2(img.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        img = img + self.drop_path_i(self.mlp_i(self.norm_i2(img)))
        img = img.reshape(B, H, W, C).permute(0, 3, 1, 2)

        fusion_features = torch.cat([lidar, img], dim=1)
        fusion_features = self.conv1(fusion_features)
        return fusion_features


class CrossLinearFusion(nn.Module):
    def __init__(self,
                 lidar_in_channel=384,
                 lidar_out_channel=128,
                 fusion_dim=128,
                 feature_size=(100, 352),
                 window_size=8,
                 num_heads=4,
                 out_channel=256):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(lidar_in_channel, lidar_out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(lidar_out_channel),
            nn.ReLU(True)
        )

        self.fusion = LinearFusion(fusion_dim, feature_size, num_heads, out_channel, window_size, drop_path=0.1)

    def forward(self, img_bev, lidar_bev):
        lidar_bev_features = self.conv(lidar_bev)
        lidar1 = lidar_bev_features.flatten(2).transpose(1, 2)
        img1 = img_bev.flatten(2).transpose(1, 2)
        mm_bev = self.fusion(lidar1, img1)
        return mm_bev, lidar_bev_features
