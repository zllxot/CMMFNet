"""CMMFNet with type-specific camera depth heads on the AirV2X ego grid."""

import hashlib
from pathlib import Path

import torch
from efficientnet_pytorch import EfficientNet
from torch import nn


from opencood.models.common_modules.att_bev_backbone import AttBEVBackbone
from opencood.models.common_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.lss_submodule import BevEncodeMSFusion, CamEncode, Up

from .clfm import CrossLinearFusion
from .geometry import depth_edges
from .splat import Splat, projection_indices


class CameraEncoder(nn.Module):
    """Original EfficientNet-B0 and 512-channel decoder shared across real camera views."""

    get_eff_features = CamEncode.get_eff_features

    def __init__(self, initialize_backbone=True):
        super().__init__()
        self.downsample = 8
        # AirV2X has EfficientNet-PyTorch 0.3, while the source run used the
        # ImageNet weights named by later versions. Their B0 state keys match.
        self.trunk = EfficientNet.from_name("efficientnet-b0")
        if initialize_backbone:
            weights = Path(torch.hub.get_dir()) / "checkpoints" / "efficientnet-b0-355c32eb.pth"
            digest = "355c32ebf5c7b2e19ed8f926daea5b6d71c8744a49aab3148fc90775fbaac5a3"
            if not weights.exists():
                url = ("https://github.com/lukemelas/EfficientNet-PyTorch/releases/"
                       "download/1.0/efficientnet-b0-355c32eb.pth")
                torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True)
            if hashlib.sha256(weights.read_bytes()).hexdigest() != digest:
                raise ValueError("EfficientNet-B0 pretrained checkpoint checksum mismatch")
            self.trunk.load_state_dict(torch.load(str(weights), map_location="cpu"), strict=True)
        if not hasattr(self.trunk, "_swish"):
            self.trunk._swish = nn.SiLU()
        self.up1 = Up(320 + 112, 512)
        self.up2 = Up(512 + 40, 512)
        self.image_head = nn.Conv2d(512, 128, 1)
        self.depth_heads = nn.ModuleDict({
            "ground": nn.Conv2d(512, len(depth_edges("vehicle")) - 1, 1),
            "drone": nn.Conv2d(512, len(depth_edges("drone")) - 1, 1),
        })

    def forward(self, images, head):
        features = self.get_eff_features(images)
        probabilities = self.depth_heads[head](features).float().softmax(dim=1)
        return self.image_head(features), probabilities


class AlignedBEVEncoder(BevEncodeMSFusion):
    """Original multi-scale max fusion, with identity alignment after 3D projection."""

    def forward(self, grid, sizes):
        x1 = self.layer1(self.relu(self.bn1(self.conv1(grid))))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        levels = [torch.stack([nodes.max(0).values for nodes in level.split(sizes)])
                  for level in (x1, x2, x3)]
        return self.down_layer(self.up_layer1(self.up_layer2(levels[2], levels[1]), levels[0]))


class LidarBEVEncoder(AttBEVBackbone):
    def forward(self, grid, lengths):
        result = super().forward({"spatial_features": grid, "record_len": lengths})
        return result["spatial_features_2d"]


class AirV2XCMMFNetModel(nn.Module):
    def __init__(self, args, initialize_backbone=True):
        super().__init__()
        if (args["auxiliary"] != "cds_mcl" or args["window_size"] != 8
                or not args["shifted_windows"]):
            raise ValueError("The final CMMFNet requires both auxiliaries and shifted 8x8 windows")
        self.roi = tuple(args["lidar_range"])
        self.voxel_size = tuple(args["voxel_size"])
        nx, ny, nz = [round((self.roi[i + 3] - self.roi[i]) / self.voxel_size[i])
                      for i in range(3)]
        if nz != 1 or nx % 8 or ny % 8:
            raise ValueError("PointPillars requires one z slice and a grid divisible by eight")
        self.grid_size = (nx, ny)
        self.chunk_size = int(args.get("camera_chunk_size", 2))
        if self.chunk_size < 1:
            raise ValueError("camera_chunk_size must be positive")
        self.camera = CameraEncoder(initialize_backbone=initialize_backbone)
        for platform in ("vehicle", "rsu", "drone"):
            self.register_buffer("depths_" + platform,
                                 torch.as_tensor(depth_edges(platform)[:-1], dtype=torch.float32))
        self.camera_bev = AlignedBEVEncoder(
            {"core_method": "max_ms", "args": {"in_channels": 128, "voxel_size": self.voxel_size}})
        self.pillar = PillarVFE({"num_filters": [64], "use_absolute_xyz": True,
                                 "with_distance": False, "use_norm": True},
                                4, self.voxel_size, self.roi)
        self.lidar_bev = LidarBEVEncoder({
            "layer_nums": [3, 5, 8], "layer_strides": [2, 2, 2],
            "num_filters": [64, 128, 256], "upsample_strides": [1, 2, 4],
            "num_upsample_filter": [128, 128, 128],
        }, 64)
        resolution = (ny // 2, nx // 2)
        self.fusion = CrossLinearFusion(feature_size=resolution, window_size=args["window_size"])
        self.cls_head = nn.Conv2d(256, 2, 1)
        self.reg_head = nn.Conv2d(256, 14, 1)

    def _camera_grid(self, groups, sizes):
        nx, ny = self.grid_size
        agent_grids = [None] * sum(sizes)
        supervision = []
        for platform, group in groups.items():
            images = group["imgs"]
            if images.shape[0] == 0:
                continue
            if images.shape[1] != 3:
                raise ValueError("The camera input must contain only RGB")
            head = "drone" if platform == "drone" else "ground"
            encoded = [self.camera(chunk, head)
                       for chunk in images.split(self.chunk_size)]
            features = torch.cat([item[0] for item in encoded])
            probs = torch.cat([item[1] for item in encoded])
            if self.training:
                supervision.append((probs, group["depth_targets"]))
            by_agent = {}
            for view, agent in enumerate(group["agent_indices"].tolist()):
                by_agent.setdefault(agent, []).append(view)
            for agent, views in by_agent.items():
                if agent_grids[agent] is not None:
                    raise ValueError("Camera groups disagree on agent identity")
                with torch.cuda.amp.autocast(enabled=False):
                    sample, pixel, voxel = projection_indices(
                        group["cam_to_ego"][views].float(), group["intrins"][views].float(),
                        group["post_rots"][views].float(), group["post_trans"][views].float(),
                        getattr(self, "depths_" + platform), images.shape[-2:], features.shape[-2:],
                        self.roi, self.voxel_size, self.grid_size)
                    image = features[views].permute(0, 2, 3, 1).reshape(-1, 128).float()
                    grid = Splat.apply(image, probs[views].reshape(-1), sample, pixel, voxel, nx * ny)
                agent_grids[agent] = grid.T.reshape(128, ny, nx)
        if any(grid is None for grid in agent_grids):
            raise ValueError("A selected agent has no camera views")
        return torch.stack(agent_grids), supervision

    def _lidar_grid(self, voxels, num_agents):
        coords = voxels["voxel_coords"].long()
        nx, ny = self.grid_size
        spatial = voxels["voxel_features"].new_zeros((num_agents * ny * nx, 64))
        if len(coords):
            features = self.pillar(dict(voxels))["pillar_features"].reshape(-1, 64)
            cell = (coords[:, 0] * ny + coords[:, 2]) * nx + coords[:, 3]
            spatial[cell] = features.to(spatial.dtype)
        return spatial.reshape(num_agents, ny, nx, 64).permute(0, 3, 1, 2).contiguous()

    def forward(self, ego):
        lengths = ego["record_len"]
        sizes = lengths.tolist()
        grid, supervision = self._camera_grid(ego["image_inputs"], sizes)
        camera = self.camera_bev(grid, sizes)
        lidar_grid = self._lidar_grid(ego["processed_lidar"], sum(sizes))
        lidar = self.lidar_bev(lidar_grid, lengths)
        fused, teacher = self.fusion(camera, lidar)
        output = {"psm": self.cls_head(fused), "rm": self.reg_head(fused)}
        if self.training:
            output.update(cam_feats=camera, lid_feats=teacher.detach(), depth_supervision=supervision)
        return output
