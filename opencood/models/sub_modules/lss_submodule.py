# Portions adapted from Lift-Splat-Shoot. Copyright (C) 2020 NVIDIA Corporation.
# See the NVIDIA license in opencood/models/sub_modules/lift_splat_shoot.py.

import torch
from torch import nn
from efficientnet_pytorch import EfficientNet
from torchvision.models.resnet import resnet18
import torch.nn.functional as F
from opencood.utils.camera_utils import bin_depths
from opencood.models.fuse_modules.self_attn import ScaledDotProductAttention
from opencood.models.sub_modules.torch_transformation_utils import warp_affine_simple


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()

        self.up = nn.Upsample(scale_factor=scale_factor, mode='bilinear',
                              align_corners=True)  # 上采样 BxCxHxW->BxCx2Hx2W

        self.conv = nn.Sequential(  # 两个3x3卷积
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),  # inplace=True使用原地操作，节省内存
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2):
        x1 = self.up(x1)  # 对x1进行上采样
        x1 = torch.cat([x2, x1], dim=1)  # 将x1和x2 concat 在一起
        return self.conv(x1)


class CamEncode(nn.Module):  # 提取图像特征进行图像编码
    def __init__(self, D, C, downsample, ddiscr, mode, use_gt_depth=False, depth_supervision=True, pretrained=True):
        super(CamEncode, self).__init__()
        self.D = D  # 42
        self.C = C  # 64
        self.downsample = downsample
        self.d_min = ddiscr[0]
        self.d_max = ddiscr[1]
        self.num_bins = ddiscr[2]
        self.mode = mode
        self.use_gt_depth = use_gt_depth
        self.depth_supervision = depth_supervision  # in the case of not use gt depth

        self.trunk = (EfficientNet.from_pretrained("efficientnet-b0") if pretrained
                      else EfficientNet.from_name("efficientnet-b0"))

        self.up1 = Up(320 + 112, 512)  # 上采样模块，输入输出通道分别为320+112和512
        if downsample == 8:
            self.up2 = Up(512 + 40, 512)
        if not use_gt_depth:
            self.depth_head = nn.Conv2d(512, self.D, kernel_size=1, padding=0)  # 1x1卷积，变换维度
        self.image_head = nn.Conv2d(512, self.C, kernel_size=1, padding=0)

    def get_depth_dist(self, x, eps=1e-5):  # 对深度维进行softmax，得到每个像素不同深度的概率
        return F.softmax(x, dim=1)

    def get_gt_depth_dist(self, x):  # 对深度维进行onehot，得到每个像素不同深度的概率
        """
        Args:
            x: [B*N, H, W]
        Returns:
            x: [B*N, D, fH, fW]
        """
        target = self.training
        torch.clamp_max_(x, self.d_max)  # save memory
        # [B*N, H, W], indices (float), value: [0, num_bins)
        depth_indices, mask = bin_depths(x, self.mode, self.d_min, self.d_max, self.num_bins, target=target)
        depth_indices = depth_indices[:, self.downsample // 2::self.downsample, self.downsample // 2::self.downsample]
        onehot_dist = F.one_hot(depth_indices.long()).permute(0, 3, 1, 2)  # [B*N, num_bins, fH, fW]

        if not target:
            mask = mask[:, self.downsample // 2::self.downsample, self.downsample // 2::self.downsample].unsqueeze(1)
            onehot_dist *= mask

        return onehot_dist, depth_indices

    def get_eff_features(self, x):  # 使用efficientnet提取特征
        # adapted from https://github.com/lukemelas/EfficientNet-PyTorch/blob/master/efficientnet_pytorch/model.py#L231

        endpoints = dict()

        # Stem
        x = self.trunk._swish(self.trunk._bn0(self.trunk._conv_stem(x)))  # x: 24 x 32 x 64 x 176
        prev_x = x

        # Blocks
        for idx, block in enumerate(self.trunk._blocks):
            drop_connect_rate = self.trunk._global_params.drop_connect_rate
            if drop_connect_rate:
                drop_connect_rate *= float(idx) / len(self.trunk._blocks)  # scale drop connect_rate
            x = block(x, drop_connect_rate=drop_connect_rate)
            if prev_x.size(2) > x.size(2):
                endpoints['reduction_{}'.format(len(endpoints) + 1)] = prev_x
            prev_x = x

        # Head
        endpoints['reduction_{}'.format(len(endpoints) + 1)] = x  # x: 24 x 320 x 4 x 11
        x = self.up1(endpoints['reduction_5'],
                     endpoints['reduction_4'])  # 先对endpoints[4]进行上采样，然后将 endpoints[5]和endpoints[4] concat 在一起
        if self.downsample == 8:
            x = self.up2(x, endpoints['reduction_3'])
        return x  # x: 24 x 512 x 8 x 22

    def forward(self, x, focal=False):
        if focal:
            return self._forward_focal(x)
        else:
            return self._forward_bce(x)

    def _forward_focal(self, x):
        """
        Returns:
            log_depth : [B*N, D, fH, fW], or None if not used latter
            depth_gt_indices : [B*N, fH, fW], or None if not used latter
            new_x : [B*N, C, D, fH, fW]
        """
        x_img = x[:, :3:, :, :]
        x_depth = x[:, 3, :, :]
        features = self.get_eff_features(x_img)
        x_img = self.image_head(features)  # x: B*N x C x fH x fW(24 x 64 x 8 x 22)

        depth_gt, depth_gt_indices = self.get_gt_depth_dist(x_depth)
        if self.use_gt_depth:
            new_x = depth_gt.unsqueeze(1) * x_img.unsqueeze(2)  # new_x: 24 x 64 x 41 x 8 x 18
            return None, None, depth_gt, x_img, new_x
        else:
            depth_logit = self.depth_head(features)
            depth = self.get_depth_dist(depth_logit)
            new_x = depth.unsqueeze(1) * x_img.unsqueeze(2)  # new_x: 24 x 64 x 41 x 8 x 18
            if self.depth_supervision:
                # return depth_logit, depth_gt_indices, depth_gt, x_img, new_x
                return (depth_logit, depth_gt_indices), new_x
            else:
                return None, None, depth_gt, x_img, new_x

    def _forward_bce(self, x):
        """
        Returns:
            log_depth : [B*N, D, fH, fW], or None if not used latter
            depth_gt_indices : [B*N, fH, fW], or None if not used latter
            new_x : [B*N, C, D, fH, fW]
        """
        x_img = x[:, :3:, :, :]
        # x_depth = x[:, 3, :, :]
        features = self.get_eff_features(x_img)
        x_img = self.image_head(features)  # x: B*N x C x fH x fW(24 x 64 x 8 x 22)

        depth_logit = self.depth_head(features)
        depth = self.get_depth_dist(depth_logit)
        new_x = depth.unsqueeze(1) * x_img.unsqueeze(2)  # new_x: 24 x 64 x 41 x 8 x 18

        # return depth_logit, None, None, None, new_x
        # return depth, None, None, None, new_x
        return depth, new_x


class BevEncodeMSFusion(nn.Module):
    """
    Multiscale version of ResNet Encoder
    """

    def __init__(self, fusion_args):  # inC: 64  outC: not 1 for object detection
        super(BevEncodeMSFusion, self).__init__()
        args = fusion_args['args']
        inC = args['in_channels']
        self.discrete_ratio = args['voxel_size'][0]
        self.downsample_rate = 1
        # 使用resnet的前3个stage作为backbone
        trunk = resnet18(pretrained=False, zero_init_residual=True)
        self.conv1 = nn.Conv2d(inC, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = trunk.bn1
        self.relu = trunk.relu  # make it 64 channels

        self.layer1 = trunk.layer1
        self.layer2 = trunk.layer2
        self.layer3 = trunk.layer3

        self.up_layer1 = Up(64 + 256, 256, scale_factor=2)
        self.up_layer2 = Up(128 + 256, 256, scale_factor=2)
        self.down_layer = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU(inplace=True)
        )
        if fusion_args['core_method'] == "max_ms":
            self.fuse_module = [MaxFusion(), MaxFusion(), MaxFusion()]
        elif fusion_args['core_method'] == "att_ms":
            self.fuse_module = [AttFusion(64), AttFusion(128), AttFusion(256)]
        else:
            raise ValueError(f"Unsupported camera fusion: {fusion_args['core_method']}")

    def forward(self, x, record_len, pairwise_t_matrix):  # x: B*N x 128 x 200 x 704
        _, C, H, W = x.shape
        B, L = pairwise_t_matrix.shape[:2]

        # (B,L,L,2,3)
        pairwise_t_matrix = pairwise_t_matrix[:, :, :, [0, 1], :][:, :, :, :, [0, 1, 3]]  # [B, L, L, 2, 3]
        pairwise_t_matrix[..., 0, 1] = pairwise_t_matrix[..., 0, 1] * H / W
        pairwise_t_matrix[..., 1, 0] = pairwise_t_matrix[..., 1, 0] * W / H
        pairwise_t_matrix[..., 0, 2] = pairwise_t_matrix[..., 0, 2] / (
                    self.downsample_rate * self.discrete_ratio * W) * 2
        pairwise_t_matrix[..., 1, 2] = pairwise_t_matrix[..., 1, 2] / (
                    self.downsample_rate * self.discrete_ratio * H) * 2

        x = self.conv1(x)  # x: B*N x 64 x 100 x 352
        x = self.bn1(x)
        x = self.relu(x)

        x1 = self.layer1(x)  # x1: B*N x 64 x 100 x 352
        x2 = self.layer2(x1)  # x2: B*N x 128 x 50 x 176
        x3 = self.layer3(x2)  # x3: B*N x 256 x 25 x 88
        x_single = self.down_layer(self.up_layer1(self.up_layer2(x3, x2), x1))  # B*N x 128 x 100 x 352

        x1_fuse = self.fuse_module[0](x1, record_len, pairwise_t_matrix)  # B x 64 x 100 x 352
        x2_fuse = self.fuse_module[1](x2, record_len, pairwise_t_matrix)  # B x 128 x 50 x 176
        x3_fuse = self.fuse_module[2](x3, record_len, pairwise_t_matrix)  # B x 256 x 25 x 88

        x_fuse = self.down_layer(self.up_layer1(self.up_layer2(x3_fuse, x2_fuse), x1_fuse))  # B x 128 x 100 x 352

        return x_single, x_fuse


def regroup(x, record_len):
    cum_sum_len = torch.cumsum(record_len, dim=0)
    split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
    return split_x


class MaxFusion(nn.Module):
    def __init__(self):
        super(MaxFusion, self).__init__()

    def forward(self, x, record_len, pairwise_t_matrix):
        _, C, H, W = x.shape
        B, L = pairwise_t_matrix.shape[:2]
        split_x = regroup(x, record_len)
        batch_node_features = split_x
        out = []
        # iterate each batch
        for b in range(B):
            N = record_len[b]
            t_matrix = pairwise_t_matrix[b][:N, :N, :, :]
            # update each node i
            i = 0  # ego
            neighbor_feature = warp_affine_simple(batch_node_features[b],
                                                  t_matrix[i, :, :, :],
                                                  (H, W))
            out.append(torch.max(neighbor_feature, dim=0)[0])
        out = torch.stack(out)

        return out


class AttFusion(nn.Module):
    def __init__(self, feature_dims):
        super(AttFusion, self).__init__()
        self.att = ScaledDotProductAttention(feature_dims)

    def forward(self, xx, record_len, pairwise_t_matrix):
        _, C, H, W = xx.shape
        B, L = pairwise_t_matrix.shape[:2]
        split_x = regroup(xx, record_len)
        batch_node_features = split_x
        out = []
        # iterate each batch
        for b in range(B):
            N = record_len[b]
            t_matrix = pairwise_t_matrix[b][:N, :N, :, :]
            # update each node i
            i = 0  # ego
            x = warp_affine_simple(batch_node_features[b], t_matrix[i, :, :, :], (H, W))
            cav_num = x.shape[0]
            x = x.view(cav_num, C, -1).permute(2, 0, 1)  # (H*W, cav_num, C), perform self attention on each pixel.
            h = self.att(x, x, x)
            h = h.permute(1, 2, 0).view(cav_num, C, H, W)[0, ...]  # C, W, H before
            out.append(h)

        out = torch.stack(out)
        return out
