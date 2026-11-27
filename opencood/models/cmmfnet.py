# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib


import torch.nn as nn
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.att_bev_backbone import AttBEVBackbone
from opencood.models.sub_modules.lift_splat_shoot import LiftSplatShoot
from opencood.models.fuse_modules.window_joint_attention import WindowTransformerFusion


class CMMFNet(nn.Module):
    """Cooperative PointPillar and camera BEV detection with shifted-window attention."""
    def __init__(self, args):
        super().__init__()

        # PIllar VFE
        self.pillar_vfe = PillarVFE(args['pillar_vfe'],
                                    num_point_features=4,
                                    voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = AttBEVBackbone(args['base_bev_backbone'], 64)

        self.cam_to_bev = LiftSplatShoot(args)

        self.cross_fuse = WindowTransformerFusion(args)
        self.auxiliary = args.get('auxiliary')

        self.cls_head = nn.Conv2d(256, args['anchor_number'], kernel_size=1)
        self.reg_head = nn.Conv2d(256, 7 * args['anchor_num'], kernel_size=1)

    def forward(self, data_dict):
        pairwise_t_matrix = data_dict['pairwise_t_matrix']

        voxel_features = data_dict['processed_lidar']['voxel_features']
        voxel_coords = data_dict['processed_lidar']['voxel_coords']
        voxel_num_points = data_dict['processed_lidar']['voxel_num_points']
        record_len = data_dict['record_len']

        lidar_batch_dict = {'voxel_features': voxel_features,
                            'voxel_coords': voxel_coords,
                            'voxel_num_points': voxel_num_points,
                            'record_len': record_len}

        imgs = data_dict['image_inputs']['imgs']
        rots = data_dict['image_inputs']['rots']
        trans = data_dict['image_inputs']['trans']
        intrins = data_dict['image_inputs']['intrins']
        post_rots = data_dict['image_inputs']['post_rots']
        post_trans = data_dict['image_inputs']['post_trans']

        cam_batch_dict = {'imgs': imgs,
                          'rots': rots,
                          'trans': trans,
                          'intrins': intrins,
                          'post_rots': post_rots,
                          'post_trans': post_trans,
                          'pairwise_t_matrix': pairwise_t_matrix,
                          'record_len': record_len}

        cam_features_2d, depth = self.cam_to_bev(cam_batch_dict)

        lidar_batch_dict = self.pillar_vfe(lidar_batch_dict)
        lidar_batch_dict = self.scatter(lidar_batch_dict)
        lidar_batch_dict = self.backbone(lidar_batch_dict)

        lidar_features_2d = lidar_batch_dict['spatial_features_2d']

        auxiliary = {}
        if self.training and self.auxiliary in ('mcl', 'cds_mcl'):
            fused_feats, projected = self.cross_fuse(
                cam_features_2d, lidar_features_2d, return_projected=True)
            auxiliary.update(cam_feats=cam_features_2d, lid_feats=projected.detach())
        else:
            fused_feats = self.cross_fuse(cam_features_2d, lidar_features_2d)
        if self.training and self.auxiliary in ('cds', 'cds_mcl'):
            auxiliary.update(depth_probs=depth, depth_targets=data_dict['image_inputs']['depth_targets'])

        psm = self.cls_head(fused_feats)
        rm = self.reg_head(fused_feats)

        output_dict = {'psm': psm,
                       'rm': rm}

        output_dict.update(auxiliary)
        return output_dict
