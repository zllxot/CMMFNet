# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

GT_RANGE = [-140, -40, -3, 140, 40, 1]
COM_RANGE = 70


def build_dataset(dataset_cfg, visualize=False, train=True):
    from .lidar_camera_intermediate_fusion_dataset import LidarCameraIntermediateFusionDataset

    method = dataset_cfg['fusion']['core_method']
    if method != 'LidarCameraIntermediateFusionDataset':
        raise ValueError(f'Unsupported datasets method: {method}')
    return LidarCameraIntermediateFusionDataset(dataset_cfg, visualize, train)
