# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

def build_postprocessor(anchor_cfg, train):
    from .lidar_camera_postprocessor import LidarCameraPostprocessor

    method = anchor_cfg['core_method']
    if method != 'LidarCameraPostprocessor':
        raise ValueError(f'Unsupported post_processor method: {method}')
    return LidarCameraPostprocessor(anchor_cfg, train)
