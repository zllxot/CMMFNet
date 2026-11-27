# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib

def build_preprocessor(preprocess_cfg, train):
    from .sp_voxel_preprocessor import SpVoxelPreprocessor

    method = preprocess_cfg['core_method']
    if method != 'SpVoxelPreprocessor':
        raise ValueError(f'Unsupported pre_processor method: {method}')
    return SpVoxelPreprocessor(preprocess_cfg, train)
