# Collaborative Multimodal Fusion Network for Multiagent Perception

> Lei Zhang, Binglu Wang, Yongqiang Zhao, Yuan Yuan, Tianfei Zhou, and Zhijun Li<br>
> *IEEE Transactions on Cybernetics*, vol. 55, no. 1, pp. 486–498, 2025. [Paper](https://doi.org/10.1109/TCYB.2024.3491756)

This repository provides the PyTorch implementation of **CMMFNet** for collaborative 3D vehicle detection on OPV2V.

## Overview

When one vehicle has only a partial view of a nearby car, another vehicle may see it from a different angle. CMMFNet encodes each vehicle's LiDAR scan and four camera views in bird's-eye view (BEV). It first aggregates features across vehicles within each modality, then fuses the LiDAR and camera features to predict 3D boxes in the ego vehicle's frame.

![Figure 2 from the paper. LiDAR and camera streams from two vehicles feed a collaborative fusion network and a 3D detection head.](figures/framework.jpg)

*Figure 2 from the paper. Each vehicle shares intermediate features with the ego vehicle for 3D detection.*

The released OPV2V model uses attention to aggregate LiDAR features across vehicles and takes the element-wise maximum of aligned camera BEV features. Shifted-window attention then fuses the two BEV maps. During training, **collaborative depth supervision (CDS)** projects LiDAR returns from multiple vehicles into each camera to supervise depth estimation. **Modality consistency learning (MCL)** uses LiDAR features to guide camera features at positive detection anchors. [Model](opencood/models/cmmfnet.py) · [OPV2V configuration](opencood/hypes_yaml/cmmfnet_opv2v.yaml)

## Results on OPV2V

Table I of the paper reports the following average precision (%) for CMMFNet. [Paper](https://doi.org/10.1109/TCYB.2024.3491756)

| Test split | AP@0.5 | AP@0.7 |
| --- | ---: | ---: |
| Default Towns | 92.8 | 87.0 |
| Culver City | 88.0 | 80.1 |

## Installation

Use Linux x86-64 with a C compiler and an NVIDIA driver compatible with CUDA 11.3. The Conda environment includes Python 3.7 and PyTorch 1.12.1.

```bash
git clone https://github.com/zllxot/CMMFNet.git
cd CMMFNet
conda env create -f environment.yml
conda activate cmmfnet
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
```

## Data preparation

Download the LiDAR scans, camera images, and YAML annotations for all four OPV2V splits. Keep the original scene and agent directories inside each split. [OPV2V download and preparation guide](https://opencood.readthedocs.io/en/latest/md_files/data_intro.html#opv2v)

```text
data/opv2v_data_dumping/
├── train/
├── validate/
├── test/
└── test_culver_city/
```

If the downloaded Culver City folder is named `test_culvercity`, set `culver_dir` to that path or rename the folder as shown above. To use a different data location, update `root_dir`, `validate_dir`, `test_dir`, and `culver_dir`. [OPV2V configuration](opencood/hypes_yaml/cmmfnet_opv2v.yaml)

## Training

The default configuration trains for 25 epochs with two scenes per GPU. The first run downloads ImageNet weights for the EfficientNet-B0 camera encoder.

Train on a single GPU with the following command.

```bash
python -m opencood.tools.train --output_dir runs/cmmfnet_opv2v
```

For two GPUs on one machine, launch one process per GPU and use a fresh run directory.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
    --module opencood.tools.train --output_dir runs/cmmfnet_opv2v_2gpu
```

Each epoch writes a checkpoint and validation metrics to the run directory. To resume, add `--resume` to the original training command.

## Evaluation

Choose a checkpoint using `val/<epoch>/metrics.yaml`. The example below evaluates the single-GPU run's epoch-25 checkpoint on both OPV2V test splits.

```bash
RUN=runs/cmmfnet_opv2v
for SPLIT in default culver_city; do
    python -m opencood.tools.inference --config "$RUN/config.yaml" \
        --checkpoint "$RUN/net_epoch25.pth" --split "$SPLIT" \
        --output-dir "$RUN/eval_epoch25/$SPLIT"
done
```

Use a new output directory for each evaluation. The evaluator writes BEV AP at IoU thresholds 0.5 and 0.7 as fractions in `metrics.json`. Use `--split validate` to evaluate the validation set.

## Roadmap

- [ ] Release AirV2X support after the air-ground experiments are complete.

## Citation

```bibtex
@article{zhang2025cmmfnet,
  title   = {Collaborative Multimodal Fusion Network for Multiagent Perception},
  author  = {Zhang, Lei and Wang, Binglu and Zhao, Yongqiang and Yuan, Yuan and Zhou, Tianfei and Li, Zhijun},
  journal = {IEEE Transactions on Cybernetics},
  year    = {2025},
  volume  = {55},
  number  = {1},
  pages   = {486--498},
  doi     = {10.1109/TCYB.2024.3491756}
}
```

## Acknowledgments

We thank the OpenCOOD authors for the cooperative perception framework and the OPV2V dataset, the Lift-Splat-Shoot authors for the camera-to-BEV implementation, and the Fast R-CNN authors for the bounding-box overlap operator. [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) · [Lift-Splat-Shoot](https://github.com/nv-tlabs/lift-splat-shoot) · [Fast R-CNN](https://github.com/rbgirshick/fast-rcnn)
