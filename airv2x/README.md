# CMMFNet on AirV2X

CMMFNet predicts boxes in the ego vehicle's coordinate frame. It uses separate depth heads for ground and aerial cameras, projects all views onto the same BEV grid, and fuses camera and LiDAR features with shifted-window attention. Both settings use collaborative depth supervision (weight 0.5) and modality consistency learning (weight 0.01).

| Setting | Maximum vehicles / RSUs / drones | Target class IDs | Schedule |
| --- | --- | --- | --- |
| [B](cmmfnet_airv2x/configs/B.json) (default) | 5 / 5 / 5 | 1–6 | 25 epochs, Adam at 0.002, ×0.1 after epochs 15 and 20 |
| [A](cmmfnet_airv2x/configs/A.json) | 1 / 0 / 3 | 3–6 | 30 epochs, 5-epoch warmup to 0.001, cosine decay |

The vehicle count includes the ego vehicle. Each setting trains a single detection head over its target classes.

## Installation

Use a separate Linux environment for AirV2X. Both projects import a package named `opencood`. Run the commands below from the indicated directories so Python loads the AirV2X implementation.

From the CMMFNet repository root, clone the upstream code alongside this repository.

```bash
cd ..
git clone https://github.com/taco-group/AirV2X-Perception.git
cd AirV2X-Perception
git checkout 8b335883c6a84acf685aaa577b883120f22750f0
```

Follow the [AirV2X installation guide](https://github.com/taco-group/AirV2X-Perception/blob/8b335883c6a84acf685aaa577b883120f22750f0/doc/INSTALL.md) to install its dependencies and compile the operators. We used Python 3.7, PyTorch 1.12.1, torchvision 0.13.1, spconv-cu113 2.3.6, efficientnet-pytorch 0.3.0, and timm 0.9.2.

## Data preparation

Download and extract the [AirV2X-Perception dataset](https://huggingface.co/datasets/xiangbog/AirV2X-Perception). Point `DATA` to the directory containing `train/`, `val/`, and `test/`. Keep the original scene, timestamp, and agent folders. The loader uses RGB images, point clouds, calibration, and object annotations. It generates depth targets from the collaborating agents' LiDAR scans.

From the AirV2X-Perception checkout, activate its environment and switch to this directory.

```bash
conda activate airv2x
export PYTHONPATH="$PWD"
cd ../CMMFNet/airv2x
DATA=/path/to/AirV2X
```

## Training

Train setting B on two GPUs with one timestamp per GPU. The camera encoder loads ImageNet weights for EfficientNet-B0 on the first run.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
    --module cmmfnet_airv2x.train --protocol B --data "$DATA" --run-dir runs/B
```

For a single GPU, run the training module directly. This example trains setting A.

```bash
python -m cmmfnet_airv2x.train --protocol A --data "$DATA" --run-dir runs/A
```

Add `--resume` to the original command to continue from `latest.pth`. Each run saves its configuration, per-epoch checkpoints, and validation metrics. The checkpoint with the highest validation AP@0.5 is saved as `best_val.pth`.

## Evaluation

Evaluate the validation-selected checkpoint on the test split.

```bash
python -m cmmfnet_airv2x.evaluate --run-dir runs/B --split test
```

Use `--checkpoint epoch_021.pth` to select a specific epoch. If the dataset has moved, pass `--data "$DATA"`. The default output is `runs/B/test_best_val.json`. It reports BEV AP at IoU thresholds 0.3, 0.5, and 0.7 as fractions. The `all_frames` scores include every frame. The `official` scores follow the AirV2X evaluator and skip frames where the decoder returns `None`.

## Single-frame inference

Set `FRAME` to a timestamp directory and choose a vehicle ID present in that frame. The output contains the participating agent IDs, box corners in meters, and detection scores.

```bash
FRAME=/path/to/scene/timestamp_000000
python -m cmmfnet_airv2x.infer_frame \
    --config runs/B/config.json --checkpoint runs/B/best_val.pth \
    --frame "$FRAME" --ego-id 109 --output prediction.json
```
