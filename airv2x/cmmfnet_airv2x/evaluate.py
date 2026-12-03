"""Evaluate one CMMFNet checkpoint on AirV2X in dataset order."""

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader


THRESHOLDS = (0.3, 0.5, 0.7)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def fingerprint(config):
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def to_device(data, device):
    if torch.is_tensor(data):
        return data.to(device, non_blocking=True)
    if isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    if isinstance(data, list):
        return [to_device(v, device) for v in data]
    if isinstance(data, tuple):
        return tuple(to_device(v, device) for v in data)
    return data


@torch.no_grad()
def forward_frame(model, dataset, batch, device, criterion=None):
    labels = None
    if criterion is not None:
        ego = batch["ego"]
        target = dataset.post_processor.generate_label(
            gt_box_center=ego["object_bbx_center"][0].numpy(), mask=ego["object_bbx_mask"][0].numpy(),
            anchors=dataset.anchors)
        labels = to_device(dataset.post_processor.collate_batch([target]), device)
    batch = to_device(batch, device)
    output = model(batch["ego"])
    loss = float(criterion(output, labels)) if labels is not None else None
    return batch, output, loss


def make_eval_loader(config, split, workers):
    from .dataset import AirV2XCMMFNet

    params = dict(config)
    if split == "test":
        params["validate_dir"] = params["test_dir"]
    elif split != "val":
        raise ValueError("Expected val or test split")
    ds = AirV2XCMMFNet(params, visualize=False, train=False)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers,
                      collate_fn=ds.collate_batch_test, pin_memory=False,
                      **({"prefetch_factor": 1} if workers else {}))


def new_stats():
    return {threshold: dict(tp=[], fp=[], score=[], gt=0) for threshold in THRESHOLDS}


def metrics(stats, extra_gt, evaluator):
    result = {}
    for threshold in THRESHOLDS:
        entry = stats[threshold]
        # AirV2X's non-global-sort AP accumulates fp/tp lists in-place.
        stat_copy = {**entry, "tp": entry["tp"].copy(), "fp": entry["fp"].copy(),
                     "gt": entry["gt"] + extra_gt}
        if stat_copy["gt"] == 0 and stat_copy["tp"]:
            value = None
        else:
            value = float(evaluator.calculate_ap({threshold: stat_copy}, threshold, False)[0])
        result[f"ap{round(threshold * 100)}"] = value
    return result


def frame_identity(batch):
    path = Path(batch["ego"]["metadata_path_list"][0])
    for parent in path.parents:
        if re.fullmatch(r"timestamp_\d+", parent.name):
            return parent.parent.name, parent.name
    raise ValueError(f"Cannot identify timestamp_ folder in {path}")


def evaluate_loader(model, loader, device, criterion=None):
    from opencood.utils import eval_utils_opv2v as evaluator

    stats = new_stats()
    frames = set()
    scenes = defaultdict(int)
    closed_scenes = set()
    last_scene = None
    none_frames = empty_frames = skipped_gt = total_gt = 0
    model.eval()
    loss_sum = 0.0
    for batch in loader:
        scene, timestamp = frame_identity(batch)
        if (scene, timestamp) in frames:
            raise RuntimeError(f"Duplicate evaluation frame {scene}/{timestamp}")
        if scene != last_scene:
            if scene in closed_scenes:
                raise RuntimeError("Evaluation loader must preserve native scene order")
            closed_scenes.add(last_scene)
            last_scene = scene
        frames.add((scene, timestamp))
        scenes[scene] += 1
        batch, output, loss = forward_frame(model, loader.dataset, batch, device, criterion)
        processor = loader.dataset.post_processor
        boxes, scores = processor.post_process(batch, {"ego": output})
        gt, _, _ = processor.generate_gt_bbx_airv2x(batch)
        if loss is not None:
            loss_sum += loss
        total_gt += len(gt)
        if boxes is None:
            none_frames += 1
            empty_frames += 1
            skipped_gt += len(gt)
        elif len(boxes) != len(scores):
            raise RuntimeError("Detection and score counts differ")
        elif len(boxes) == 0:
            # An empty Tensor (as distinct from None) is counted by the official script.
            empty_frames += 1
            for entry in stats.values():
                entry["gt"] += len(gt)
        else:
            for threshold in THRESHOLDS:
                evaluator.caluclate_tp_fp(boxes, scores, gt, stats, threshold)

    if not frames or len(frames) != len(loader.dataset):
        raise RuntimeError(f"Evaluated {len(frames)} distinct frames for {len(loader.dataset)} samples")
    official_gt = stats[0.5]["gt"]
    if total_gt != official_gt + skipped_gt:
        raise RuntimeError("Evaluation GT accounting mismatch")
    return {**({"validation_loss": loss_sum / len(frames)} if criterion is not None else {}),
            "frames": len(frames), "scenes": dict(scenes), "total_gt": total_gt,
            "empty_prediction_frames": empty_frames, "official_skipped_frames": none_frames,
            "official_gt": official_gt, "official_skipped_gt": skipped_gt,
            "all_frames": metrics(stats, skipped_gt, evaluator),
            "official": metrics(stats, 0, evaluator)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", default="best_val.pth", help="Filename in the run directory")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--data", type=Path, help="Override the dataset root at evaluation time")
    args = parser.parse_args()

    from .model import AirV2XCMMFNetModel

    config = json.loads((args.run_dir / "config.json").read_text())
    weights = torch.load(args.run_dir / args.checkpoint, map_location="cpu")
    if weights["config_hash"] != fingerprint(config):
        raise ValueError("Checkpoint and run config do not match")
    if args.data:
        config["validate_dir"] = str(args.data / "val")
        config["test_dir"] = str(args.data / "test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AirV2XCMMFNetModel(config["model"]["args"], initialize_backbone=False)
    model.load_state_dict(weights["model"], strict=True)
    loader = make_eval_loader(config, args.split, args.workers)
    result = evaluate_loader(model.to(device), loader, device)
    result.update(epoch=weights["epoch"], split=args.split, checkpoint=args.checkpoint)
    output = args.run_dir / (args.split + "_" + Path(args.checkpoint).stem + ".json")
    atomic_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
