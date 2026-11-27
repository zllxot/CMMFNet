"""Evaluate one CMMFNet checkpoint on an OPV2V split."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools.train_utils import create_model, to_device
from opencood.utils import eval_utils


SPLITS = {"validate": "validate_dir", "default": "test_dir", "culver_city": "culver_dir"}


@torch.no_grad()
def evaluate(model, dataset, loader, device, directory, criterion=None):
    model.eval()
    if criterion is not None:
        criterion.eval()
    stats = {iou: {"tp": [], "fp": [], "gt": 0, "score": []} for iou in (0.3, 0.5, 0.7)}
    loss_sum = 0.0
    if not len(dataset):
        raise ValueError("The evaluation split is empty.")
    for batch in tqdm(loader, desc="Evaluation"):
        batch = to_device(batch, device)
        output = model(batch["ego"])
        boxes, scores, targets = dataset.post_process(batch, {"ego": output})
        for iou in stats:
            eval_utils.caluclate_tp_fp(boxes, scores, targets, stats, iou)
        if criterion is not None:
            loss_sum += criterion(output, batch["ego"]["label_dict"]).item()
    directory.mkdir(parents=True, exist_ok=True)
    ap50, ap70 = eval_utils.eval_final_results(stats, directory, False)
    metrics = dict(frames=len(dataset), ap50=ap50, ap70=ap70, global_sort_detections=False)
    if criterion is not None:
        metrics["loss"] = loss_sum / len(dataset)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="default")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = load_yaml(args.config)
    config["validate_dir"] = config[SPLITS[args.split]]
    dataset = build_dataset(config, train=False)
    loader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_batch_test,
                        num_workers=args.workers, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["model"]["args"]["pretrained_camera"] = False
    model = create_model(config)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metrics = evaluate(model.to(device), dataset, loader, device, args.output_dir)
    metrics.update(split=args.split, checkpoint=args.checkpoint.name)
    result = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
