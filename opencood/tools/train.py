"""Train CMMFNet on OPV2V using one GPU or torch.distributed.run."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import secrets

import torch
import torch.distributed as dist
from tensorboardX import SummaryWriter
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml, save_yaml
from opencood.tools.inference import evaluate
from opencood.tools.train_utils import create_loss, create_model, to_device


def save_checkpoint(state, path):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def train(args, rank, world, device):
    run = args.output_dir
    if rank == 0 and not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    config = load_yaml(run / "config.yaml" if args.resume else args.hypes_yaml)
    if rank == 0 and not args.resume:
        save_yaml(config, run / "config.yaml")
    params = config["train_params"]
    dataset = build_dataset(config, train=True)
    sampler = None
    if world > 1:
        # All ranks shard the same freshly shuffled sequence.
        shuffle_key = torch.tensor(secrets.randbits(32), device=device)
        dist.broadcast(shuffle_key, src=0)
        sampler = DistributedSampler(dataset, seed=shuffle_key.item())
    loader = DataLoader(dataset, batch_size=params["batch_size"], sampler=sampler,
                        shuffle=sampler is None, drop_last=True, num_workers=args.workers,
                        collate_fn=dataset.collate_batch_train)
    if not len(loader):
        raise ValueError("The training split must contain at least one full batch per rank.")
    if rank == 0:
        val_set = build_dataset(config, train=False)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.workers,
                                collate_fn=val_set.collate_batch_test)

    if args.resume:
        config["model"]["args"]["pretrained_camera"] = False
    module = create_model(config).to(device)
    model = (DistributedDataParallel(module, device_ids=[device.index], find_unused_parameters=True)
             if world > 1 else module)
    criterion = create_loss(config).to(device)
    opt = config["optimizer"]
    optimizer = getattr(torch.optim, opt["core_method"])(module.parameters(), lr=opt["lr"], **opt["args"])
    schedule = config["lr_scheduler"]
    if schedule["core_method"] != "multistep":
        raise ValueError("Expected a multistep learning-rate schedule.")
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, schedule["step_size"], schedule["gamma"])
    completed = 0
    if args.resume:
        state = torch.load(run / "latest.pth", map_location="cpu")
        module.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        completed = state["epoch"]
        del state
    writer = SummaryWriter(str(run)) if rank == 0 else None
    try:
        for epoch in range(completed + 1, params["epoches"] + 1):
            if sampler is not None:
                sampler.set_epoch(epoch - 1)
            model.train()
            criterion.train()
            with tqdm(total=len(loader), disable=rank != 0) as bar:
                for step, batch in enumerate(loader):
                    ego = to_device(batch["ego"], device)
                    optimizer.zero_grad(set_to_none=True)
                    output = model(ego)
                    loss = criterion(output, ego["label_dict"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite training loss in epoch {epoch}, step {step}")
                    loss.backward()
                    optimizer.step()
                    if writer:
                        criterion.logging(epoch - 1, step, len(loader), writer, pbar=bar)
                        bar.update()
            scheduler.step()
            if rank == 0:
                if epoch % params["eval_freq"] == 0 or epoch == params["epoches"]:
                    metrics = evaluate(module, val_set, val_loader, device, run / "val" / str(epoch), criterion)
                    for key in ("loss", "ap50", "ap70"):
                        writer.add_scalar("validation/" + key, metrics[key], epoch)
                    save_yaml(metrics, run / "val" / str(epoch) / "metrics.yaml")
                if epoch % params["save_freq"] == 0 or epoch == params["epoches"]:
                    save_checkpoint(module.state_dict(), run / f"net_epoch{epoch}.pth")
                save_checkpoint(dict(epoch=epoch, model=module.state_dict(), optimizer=optimizer.state_dict(),
                                     scheduler=scheduler.state_dict()), run / "latest.pth")
            if world > 1:
                dist.barrier()
    finally:
        if writer:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypes_yaml", type=Path, default=Path("opencood/hypes_yaml/cmmfnet_opv2v.yaml"))
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="Continue from latest.pth in --output_dir")
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        if device.type != "cuda":
            raise RuntimeError("Distributed training requires CUDA.")
        dist.init_process_group("nccl", timeout=timedelta(hours=4))
    try:
        train(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
