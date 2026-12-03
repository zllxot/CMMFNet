"""Supervised AirV2X training with recoverable epoch checkpoints."""

import argparse
import datetime
import json
import os
import secrets
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .evaluate import atomic_json, evaluate_loader, fingerprint, make_eval_loader, to_device


def load_config(protocol, data):
    path = Path(__file__).parent / "configs" / (protocol + ".json")
    config = json.loads(path.read_text())
    root = data.expanduser().resolve()
    for key, split in (("root_dir", "train"), ("validate_dir", "val"), ("test_dir", "test")):
        config[key] = str(root / split)
    return config


def save_checkpoint(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def record_validation(model, loader, device, run_dir, epoch, config_hash, criterion):
    result_file = run_dir / "val" / f"epoch_{epoch:03d}.json"
    if result_file.exists():
        row = json.loads(result_file.read_text())
        if row["config_hash"] != config_hash or row["epoch"] != epoch:
            raise RuntimeError("Validation cache does not match the run")
        return
    row = evaluate_loader(model, loader, device, criterion=criterion.eval())
    row.update(epoch=epoch, config_hash=config_hash)
    best = run_dir / "best_val.pth"
    # Commit the best model before its epoch's validation marker, so retry is safe.
    previous_score = max(
        (json.loads(p.read_text())["all_frames"]["ap50"]
         for p in sorted((run_dir / "val").glob("epoch_*.json"))), default=-1.0)
    score = row["all_frames"]["ap50"]
    if score is None:
        raise RuntimeError("No ground-truth objects found in validation set")
    if score > previous_score or not best.exists():
        save_checkpoint({"epoch": epoch, "config_hash": config_hash, "model": model.state_dict(),
                         "val_ap50": score}, best)
    atomic_json(result_file, row)
    print(f"val epoch={epoch} all-frame AP={row['all_frames']}", flush=True)


def train(args, lock_stack):
    from opencood.tools import train_utils
    from .dataset import AirV2XCMMFNet
    from .loss import AirV2XCMMFNetLoss
    from .model import AirV2XCMMFNetModel

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=4))
        lock_stack.callback(dist.destroy_process_group)
    config = load_config(args.protocol, args.data)
    config_hash = fingerprint(config)
    params = config["train_params"]
    epochs = params["epoches"]
    run_dir = args.run_dir
    if rank == 0:
        import fcntl

        run_dir.mkdir(parents=True, exist_ok=True)
        exclusive = lock_stack.enter_context((run_dir / ".train.lock").open("a"))
        fcntl.flock(exclusive, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta_file = run_dir / "run.json"
        meta = {"protocol": args.protocol, "config_hash": config_hash, "world_size": world,
                "effective_batch_size": world * params["batch_size"]}
        if meta_file.exists():
            if not args.resume:
                raise FileExistsError(f"Existing run {run_dir}, use --resume")
            if meta != json.loads(meta_file.read_text()) or config_hash != fingerprint(
                    json.loads((run_dir / "config.json").read_text())):
                raise ValueError("Run configuration, protocol, or GPU count changed on resume")
        else:
            if any(p.name not in (".train.lock", "config.json") for p in run_dir.iterdir()):
                raise FileExistsError(f"Unrecognized nonempty run directory {run_dir}")
            atomic_json(run_dir / "config.json", config)
            atomic_json(meta_file, meta)
        (run_dir / "val").mkdir(exist_ok=True)
    if world > 1:
        dist.barrier()

    dataset = AirV2XCMMFNet(config, visualize=False, train=True)
    sampler = None
    if world > 1:
        # All ranks need the same permutation to shard the dataset without overlap.
        shuffle_key = torch.tensor(secrets.randbits(32), device=device)
        dist.broadcast(shuffle_key, src=0)
        sampler = DistributedSampler(dataset, seed=shuffle_key.item())
    workers = params.get("worker_num", 3)
    loader = DataLoader(dataset, batch_size=params["batch_size"], sampler=sampler, shuffle=sampler is None,
                        num_workers=workers, pin_memory=False, collate_fn=dataset.collate_batch_train,
                        **({"prefetch_factor": 1} if workers else {}))
    val_loader = make_eval_loader(config, "val", workers) if rank == 0 else None
    resume_file = run_dir / "latest.pth"
    restoring = args.resume and resume_file.exists()
    # Rank zero initializes the backbone. DDP broadcasts all parameters at construction.
    module = AirV2XCMMFNetModel(config["model"]["args"],
                                initialize_backbone=rank == 0 and not restoring).to(device)
    model = (DistributedDataParallel(module, device_ids=[local], find_unused_parameters=True)
             if world > 1 else module)
    criterion = AirV2XCMMFNetLoss(config["loss"]["det"]["args"]).to(device)
    optimizer = train_utils.setup_optimizer(config, module)
    scheduler = train_utils.setup_lr_schedular(config, optimizer, n_iter_per_epoch=len(loader))
    per_step = config["lr_scheduler"]["core_method"] == "cosineannealwarm"
    completed = global_step = 0
    if restoring:
        state = torch.load(resume_file, map_location="cpu")
        if state["config_hash"] != config_hash or state["world_size"] != world:
            raise RuntimeError("Checkpoint does not match training specification")
        module.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        completed, global_step = state["epoch"], state["global_step"]
        del state
        if global_step != completed * len(loader):
            raise RuntimeError("Dataset/step count differs from checkpoint")
        if rank == 0:
            record_validation(module, val_loader, device, run_dir, completed, config_hash, criterion)
        if world > 1:
            dist.barrier()
    for epoch in range(completed + 1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch - 1)
        model.train()
        criterion.train()
        for index, batch in enumerate(loader, start=1):
            batch = to_device(batch["ego"], device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            loss = criterion(output, batch["label_dict"])
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss, rank={rank} epoch={epoch} step={index}")
            loss.backward()
            optimizer.step()
            global_step += 1
            if per_step:
                scheduler.step_update(global_step)
            if rank == 0:
                values = {key: float(value) for key, value in criterion.loss_dict.items()}
                print(f"train epoch={epoch} step={index}/{len(loader)} "
                      f"lr={optimizer.param_groups[0]['lr']:.7g} losses={values}", flush=True)
            del output, loss, batch
        if not per_step:
            scheduler.step()
        if rank == 0:
            weights = {"epoch": epoch, "model": module.state_dict(), "config_hash": config_hash}
            save_checkpoint(weights, run_dir / f"epoch_{epoch:03d}.pth")
            save_checkpoint({**weights, "global_step": global_step, "world_size": world,
                             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                            resume_file)
            record_validation(module, val_loader, device, run_dir, epoch, config_hash, criterion)
        if world > 1:
            dist.barrier()
    if rank == 0:
        atomic_json(run_dir / "training_complete.json", {"epochs": epochs,
                    "config_hash": config_hash, "global_step": global_step})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", default="B", choices=("A", "B"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    # torch.distributed.launch in older AirV2X environments injects this argument.
    parser.add_argument("--local_rank", "--local-rank", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.local_rank is not None:
        os.environ.setdefault("LOCAL_RANK", str(options.local_rank))
    with ExitStack() as stack:
        train(options, stack)
