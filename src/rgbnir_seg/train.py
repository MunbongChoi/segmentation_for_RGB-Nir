from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rgbnir_seg.config import load_config
from rgbnir_seg.data import SpaceNetInstanceDataset, build_dataset_config
from rgbnir_seg.models import build_model
from rgbnir_seg.utils import collate_detection_batch, ensure_dir, get_device, move_target_to_device
from rgbnir_seg.utils import seed_everything


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    amp: bool,
    log_interval: int,
    epoch: int,
) -> float:
    model.train()
    running_loss = 0.0
    progress = tqdm(loader, desc=f"epoch {epoch} train", leave=False)
    for step, (images, targets) in enumerate(progress, start=1):
        images = [image.to(device) for image in images]
        targets = [move_target_to_device(target, device) for target in targets]

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(loss.detach().cpu())
        running_loss += loss_value
        if step % log_interval == 0:
            progress.set_postfix(loss=f"{running_loss / step:.4f}")
    return running_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
) -> float:
    was_training = model.training
    model.train()
    running_loss = 0.0
    for images, targets in tqdm(loader, desc="validation loss", leave=False):
        images = [image.to(device) for image in images]
        targets = [move_target_to_device(target, device) for target in targets]
        with torch.autocast(device_type=device.type, enabled=amp):
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
        running_loss += float(loss.detach().cpu())
    model.train(was_training)
    return running_loss / max(len(loader), 1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    config: dict,
    val_loss: float | None,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config,
            "val_loss": val_loss,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(int(config.get("seed", 42)))
    device = get_device(str(config.get("device", "auto")))
    output_dir = ensure_dir(config.get("output_dir", "runs/default"))
    ensure_dir(output_dir / "checkpoints")

    train_dataset = SpaceNetInstanceDataset(
        build_dataset_config(config, config["data"].get("train_split", "train"))
    )
    val_dataset = SpaceNetInstanceDataset(
        build_dataset_config(config, config["data"].get("val_split", "val"))
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["data"].get("batch_size", 2)),
        shuffle=True,
        num_workers=int(config["data"].get("num_workers", 4)),
        collate_fn=collate_detection_batch,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["data"].get("batch_size", 2)),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 4)),
        collate_fn=collate_detection_batch,
        pin_memory=device.type == "cuda",
    )

    model = build_model(config).to(device)
    train_cfg = config["train"]
    optimizer = torch.optim.SGD(
        [param for param in model.parameters() if param.requires_grad],
        lr=float(train_cfg.get("lr", 0.005)),
        momentum=float(train_cfg.get("momentum", 0.9)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0005)),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(train_cfg.get("step_size", 8)),
        gamma=float(train_cfg.get("gamma", 0.1)),
    )
    amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    history = []
    best_val_loss = float("inf")
    epochs = int(train_cfg.get("epochs", 20))
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler,
            amp,
            int(train_cfg.get("log_interval", 20)),
            epoch,
        )
        val_loss = evaluate_loss(model, val_loader, device, amp)
        scheduler.step()

        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(row)
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        save_interval = int(train_cfg.get("save_interval", 1))
        if epoch % save_interval == 0:
            save_checkpoint(
                output_dir / "checkpoints" / f"epoch_{epoch:03d}.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                config,
                val_loss,
            )
        save_checkpoint(
            output_dir / "checkpoints" / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            config,
            val_loss,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                output_dir / "checkpoints" / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                config,
                val_loss,
            )
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")


if __name__ == "__main__":
    main()
