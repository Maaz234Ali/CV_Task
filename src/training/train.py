"""DeepLabV3+ training loop."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)
from tqdm import tqdm

from src.data.dataset import SegmentationDataset
from src.training.metrics import compute_segmentation_metrics


def _build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None
    model = deeplabv3_resnet50(weights=weights)
    model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs["out"], masks)
        if "aux" in outputs:
            loss = loss + 0.4 * criterion(outputs["aux"], masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def _val_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    metric_sums = {"iou_foreground": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    n = 0

    for images, masks in tqdm(loader, desc="val", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        output = model(images)["out"]
        loss = criterion(output, masks)
        total_loss += loss.item() * images.size(0)

        preds = output.argmax(dim=1).cpu().numpy()
        targets = masks.cpu().numpy()
        for pred, target in zip(preds, targets):
            m = compute_segmentation_metrics(pred, target)
            for k in metric_sums:
                metric_sums[k] += m[k]
            n += 1

    avg_loss = total_loss / len(loader.dataset)
    avg_metrics = {k: v / n for k, v in metric_sums.items()} if n else metric_sums
    return avg_loss, avg_metrics


def train_model(config: dict) -> Path:
    """
    Train DeepLabV3-ResNet50 segmentation model.

    Returns path to best checkpoint.
    """
    torch.manual_seed(config["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_cfg = config["data"]
    train_cfg = config["training"]
    output_dir = Path(config["paths"]["output_dir"])
    logs_dir = Path(config["paths"]["logs_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SegmentationDataset(
        split_file=Path(data_cfg["splits_dir"]) / "train.json",
        images_dir=data_cfg["images_dir"],
        masks_dir=data_cfg["masks_dir"],
        image_size=tuple(data_cfg["image_size"]),
        augment=True,
        aug_config=config.get("augmentation", {}),
    )
    val_ds = SegmentationDataset(
        split_file=Path(data_cfg["splits_dir"]) / "val.json",
        images_dir=data_cfg["images_dir"],
        masks_dir=data_cfg["masks_dir"],
        image_size=tuple(data_cfg["image_size"]),
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 2),
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 2),
    )

    num_classes = config["model"]["num_classes"]
    model = _build_model(num_classes, config["model"].get("pretrained", True))
    model = model.to(device)
    if device.type == "cpu":
        torch.set_num_threads(2)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])

    history = {"train_loss": [], "val_loss": [], "val_iou": [], "val_f1": []}
    best_iou = 0.0
    best_path = output_dir / "best_model.pth"
    patience = train_cfg.get("early_stopping_patience", 10)
    stale = 0

    for epoch in range(1, train_cfg["epochs"] + 1):
        print(f"\nEpoch {epoch}/{train_cfg['epochs']}")
        train_loss = _train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_metrics = _val_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_metrics["iou_foreground"])
        history["val_f1"].append(val_metrics["f1"])

        print(
            f"  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"IoU={val_metrics['iou_foreground']:.4f}  F1={val_metrics['f1']:.4f}"
        )

        if val_metrics["iou_foreground"] > best_iou:
            best_iou = val_metrics["iou_foreground"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "config": config,
                },
                best_path,
            )
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    with open(logs_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    _plot_loss_curves(history, logs_dir / "loss_curves.png")
    print(f"\nBest model saved -> {best_path}  (val IoU={best_iou:.4f})")
    return best_path


def _plot_loss_curves(history: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training / Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["val_iou"], label="val IoU")
    axes[1].plot(history["val_f1"], label="val F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Metrics")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
