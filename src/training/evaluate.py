"""Model evaluation on held-out test set."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models.segmentation import deeplabv3_resnet50
from tqdm import tqdm

from src.data.dataset import SegmentationDataset
from src.training.metrics import approximate_map, compute_segmentation_metrics


def _load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    num_classes = config.get("model", {}).get("num_classes", 2)

    model = deeplabv3_resnet50(weights=None)
    model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_model(config: dict, checkpoint_path: str | Path) -> dict:
    """Evaluate model on test split and save metrics JSON."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(checkpoint_path)
    model = _load_model(checkpoint_path, device)

    data_cfg = config["data"]
    test_ds = SegmentationDataset(
        split_file=Path(data_cfg["splits_dir"]) / "test.json",
        images_dir=data_cfg["images_dir"],
        masks_dir=data_cfg["masks_dir"],
        image_size=tuple(data_cfg["image_size"]),
        augment=False,
    )
    loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    all_metrics: list[dict] = []
    iou_scores: list[float] = []

    for images, masks in tqdm(loader, desc="test"):
        images = images.to(device)
        output = model(images)["out"]
        preds = output.argmax(dim=1).cpu().numpy()
        targets = masks.numpy()
        for pred, target in zip(preds, targets):
            m = compute_segmentation_metrics(pred, target)
            all_metrics.append(m)
            iou_scores.append(m["iou_foreground"])

    avg = {
        k: float(np.mean([m[k] for m in all_metrics]))
        for k in all_metrics[0]
    }
    avg.update(approximate_map(iou_scores))

    output_dir = Path(config["paths"]["logs_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "test_metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(avg, f, indent=2)

    print("Test metrics:")
    for k, v in avg.items():
        print(f"  {k}: {v:.4f}")
    print(f"Saved -> {report_path}")
    return avg


@torch.no_grad()
def visualize_predictions(
    config: dict,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    max_images: int = 12,
) -> None:
    """Save side-by-side visualizations on test images."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(Path(checkpoint_path), device)

    data_cfg = config["data"]
    test_ds = SegmentationDataset(
        split_file=Path(data_cfg["splits_dir"]) / "test.json",
        images_dir=data_cfg["images_dir"],
        masks_dir=data_cfg["masks_dir"],
        image_size=tuple(data_cfg["image_size"]),
        augment=False,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n = min(max_images, len(test_ds))
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = np.array([axes])

    for i in range(n):
        image_t, mask_t = test_ds[i]
        pred = model(image_t.unsqueeze(0).to(device))["out"]
        pred_mask = pred.argmax(dim=1).squeeze().cpu().numpy()
        gt = mask_t.numpy()

        img_display = image_t.permute(1, 2, 0).numpy()
        img_display = img_display * np.array([0.229, 0.224, 0.225]) + np.array(
            [0.485, 0.456, 0.406]
        )
        img_display = np.clip(img_display, 0, 1)

        axes[i, 0].imshow(img_display)
        axes[i, 0].set_title("Input")
        axes[i, 1].imshow(gt, cmap="gray")
        axes[i, 1].set_title("Ground Truth")
        axes[i, 2].imshow(pred_mask, cmap="gray")
        axes[i, 2].set_title("Prediction")
        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    out_path = output_dir / "test_predictions.png"
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Predictions saved -> {out_path}")
