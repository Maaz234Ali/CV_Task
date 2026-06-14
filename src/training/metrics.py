"""Segmentation evaluation metrics."""

from __future__ import annotations

import numpy as np


def compute_iou_per_class(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 2,
) -> dict[int, float]:
    """Compute IoU for each class."""
    ious: dict[int, float] = {}
    for c in range(num_classes):
        pred_c = pred == c
        target_c = target == c
        intersection = np.logical_and(pred_c, target_c).sum()
        union = np.logical_or(pred_c, target_c).sum()
        ious[c] = float(intersection / union) if union > 0 else 0.0
    return ious


def compute_segmentation_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 2,
    foreground_class: int = 1,
) -> dict[str, float]:
    """
    Compute precision, recall, F1, IoU, and mean IoU for foreground class.

    pred, target: 2D integer arrays of class indices.
    """
    fg_pred = pred == foreground_class
    fg_target = target == foreground_class

    tp = np.logical_and(fg_pred, fg_target).sum()
    fp = np.logical_and(fg_pred, ~fg_target).sum()
    fn = np.logical_and(~fg_pred, fg_target).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    ious = compute_iou_per_class(pred, target, num_classes)
    mean_iou = float(np.mean(list(ious.values())))

    return {
        "iou_foreground": ious[foreground_class],
        "mean_iou": mean_iou,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def approximate_map(
    iou_scores: list[float],
    thresholds: list[float] | None = None,
) -> dict[str, float]:
    """
    Approximate mAP from per-image IoU scores at multiple thresholds.

    For semantic segmentation this is an IoU-threshold AP proxy (not COCO mAP).
    """
    thresholds = thresholds or [0.5 + 0.05 * i for i in range(10)]
    aps = []
    for t in thresholds:
        tp = sum(1 for s in iou_scores if s >= t)
        aps.append(tp / len(iou_scores) if iou_scores else 0.0)

    map_50 = aps[0] if aps else 0.0
    map_50_95 = float(np.mean(aps)) if aps else 0.0
    return {"mAP@0.5": map_50, "mAP@0.5:0.95": map_50_95}
