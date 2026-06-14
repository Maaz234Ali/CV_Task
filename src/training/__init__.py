"""Model training and evaluation."""

from .evaluate import evaluate_model, visualize_predictions
from .metrics import compute_segmentation_metrics, compute_iou_per_class
from .train import train_model

__all__ = [
    "train_model",
    "evaluate_model",
    "visualize_predictions",
    "compute_segmentation_metrics",
    "compute_iou_per_class",
]
