#!/usr/bin/env python3
"""Evaluate trained model on test set."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.evaluate import evaluate_model, visualize_predictions
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument(
        "--checkpoint",
        default="outputs/models/best_model.pth",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    evaluate_model(cfg, args.checkpoint)
    visualize_predictions(
        cfg,
        args.checkpoint,
        output_dir="outputs/logs",
        max_images=6,
    )


if __name__ == "__main__":
    main()
