#!/usr/bin/env python3
"""Train DeepLabV3+ segmentation model."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.train import train_model
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train segmentation model")
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_model(cfg)


if __name__ == "__main__":
    main()
