#!/usr/bin/env python3
"""Capture object dataset images."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.capture import capture_images
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture object images")
    parser.add_argument("--config", default="configs/calibration.yaml")
    parser.add_argument("--count", type=int, default=75)
    parser.add_argument("--output", default="data/object/raw")
    args = parser.parse_args()

    cfg = load_config(args.config)
    capture_images(
        output_dir=args.output,
        count=args.count,
        camera_index=cfg["capture"]["camera_index"],
        resolution=tuple(cfg["capture"]["resolution"]),
        delay_seconds=cfg["capture"]["delay_seconds"],
        prefix="object",
    )


if __name__ == "__main__":
    main()
