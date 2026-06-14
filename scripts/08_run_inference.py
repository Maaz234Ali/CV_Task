#!/usr/bin/env python3
"""Run inference: undistort → segment → annotate → measure."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.run_inference import run_inference
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference pipeline")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument(
        "--checkpoint",
        default="outputs/models/best_model.pth",
    )
    parser.add_argument("--output", default="outputs/inference")
    parser.add_argument(
        "--reference-mask",
        default=None,
        help="Optional reference object mask for mm measurement",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    meas = cfg.get("measurement", {})

    run_inference(
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        calibration_file=cfg["inference"]["calibration_file"],
        output_dir=args.output,
        reference_mask_path=args.reference_mask,
        reference_width_mm=meas.get("reference_width_mm", 85.60),
        reference_height_mm=meas.get("reference_height_mm", 53.98),
        image_size=tuple(cfg["data"]["image_size"]),
    )


if __name__ == "__main__":
    main()
