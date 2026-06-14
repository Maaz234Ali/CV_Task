#!/usr/bin/env python3
"""Undistort all raw object images using calibrated parameters."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.undistort import undistort_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Undistort object dataset")
    parser.add_argument("--input", default="data/object/raw")
    parser.add_argument("--output", default="data/object/undistorted")
    parser.add_argument(
        "--calibration",
        default="outputs/calibration/camera_params.npz",
    )
    args = parser.parse_args()

    undistort_directory(args.input, args.output, args.calibration)


if __name__ == "__main__":
    main()
