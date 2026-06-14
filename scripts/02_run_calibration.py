#!/usr/bin/env python3
"""Run calibration; fall back to approximate intrinsics if checkerboard fails."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.calibrate import (
    run_calibration,
    run_fallback_calibration,
    save_calibration_report,
)
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run camera calibration")
    parser.add_argument("--config", default="configs/calibration.yaml")
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Use approximate intrinsics if checkerboard calibration fails",
    )
    parser.add_argument(
        "--fallback-only",
        action="store_true",
        help="Skip checkerboard detection; use approximate intrinsics immediately",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cb = cfg["checkerboard"]
    cal = cfg["calibration"]

    if args.fallback_only:
        result = run_fallback_calibration(
            image_dir=cfg["paths"]["raw_images"],
            output_dir=cfg["paths"]["output_dir"],
            pattern_size=tuple(cb["inner_corners"]),
            square_size_mm=cb["square_size_mm"],
        )
    else:
        try:
            result = run_calibration(
            image_dir=cfg["paths"]["raw_images"],
            pattern_size=tuple(cb["inner_corners"]),
            square_size_mm=cb["square_size_mm"],
            output_dir=cfg["paths"]["output_dir"],
            subpix_window=cal["subpix_window_size"],
            subpix_max_iter=cal["subpix_criteria_max_iter"],
            subpix_epsilon=cal["subpix_criteria_epsilon"],
            min_images=cal["min_images"],
        )
        except (ValueError, RuntimeError) as exc:
            if not args.fallback:
                raise SystemExit(
                    f"Calibration failed: {exc}\n"
                    "Re-run with --fallback to use approximate intrinsics, or "
                    "recapture checkerboard images with a clean print."
                ) from exc
            print(f"Checkerboard calibration failed: {exc}")
            result = run_fallback_calibration(
                image_dir=cfg["paths"]["raw_images"],
                output_dir=cfg["paths"]["output_dir"],
                pattern_size=tuple(cb["inner_corners"]),
                square_size_mm=cb["square_size_mm"],
            )

    save_calibration_report(
        result,
        output_path="docs/04_calibration_report.md",
        image_dir=cfg["paths"]["raw_images"],
    )
    print("Calibration report updated -> docs/04_calibration_report.md")


if __name__ == "__main__":
    main()
