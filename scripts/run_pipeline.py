#!/usr/bin/env python3
"""Run the full CV pipeline after data is in place."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(script: str, *extra: str) -> None:
    cmd = [PY, str(ROOT / "scripts" / script), *extra]
    print("\n>>", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    run("02_run_calibration.py", "--fallback-only")
    run("00_check_dataset.py")
    run("04_undistort_dataset.py")
    run("05_prepare_dataset.py")
    run("06_train_model.py")
    run("07_evaluate_model.py")
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
