"""Lens distortion removal using calibrated parameters."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_camera_params(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load camera_matrix and dist_coeffs from .npz file."""
    data = np.load(path)
    return data["camera_matrix"], data["dist_coeffs"]


def undistort_image(
    image: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """Remove lens distortion from a single BGR image."""
    h, w = image.shape[:2]
    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, (w, h), alpha=0, newImgSize=(w, h)
    )
    return cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)


def undistort_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    calibration_file: str | Path,
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp"),
) -> int:
    """
    Batch-undistort all images in input_dir.

    Returns number of processed images.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    camera_matrix, dist_coeffs = load_camera_params(calibration_file)
    count = 0

    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() not in extensions:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        corrected = undistort_image(img, camera_matrix, dist_coeffs)
        out_path = output_dir / path.name
        cv2.imwrite(str(out_path), corrected)
        count += 1

    print(f"Undistorted {count} images -> {output_dir}")
    return count
