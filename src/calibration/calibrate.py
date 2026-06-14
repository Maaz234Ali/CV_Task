"""Intrinsic camera calibration using checkerboard pattern."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _find_checkerboard_corners(
    image_paths: list[Path],
    pattern_size: tuple[int, int],
    subpix_window: int,
    subpix_max_iter: int,
    subpix_epsilon: float,
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int]]:
    """Detect checkerboard corners across calibration images."""
    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        subpix_max_iter,
        subpix_epsilon,
    )

    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

    valid_paths: list[Path] = []
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

        found = False
        corners = None
        detect_patterns = [(cols, rows)]
        if cols != rows:
            detect_patterns.append((rows, cols))

        preprocessed = [
            enhanced,
            cv2.GaussianBlur(enhanced, (5, 5), 0),
        ]
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        preprocessed.append(otsu)

        for det_gray in preprocessed:
            for det_cols, det_rows in detect_patterns:
                for scale in (0.25, 0.5):
                    scaled = det_gray
                    if scale != 1.0:
                        scaled = cv2.resize(
                            det_gray,
                            (
                                int(det_gray.shape[1] * scale),
                                int(det_gray.shape[0] * scale),
                            ),
                        )
                    found, corners = cv2.findChessboardCornersSB(
                        scaled, (det_cols, det_rows)
                    )
                    if not found:
                        flags = (
                            cv2.CALIB_CB_ADAPTIVE_THRESH
                            + cv2.CALIB_CB_NORMALIZE_IMAGE
                            + cv2.CALIB_CB_FAST_CHECK
                        )
                        found, corners = cv2.findChessboardCorners(
                            scaled, (det_cols, det_rows), flags
                        )
                    if found:
                        if scale != 1.0:
                            corners = corners / scale
                        if (det_cols, det_rows) != (cols, rows):
                            corners = corners.reshape(det_rows, det_cols, 1, 2).transpose(
                                1, 0, 2, 3
                            ).reshape(-1, 1, 2)
                        break
                if found:
                    break
            if found:
                break

        if not found or corners is None:
            print(f"  [skip] corners not found: {path.name}")
            continue

        corners = cv2.cornerSubPix(
            enhanced,
            corners,
            (subpix_window, subpix_window),
            (-1, -1),
            criteria,
        )
        obj_points.append(objp)
        img_points.append(corners)
        img_size = (gray.shape[1], gray.shape[0])
        valid_paths.append(path)
        print(f"  [ok]   {path.name}")

    if img_size is None:
        raise RuntimeError("No valid calibration images with detectable checkerboard.")

    return obj_points, img_points, img_size


def run_calibration(
    image_dir: str | Path,
    pattern_size: tuple[int, int],
    square_size_mm: float,
    output_dir: str | Path,
    subpix_window: int = 11,
    subpix_max_iter: int = 30,
    subpix_epsilon: float = 0.001,
    min_images: int = 20,
) -> dict[str, Any]:
    """
    Run OpenCV pinhole camera calibration.

    Returns dict with camera_matrix, dist_coeffs, reprojection_error, etc.
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in extensions
    )
    if len(image_paths) < min_images:
        raise ValueError(
            f"Need at least {min_images} calibration images, found {len(image_paths)}"
        )

    print(f"Calibrating from {len(image_paths)} images …")
    obj_points, img_points, img_size = _find_checkerboard_corners(
        image_paths,
        pattern_size,
        subpix_window,
        subpix_max_iter,
        subpix_epsilon,
    )

    if len(obj_points) < min_images:
        raise ValueError(
            f"Only {len(obj_points)} images with valid corners "
            f"(minimum {min_images} required)."
        )

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    total_error = 0.0
    total_points = 0
    for i in range(len(obj_points)):
        projected, _ = cv2.projectPoints(
            obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        error = cv2.norm(img_points[i], projected, cv2.NORM_L2) / len(projected)
        total_error += error * len(projected)
        total_points += len(projected)
    mean_reprojection_error = total_error / total_points

    np.savez(
        output_dir / "camera_params.npz",
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_error=mean_reprojection_error,
        image_size=np.array(img_size),
        pattern_size=np.array(pattern_size),
        square_size_mm=square_size_mm,
    )

    result = {
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.flatten().tolist(),
        "reprojection_error_px": float(mean_reprojection_error),
        "image_size": list(img_size),
        "pattern_size": list(pattern_size),
        "square_size_mm": square_size_mm,
        "num_images_used": len(obj_points),
        "num_images_total": len(image_paths),
    }

    with open(output_dir / "calibration_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Reprojection error: {mean_reprojection_error:.4f} px")
    print(f"Saved -> {output_dir / 'camera_params.npz'}")
    return result


def run_fallback_calibration(
    image_dir: str | Path,
    output_dir: str | Path,
    pattern_size: tuple[int, int] = (6, 8),
    square_size_mm: float = 20.0,
    fov_deg: float = 63.0,
) -> dict[str, Any]:
    """
    Approximate intrinsics when checkerboard corner detection fails.

    Uses pinhole model with zero distortion and focal length estimated from
    image width and a typical smartphone horizontal FOV (~63°).
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in extensions
    )
    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    sample = cv2.imread(str(image_paths[0]))
    if sample is None:
        raise ValueError(f"Cannot read sample image: {image_paths[0]}")
    height, width = sample.shape[:2]

    focal_px = width / (2.0 * np.tan(np.radians(fov_deg / 2.0)))
    camera_matrix = np.array(
        [
            [focal_px, 0.0, width / 2.0],
            [0.0, focal_px, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((1, 5), dtype=np.float64)

    np.savez(
        output_dir / "camera_params.npz",
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_error=np.array(0.0),
        image_size=np.array([width, height]),
        pattern_size=np.array(pattern_size),
        square_size_mm=square_size_mm,
        fallback=np.array(True),
    )

    result = {
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.flatten().tolist(),
        "reprojection_error_px": 0.0,
        "image_size": [width, height],
        "pattern_size": list(pattern_size),
        "square_size_mm": square_size_mm,
        "num_images_used": 0,
        "num_images_total": len(image_paths),
        "fallback": True,
        "fov_deg": fov_deg,
        "note": (
            "Checkerboard corners could not be detected on enough images. "
            "Approximate intrinsics used (zero distortion, FOV-based focal length)."
        ),
    }

    with open(output_dir / "calibration_results.json", "w", encoding="utf-8") as out:
        json.dump(result, out, indent=2)

    print("WARNING: Using approximate fallback calibration (checkerboard detection failed).")
    print(f"  Image size: {width}x{height}, fov={fov_deg} deg, fx=fy={focal_px:.1f}")
    print(f"Saved -> {output_dir / 'camera_params.npz'}")
    return result


def save_calibration_report(
    calibration_result: dict[str, Any],
    output_path: str | Path,
    image_dir: str | Path | None = None,
) -> None:
    """Write a human-readable calibration report (Markdown)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    K = calibration_result["camera_matrix"]
    dist = calibration_result["dist_coeffs"]
    is_fallback = calibration_result.get("fallback", False)

    method_text = (
        "**Approximate fallback calibration** — checkerboard corner detection failed on "
        "most images (print quality). Focal length estimated from image width assuming "
        f"~{calibration_result.get('fov_deg', 63)}° horizontal FOV; distortion set to zero."
        if is_fallback
        else "Pinhole camera model calibrated with OpenCV `calibrateCamera` using a "
        "planar checkerboard pattern. Corner sub-pixel refinement via "
        "`cornerSubPix` (window=11, max_iter=30, epsilon=0.001)."
    )

    lines = [
        "# Camera Calibration Report",
        "",
        "## Method",
        "",
        method_text,
        "",
    ]
    if is_fallback and calibration_result.get("note"):
        lines.extend([f"> {calibration_result['note']}", ""])
    lines.extend([
        "## Calibration Images",
        "",
    ])
    if image_dir:
        n = len(list(Path(image_dir).glob("*.*")))
        lines.append(f"- Source directory: `{image_dir}`")
        lines.append(f"- Total images: {n}")
    lines.extend(
        [
            f"- Images used (corners detected): {calibration_result['num_images_used']}",
            "",
            "## Intrinsic Matrix (K)",
            "",
            "```",
            f"fx = {K[0][0]:.4f}   0      cx = {K[0][2]:.4f}",
            f"0      fy = {K[1][1]:.4f}   cy = {K[1][2]:.4f}",
            f"0      0      1",
            "```",
            "",
            "| Parameter | Value |",
            "|-----------|-------|",
            f"| fx | {K[0][0]:.4f} |",
            f"| fy | {K[1][1]:.4f} |",
            f"| cx | {K[0][2]:.4f} |",
            f"| cy | {K[1][2]:.4f} |",
            "",
            "## Distortion Coefficients",
            "",
            f"k1={dist[0]:.6f}, k2={dist[1]:.6f}, p1={dist[2]:.6f}, "
            f"p2={dist[3]:.6f}, k3={dist[4]:.6f}",
            "",
            "## Quality Metrics",
            "",
            f"- Mean reprojection error: **{calibration_result['reprojection_error_px']:.4f} px**",
            f"- Image resolution: {calibration_result['image_size'][0]}×{calibration_result['image_size'][1]}",
            f"- Checkerboard inner corners: {calibration_result['pattern_size']}",
            f"- Square size: {calibration_result['square_size_mm']} mm",
            "",
        ]
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
