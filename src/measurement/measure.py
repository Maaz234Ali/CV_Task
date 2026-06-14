"""Real-world metric measurement from segmented masks."""

from __future__ import annotations

import cv2
import numpy as np


def _oriented_bbox_dimensions(mask: np.ndarray) -> tuple[float, float]:
    """
    Compute width and height of the minimum-area oriented bounding box.

    Returns (width_px, height_px) where width >= height.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0

    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    w, h = rect[1]
    if w < h:
        w, h = h, w
    return float(w), float(h)


def measure_from_mask(
    target_mask: np.ndarray,
    reference_mask: np.ndarray,
    reference_width_mm: float,
    reference_height_mm: float,
) -> dict[str, float]:
    """
    Convert pixel dimensions to millimetres using a reference object in the same image.

    Derivation:
        scale_w = reference_width_mm / reference_width_px
        scale_h = reference_height_mm / reference_height_px
        scale   = (scale_w + scale_h) / 2   # average for robustness

        object_width_mm  = object_width_px  * scale
        object_height_mm = object_height_px * scale

    Assumes target and reference lie approximately in the same plane (same depth).
    """
    ref_w_px, ref_h_px = _oriented_bbox_dimensions(reference_mask.astype(np.uint8))
    tgt_w_px, tgt_h_px = _oriented_bbox_dimensions(target_mask.astype(np.uint8))

    if ref_w_px <= 0 or ref_h_px <= 0:
        raise ValueError("Reference mask has zero area — cannot compute scale.")

    scale_w = reference_width_mm / ref_w_px
    scale_h = reference_height_mm / ref_h_px
    scale = (scale_w + scale_h) / 2.0

    return {
        "width_mm": tgt_w_px * scale,
        "height_mm": tgt_h_px * scale,
        "width_px": tgt_w_px,
        "height_px": tgt_h_px,
        "reference_width_px": ref_w_px,
        "reference_height_px": ref_h_px,
        "scale_mm_per_px": scale,
        "scale_from_width": scale_w,
        "scale_from_height": scale_h,
    }


def measure_axis_aligned(
    target_mask: np.ndarray,
    mm_per_px: float,
) -> dict[str, float]:
    """Measure using a pre-computed uniform scale factor."""
    ys, xs = np.where(target_mask > 0)
    if len(xs) == 0:
        return {"width_mm": 0.0, "height_mm": 0.0}
    w_px = xs.max() - xs.min() + 1
    h_px = ys.max() - ys.min() + 1
    return {
        "width_mm": w_px * mm_per_px,
        "height_mm": h_px * mm_per_px,
        "width_px": float(w_px),
        "height_px": float(h_px),
    }
