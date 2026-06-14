"""End-to-end inference: undistort → segment → annotate → measure."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50

from src.calibration.undistort import load_camera_params, undistort_image
from src.measurement.measure import measure_from_mask


def _load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    num_classes = config.get("model", {}).get("num_classes", 2)

    model = deeplabv3_resnet50(weights=None)
    model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device)
    model.eval()
    return model, config


def _preprocess(image: np.ndarray, size: tuple[int, int] = (512, 512)) -> torch.Tensor:
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size[1], size[0]))
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


@torch.no_grad()
def run_inference(
    image_path: str | Path,
    checkpoint_path: str | Path,
    calibration_file: str | Path,
    output_dir: str | Path,
    reference_mask_path: str | Path | None = None,
    reference_width_mm: float = 85.60,
    reference_height_mm: float = 53.98,
    image_size: tuple[int, int] = (512, 512),
) -> dict:
    """
    Run full inference pipeline on a single image.

    Steps:
        1. Load and undistort image
        2. Run segmentation model
        3. Resize mask to original resolution
        4. Optionally compute mm measurements using reference object mask
        5. Save annotated output

    Returns dict with paths and measurement results.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = cv2.imread(str(image_path))
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    camera_matrix, dist_coeffs = load_camera_params(calibration_file)
    undistorted = undistort_image(raw, camera_matrix, dist_coeffs)
    h, w = undistorted.shape[:2]

    model, config = _load_model(Path(checkpoint_path), device)
    size = tuple(config.get("data", {}).get("image_size", list(image_size)))
    tensor = _preprocess(undistorted, size).to(device)
    output = model(tensor)["out"]
    mask_small = output.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = undistorted.copy()
    color_mask = np.zeros_like(overlay)
    color_mask[mask == 1] = (0, 255, 0)
    annotated = cv2.addWeighted(overlay, 0.7, color_mask, 0.3, 0)

    contours, _ = cv2.findContours(
        (mask == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if contours:
        cv2.drawContours(annotated, contours, -1, (0, 255, 0), 2)

    result: dict = {
        "image": str(image_path),
        "undistorted_size": [w, h],
        "mask_pixels": int((mask == 1).sum()),
    }

    if reference_mask_path and Path(reference_mask_path).exists():
        ref_mask = cv2.imread(str(reference_mask_path), cv2.IMREAD_GRAYSCALE)
        ref_mask = cv2.resize(ref_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        ref_mask = (ref_mask > 127).astype(np.uint8)
        measurements = measure_from_mask(
            target_mask=(mask == 1).astype(np.uint8),
            reference_mask=ref_mask,
            reference_width_mm=reference_width_mm,
            reference_height_mm=reference_height_mm,
        )
        result["measurements_mm"] = measurements

        txt = (
            f"W: {measurements['width_mm']:.1f} mm  "
            f"H: {measurements['height_mm']:.1f} mm"
        )
        cv2.putText(
            annotated, txt, (10, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2,
        )

    stem = image_path.stem
    out_img = output_dir / f"{stem}_result.jpg"
    out_mask = output_dir / f"{stem}_mask.png"
    cv2.imwrite(str(out_img), annotated)
    cv2.imwrite(str(out_mask), mask * 255)

    result["output_image"] = str(out_img)
    result["output_mask"] = str(out_mask)

    with open(output_dir / f"{stem}_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Inference complete -> {out_img}")
    return result
