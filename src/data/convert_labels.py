"""Convert external label formats to binary PNG masks."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _draw_polygon_mask(
    shape: tuple[int, int],
    polygons: list[list[float]],
) -> np.ndarray:
    """Rasterize polygon annotations to a binary mask."""
    mask = np.zeros(shape, dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def polygon_json_to_masks(
    json_dir: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    target_class: str = "target",
) -> int:
    """
    Convert CVAT / LabelMe-style polygon JSON exports to PNG masks.

    Expected JSON structure (LabelMe):
        {"shapes": [{"label": "target", "points": [[x,y], ...]}, ...],
         "imagePath": "img.jpg", "imageHeight": H, "imageWidth": W}

    Returns number of masks written.
    """
    json_dir = Path(json_dir)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for json_path in sorted(json_dir.glob("*.json")):
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        h = data.get("imageHeight")
        w = data.get("imageWidth")
        if h is None or w is None:
            img_name = data.get("imagePath", json_path.stem + ".jpg")
            img = cv2.imread(str(images_dir / Path(img_name).name))
            if img is None:
                print(f"  [skip] cannot resolve size: {json_path.name}")
                continue
            h, w = img.shape[:2]

        polygons: list[list[float]] = []
        for shape in data.get("shapes", []):
            if shape.get("label", "").lower() == target_class.lower():
                flat = [coord for pt in shape["points"] for coord in pt]
                polygons.append(flat)

        mask = _draw_polygon_mask((h, w), polygons)
        stem = json_path.stem
        cv2.imwrite(str(output_dir / f"{stem}.png"), mask * 255)
        count += 1

    print(f"Converted {count} label files -> {output_dir}")
    return count


def coco_to_masks(
    coco_json: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    category_name: str = "target",
) -> int:
    """
    Convert COCO instance segmentation JSON (Roboflow/CVAT export) to PNG masks.

    Returns number of masks written.
    """
    coco_json = Path(coco_json)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(coco_json, encoding="utf-8") as f:
        coco = json.load(f)

    cat_id = None
    for cat in coco.get("categories", []):
        if cat["name"].lower() == category_name.lower():
            cat_id = cat["id"]
            break
    if cat_id is None:
        raise ValueError(f"Category '{category_name}' not found in COCO JSON")

    img_id_to_name = {img["id"]: img["file_name"] for img in coco["images"]}
    img_id_to_size = {
        img["id"]: (img["height"], img["width"]) for img in coco["images"]
    }

    anns_by_image: dict[int, list] = {}
    for ann in coco["annotations"]:
        if ann["category_id"] == cat_id:
            anns_by_image.setdefault(ann["image_id"], []).append(ann)

    count = 0
    for img_id, anns in anns_by_image.items():
        h, w = img_id_to_size[img_id]
        mask = np.zeros((h, w), dtype=np.uint8)
        for ann in anns:
            seg = ann.get("segmentation")
            if isinstance(seg, list):
                for poly in seg:
                    pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)

        stem = Path(img_id_to_name[img_id]).stem
        cv2.imwrite(str(output_dir / f"{stem}.png"), mask * 255)
        count += 1

    print(f"Converted {count} COCO masks -> {output_dir}")
    return count
