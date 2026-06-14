#!/usr/bin/env python3
"""Convert labels and create train/val/test splits."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.convert_labels import coco_to_masks, polygon_json_to_masks
from src.data.split import create_splits
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset splits")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument(
        "--labels-format",
        choices=["coco", "polygon"],
        default="coco",
        help="Label export format from CVAT/Roboflow/LabelMe",
    )
    parser.add_argument("--labels-path", default="data/object/labels_raw/_annotations.coco.json")
    parser.add_argument("--category", default="Tablet")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = cfg["data"]
    masks_dir = data["masks_dir"]

    if args.labels_format == "coco":
        coco_to_masks(
            args.labels_path,
            data["images_dir"],
            masks_dir,
            category_name=args.category,
        )
    else:
        polygon_json_to_masks(
            args.labels_path,
            data["images_dir"],
            masks_dir,
            target_class=args.category,
        )

    create_splits(
        images_dir=data["images_dir"],
        masks_dir=masks_dir,
        output_dir=data["splits_dir"],
        ratios=tuple(data["split_ratios"]),
        seed=cfg["training"]["seed"],
    )


if __name__ == "__main__":
    main()
