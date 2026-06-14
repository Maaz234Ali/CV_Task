#!/usr/bin/env python3
"""Check COCO dataset vs local image files; optionally copy from a source folder."""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and import tablet dataset images")
    parser.add_argument(
        "--coco",
        default="data/object/labels_raw/_annotations.coco.json",
    )
    parser.add_argument("--images-dir", default="data/object/raw")
    parser.add_argument(
        "--import-from",
        default=None,
        help="Copy matching images from this folder into images-dir",
    )
    args = parser.parse_args()

    with open(args.coco, encoding="utf-8") as f:
        coco = json.load(f)

    required = {img["file_name"] for img in coco["images"]}
    images_dir = Path(args.images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    present = set()
    for name in required:
        p = images_dir / name
        if p.exists():
            present.add(name)
        elif (images_dir / name.replace(" ", "_")).exists():
            present.add(name)

    missing = sorted(required - present)
    print(f"COCO images required : {len(required)}")
    print(f"Present in {images_dir} : {len(present)}")
    print(f"Missing              : {len(missing)}")

    if args.import_from:
        src = Path(args.import_from)
        copied = 0
        for name in missing:
            candidates = [
                src / name,
                src / name.replace(" ", "_"),
            ]
            for c in candidates:
                if c.exists():
                    shutil.copy2(c, images_dir / name)
                    copied += 1
                    break
        print(f"Copied {copied} images → {images_dir}")
        missing = [n for n in missing if not (images_dir / n).exists()]

    if missing[:5]:
        print("\nFirst missing files:")
        for name in missing[:5]:
            print(f"  {name}")
    if missing:
        raise SystemExit(
            f"\nAdd {len(missing)} tablet images to {images_dir} "
            "(filenames must match COCO JSON)."
        )
    print("\nDataset images OK.")


if __name__ == "__main__":
    main()
