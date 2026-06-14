"""Train / val / test split generation."""

from __future__ import annotations

import json
import random
from pathlib import Path


def create_splits(
    images_dir: str | Path,
    masks_dir: str | Path,
    output_dir: str | Path,
    ratios: tuple[float, float, float] = (0.70, 0.20, 0.10),
    seed: int = 42,
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png"),
) -> dict[str, list[str]]:
    """
    Split paired image/mask files into train, val, test lists.

    Writes split JSON files and returns {"train": [...], "val": [...], "test": [...]}.
    """
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    pairs: list[str] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in extensions:
            continue
        mask_path = masks_dir / f"{img_path.stem}.png"
        if mask_path.exists():
            pairs.append(img_path.stem)

    if not pairs:
        raise ValueError("No paired image/mask files found.")

    random.seed(seed)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * train_r)
    n_val = int(n * val_r)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train : n_train + n_val],
        "test": pairs[n_train + n_val :],
    }

    for split_name, stems in splits.items():
        out = output_dir / f"{split_name}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(stems, f, indent=2)
        print(f"  {split_name}: {len(stems)} samples -> {out.name}")

    summary = {
        "total": n,
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "ratios": list(ratios),
        "seed": seed,
    }
    with open(output_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return splits
