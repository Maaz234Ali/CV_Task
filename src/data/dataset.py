"""PyTorch dataset for semantic segmentation."""

from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


def _build_transforms(
    image_size: tuple[int, int],
    augment: bool,
    aug_config: dict | None = None,
) -> A.Compose:
    """Build Albumentations transform pipeline."""
    aug_config = aug_config or {}
    transforms: list = [A.Resize(image_size[0], image_size[1])]

    if augment:
        transforms.extend(
            [
                A.HorizontalFlip(p=aug_config.get("horizontal_flip", 0.5)),
                A.Rotate(
                    limit=aug_config.get("rotate_limit", 15),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=aug_config.get("brightness_limit", 0.2),
                    contrast_limit=aug_config.get("contrast_limit", 0.2),
                    p=0.5,
                ),
                A.GaussianBlur(p=aug_config.get("gaussian_blur", 0.1)),
            ]
        )

    transforms.extend(
        [
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms)


class SegmentationDataset(Dataset):
    """Load image/mask pairs listed in a split JSON file."""

    def __init__(
        self,
        split_file: str | Path,
        images_dir: str | Path,
        masks_dir: str | Path,
        image_size: tuple[int, int] = (512, 512),
        augment: bool = False,
        aug_config: dict | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = tuple(image_size)

        with open(split_file, encoding="utf-8") as f:
            self.stems: list[str] = json.load(f)

        self.transform = _build_transforms(self.image_size, augment, aug_config)

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.stems[idx]
        img = cv2.imread(str(self.images_dir / f"{stem}.jpg"))
        if img is None:
            for ext in (".jpeg", ".png", ".bmp"):
                candidate = self.images_dir / f"{stem}{ext}"
                if candidate.exists():
                    img = cv2.imread(str(candidate))
                    break
        if img is None:
            raise FileNotFoundError(f"Image not found for stem: {stem}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.masks_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found for stem: {stem}")
        mask = (mask > 127).astype(np.uint8)

        # Downscale before augmentations to avoid loading full 4K frames into memory.
        target_h, target_w = self.image_size
        if img.shape[0] != target_h or img.shape[1] != target_w:
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        transformed = self.transform(image=img, mask=mask)
        image_t = transformed["image"]
        mask_out = transformed["mask"]
        if isinstance(mask_out, torch.Tensor):
            mask_t = mask_out.long()
        else:
            mask_t = torch.from_numpy(mask_out).long()
        return image_t, mask_t
