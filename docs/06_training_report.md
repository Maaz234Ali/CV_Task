# Model Training Report

## Architecture Selection

**DeepLabV3+ with ResNet-50 backbone** (torchvision)

| Criterion | Rationale |
|-----------|-----------|
| Not YOLO / Roboflow | Assessment requirement — custom training pipeline |
| ASPP module | Multi-scale context for objects at varying distances |
| Pretrained on COCO | Strong transfer learning for limited custom data (105 images) |
| Mature ecosystem | Stable API, well-documented, reproducible |

Alternatives considered: U-Net (lighter but less pretrained support in torchvision), Mask R-CNN (instance segmentation — overkill for single-class semantic task).

## Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Architecture | `deeplabv3_resnet50` |
| Num classes | 2 |
| Pretrained | ImageNet + COCO weights |
| Image size | 256 × 256 |
| Epochs | 5 |
| Batch size | 2 |
| Learning rate | 1×10⁻⁴ |
| Optimizer | Adam (weight decay 1×10⁻⁴) |
| Scheduler | Cosine annealing |
| Loss | CrossEntropyLoss (+ 0.4× aux loss) |
| Seed | 42 |
| Device | CPU (Windows) |

> Image size and epoch count were reduced for CPU training time. Full-resolution 4K images are downscaled in the dataset loader before augmentation to avoid memory issues.

## Augmentation

| Transform | Probability / Limit |
|-----------|---------------------|
| Horizontal flip | 0.5 |
| Rotation | ±15° |
| Brightness / contrast | ±0.2 |
| Gaussian blur | 0.1 |

## Training Results (Validation)

| Epoch | Train loss | Val loss | Val IoU | Val F1 |
|-------|------------|----------|---------|--------|
| 1 | 0.539 | 0.248 | 0.459 | 0.526 |
| 2 | 0.356 | 0.132 | **0.628** | 0.683 |
| 3 | 0.261 | 0.146 | 0.594 | 0.653 |
| 4 | 0.303 | 0.142 | 0.619 | 0.672 |
| 5 | 0.241 | 0.127 | 0.611 | 0.664 |

Best checkpoint: epoch 2 (val IoU **0.629**).

## Metrics (Test Set)

| Metric | Value |
|--------|-------|
| IoU (foreground) | 0.497 |
| Mean IoU | 0.713 |
| Precision | 0.534 |
| Recall | 0.673 |
| F1 | 0.580 |
| mAP@0.5 | 0.636 |
| mAP@0.5:0.95 | 0.327 |

## Artifacts

| File | Description |
|------|-------------|
| `outputs/models/best_model.pth` | Best checkpoint (highest val IoU) |
| `outputs/logs/training_history.json` | Per-epoch loss and metrics |
| `outputs/logs/loss_curves.png` | Train/val loss and IoU curves |
| `outputs/logs/test_metrics.json` | Held-out test evaluation |
| `outputs/logs/test_predictions.png` | Visual predictions on test set |

## Reproducibility

```bash
python scripts/06_train_model.py --config configs/training.yaml
python scripts/07_evaluate_model.py --checkpoint outputs/models/best_model.pth
```

All hyperparameters are version-controlled in `configs/training.yaml`.
