# Project Overview

## What This System Does

This project implements an industrial-style computer vision pipeline that:

1. **Calibrates** a camera to recover intrinsic parameters and remove lens distortion
2. **Collects and labels** a custom dataset of a physical object (smartphone)
3. **Trains** a semantic segmentation model (DeepLabV3+ / ResNet-50)
4. **Infers** on new images with undistortion and mask overlay
5. **Measures** real-world width and height in millimetres using a calibrated reference object (credit card)

## Key Capabilities

| Capability | Implementation |
|------------|----------------|
| Intrinsic calibration | OpenCV checkerboard calibration |
| Undistortion | Batch and single-image `cv2.undistort` |
| Segmentation | DeepLabV3+ (torchvision), 2-class (background + target) |
| Evaluation | IoU, precision, recall, F1, mAP@0.5, mAP@0.5:0.95 |
| Metric measurement | Oriented bounding box + reference-object scale factor |

## Chosen Object

**Smartphone** — approximately 160 × 75 × 8 mm (model-dependent; measured with digital caliper before submission).

**Justification:**
- Readily available; no special procurement
- Rectangular geometry simplifies ground-truth measurement and mask QC
- Sufficient visual texture (screen, camera module, edges) for segmentation
- Credit card reference fits in the same frame for scale calibration

## Pipeline Stages

```
Capture → Calibrate → Undistort → Label → Split → Train → Evaluate → Infer → Measure
```

See [03_architecture.md](03_architecture.md) for the full data-flow diagram.
