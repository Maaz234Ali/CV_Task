# System / Pipeline Architecture

## End-to-End Data Flow

```mermaid
flowchart LR
    subgraph Step1["Step 1 — Calibration & Data"]
        A[Webcam Capture] --> B[Checkerboard Images]
        B --> C[Intrinsic Calibration]
        C --> D[camera_params.npz]
        A2[Object Capture] --> E[Raw Object Images]
        E --> F[Undistort]
        D --> F
        F --> G[Undistorted Images]
        G --> H[CVAT / LabelMe Labelling]
        H --> I[PNG Masks]
        I --> J[Train/Val/Test Split]
    end

    subgraph Step2["Step 2 — Training & Inference"]
        J --> K[DeepLabV3+ Training]
        K --> L[best_model.pth]
        G --> M[Inference Pipeline]
        D --> M
        L --> M
        M --> N[Segmentation Mask]
        N --> O[Metric Measurement]
        R[Reference Mask] --> O
        O --> P[Width & Height mm]
    end
```

## Module Map

```
src/
├── calibration/
│   capture.py      → Webcam image acquisition
│   calibrate.py    → OpenCV calibrateCamera + report
│   undistort.py    → Lens correction (single + batch)
├── data/
│   convert_labels.py → COCO / polygon → PNG masks
│   split.py        → 70/20/10 stratified split
│   dataset.py      → PyTorch Dataset + Albumentations
├── training/
│   train.py        → DeepLabV3+ training loop
│   evaluate.py     → Test metrics + visualisation
│   metrics.py      → IoU, F1, mAP proxies
├── inference/
│   run_inference.py → Undistort → infer → annotate
└── measurement/
    measure.py      → Pixel → mm via reference object
```

## Data Directories

| Path | Contents |
|------|----------|
| `data/calibration/raw/` | Checkerboard images (20+) |
| `data/object/raw/` | Raw object captures (70+) |
| `data/object/undistorted/` | Distortion-corrected images |
| `data/object/labels/` | Binary PNG masks |
| `data/object/splits/` | train.json, val.json, test.json |
| `outputs/calibration/` | camera_params.npz, JSON results |
| `outputs/models/` | best_model.pth |
| `outputs/logs/` | Loss curves, test metrics |
| `outputs/inference/` | Annotated results |

## Processing Invariants

1. **Same camera** for calibration and all object captures
2. **Undistort before labelling** — masks must align with undistorted pixels
3. **Reference coplanar** with target during measurement images
4. **No data leakage** — splits are file-level, seed-controlled (seed=42)
