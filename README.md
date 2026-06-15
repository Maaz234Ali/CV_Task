# XIS CV Assessment — Segmentation & Metric Measurement Pipeline

End-to-end computer vision pipeline for the XIS AI/CV technical assessment (Steps 1–2).

## Target Object

**Tablet** — segmentation target for the XIS CV assessment. Real-world width and height (mm) measured with a caliper for validation.

**Reference object:** ISO/IEC 7810 ID-1 credit card — **85.60 × 53.98 mm** (placed coplanar with the tablet in measurement images).

## Quick Start

```bash
# 1. Create environment
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Capture 20+ checkerboard images, then calibrate
python scripts/01_capture_calibration.py --count 25
python scripts/02_run_calibration.py

# 3. Capture 70+ object images, undistort, label (CVAT/Roboflow), prepare splits
python scripts/03_capture_object_images.py --count 75
# OR paste tablet photos into data/object/raw/ (105 files, names must match COCO JSON)
python scripts/00_check_dataset.py
python scripts/04_undistort_dataset.py
python scripts/05_prepare_dataset.py

# 4. Train & evaluate (DeepLabV3+ ResNet-50)
python scripts/06_train_model.py
python scripts/07_evaluate_model.py

# 5. Inference on new image
python scripts/08_run_inference.py path/to/image.jpg --reference-mask path/to/ref_mask.png
```

## Project Structure

```
CV_Task/
├── configs/           # YAML configuration
├── docs/              # Mandatory technical documentation
├── scripts/           # CLI entry points (numbered pipeline steps)
├── src/
│   ├── calibration/   # Capture, calibrate, undistort
│   ├── data/          # Dataset, splits, label conversion
│   ├── training/      # DeepLabV3+ train/eval/metrics
│   ├── inference/     # End-to-end inference
│   └── measurement/   # Pixel → mm conversion
├── data/              # Raw & processed data (not committed)
└── outputs/           # Models, logs, calibration params
```

## Model Choice

**DeepLabV3+ with ResNet-50 backbone** (torchvision) — atrous spatial pyramid pooling for multi-scale context, strong baseline for semantic segmentation, fully open-source training (not YOLO / Roboflow hosted models).

## Documentation

Full mandatory documentation is in [`docs/`](docs/):

| Document | Description |
|----------|-------------|
| [01_project_overview.md](docs/01_project_overview.md) | System capabilities |
| [02_setup_installation.md](docs/02_setup_installation.md) | Environment setup |
| [03_architecture.md](docs/03_architecture.md) | Pipeline architecture |
| [04_calibration_report.md](docs/04_calibration_report.md) | Camera calibration (fill after running) |
| [05_dataset_description.md](docs/05_dataset_description.md) | Dataset card |
| [06_training_report.md](docs/06_training_report.md) | Model training report |
| [07_measurement_methodology.md](docs/07_measurement_methodology.md) | Pixel-to-mm derivation |
| [08_api_documentation.md](docs/08_api_documentation.md) | Module & script reference |
| [09_design_decisions.md](docs/09_design_decisions.md) | Rationale & trade-offs |
| [10_assumptions_limitations.md](docs/10_assumptions_limitations.md) | Assumptions |

## Checkerboard

Use a **9×6 inner-corner** checkerboard (10×7 squares), **25 mm** square size. Print on rigid flat surface; capture from varied angles with good coverage of the image frame.

## Labelling

Export polygon annotations from **Roboflow** or **CVAT** with class name `Tablet`. Place COCO JSON in `data/object/labels_raw/` and run `scripts/05_prepare_dataset.py`.

## Data & Model Weights

This repository includes **code, configs, documentation, COCO labels, splits, and training metrics**. The following are **not** committed (too large):

| Item | Location | How to obtain |
|------|----------|---------------|
| Tablet images (105) | `data/object/raw/` | Capture or paste locally, then run `04_undistort_dataset.py` |
| Trained weights | `outputs/models/best_model.pth` | Run `python scripts/06_train_model.py` after preparing data |

## License

Assessment submission — XIS AI/CV Department.
