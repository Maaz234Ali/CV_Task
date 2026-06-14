# Setup & Installation Guide

## Requirements

- Python 3.10+
- Webcam or USB camera (same device used for calibration and data collection)
- Printed checkerboard: 9×6 inner corners, 25 mm squares
- GPU recommended for training (CPU fallback supported)

## Installation

```bash
cd CV_Task
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## Verify Installation

```python
import cv2, torch, torchvision
print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
```

## Hardware Setup

1. **Fix camera settings** — disable auto-focus if possible; keep focal length constant across all captures
2. **Mount checkerboard** on a flat rigid board
3. **Lighting** — diffuse, even illumination; avoid specular glare on phone screen
4. **Reference placement** — credit card flat on the same surface as the phone, fully visible

## Configuration

| File | Purpose |
|------|---------|
| `configs/calibration.yaml` | Checkerboard size, capture settings |
| `configs/training.yaml` | Model, hyperparameters, splits, measurement |

## Running the Pipeline

Execute scripts in order (see [README.md](../README.md)):

```bash
python scripts/01_capture_calibration.py --count 25
python scripts/02_run_calibration.py
python scripts/03_capture_object_images.py --count 75
python scripts/04_undistort_dataset.py
# Label in CVAT → export to data/object/labels_raw/
python scripts/05_prepare_dataset.py
python scripts/06_train_model.py
python scripts/07_evaluate_model.py
python scripts/08_run_inference.py data/object/undistorted/object_0001.jpg
```

## Docker (Optional)

No Docker image is required. For reproducible deployment:

```dockerfile
FROM python:3.11-slim
RUN apt-get update && apt-get install -y libgl1-mesa-glx libglib2.0-0
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "scripts/06_train_model.py"]
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not detected | Change `capture.camera_index` in `calibration.yaml` |
| Corners not found | Ensure full checkerboard visible; increase contrast |
| CUDA OOM | Reduce `batch_size` in `training.yaml` |
| Poor segmentation | Add more labelled data; check mask alignment after undistortion |
