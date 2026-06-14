# API / Module Documentation

## Scripts

### `scripts/01_capture_calibration.py`

Capture checkerboard images from webcam.

```
python scripts/01_capture_calibration.py [--config CONFIG] [--count N]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--config` | `configs/calibration.yaml` | Calibration config |
| `--count` | 25 | Number of images to capture |

Controls: **SPACE** = save frame, **q** = quit.

---

### `scripts/02_run_calibration.py`

Run intrinsic calibration and update calibration report.

```
python scripts/02_run_calibration.py [--config CONFIG]
```

**Output:** `outputs/calibration/camera_params.npz`, `calibration_results.json`, updates `docs/04_calibration_report.md`

---

### `scripts/03_capture_object_images.py`

```
python scripts/03_capture_object_images.py [--count 75] [--output DIR]
```

---

### `scripts/04_undistort_dataset.py`

```
python scripts/04_undistort_dataset.py [--input DIR] [--output DIR] [--calibration NPZ]
```

---

### `scripts/05_prepare_dataset.py`

Convert labels and create splits.

```
python scripts/05_prepare_dataset.py [--labels-format polygon|coco] [--labels-path DIR]
```

---

### `scripts/06_train_model.py`

```
python scripts/06_train_model.py [--config configs/training.yaml]
```

---

### `scripts/07_evaluate_model.py`

```
python scripts/07_evaluate_model.py [--checkpoint outputs/models/best_model.pth]
```

---

### `scripts/08_run_inference.py`

```
python scripts/08_run_inference.py IMAGE [--checkpoint PATH] [--reference-mask PATH] [--output DIR]
```

## Python API

### `src.calibration.calibrate.run_calibration`

```python
result = run_calibration(
    image_dir="data/calibration/raw",
    pattern_size=(9, 6),
    square_size_mm=25.0,
    output_dir="outputs/calibration",
    min_images=20,
)
# result["camera_matrix"], result["reprojection_error_px"]
```

### `src.calibration.undistort.undistort_image`

```python
corrected = undistort_image(bgr_image, camera_matrix, dist_coeffs)
```

### `src.measurement.measure.measure_from_mask`

```python
measurements = measure_from_mask(
    target_mask=phone_mask,       # binary uint8
    reference_mask=card_mask,
    reference_width_mm=85.60,
    reference_height_mm=53.98,
)
# {"width_mm": 158.3, "height_mm": 73.1, "scale_mm_per_px": 0.124, ...}
```

### `src.inference.run_inference.run_inference`

```python
result = run_inference(
    image_path="data/object/undistorted/object_0001.jpg",
    checkpoint_path="outputs/models/best_model.pth",
    calibration_file="outputs/calibration/camera_params.npz",
    output_dir="outputs/inference",
    reference_mask_path="ref_mask.png",  # optional
)
```

**Sample output:**

```json
{
  "image": "data/object/undistorted/object_0001.jpg",
  "undistorted_size": [1280, 720],
  "mask_pixels": 98432,
  "measurements_mm": {
    "width_mm": 158.3,
    "height_mm": 73.1
  },
  "output_image": "outputs/inference/object_0001_result.jpg"
}
```

### `src.training.train.train_model`

```python
from src.utils import load_config
cfg = load_config("configs/training.yaml")
best_path = train_model(cfg)
```

### `src.data.split.create_splits`

```python
splits = create_splits(
    images_dir="data/object/undistorted",
    masks_dir="data/object/labels",
    output_dir="data/object/splits",
    ratios=(0.70, 0.20, 0.10),
    seed=42,
)
```
