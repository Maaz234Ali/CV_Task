# Design Decisions

## 1. Object Choice: Smartphone + Credit Card Reference

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Smartphone as target | Available, rectangular, measurable | Dimensions vary by model — must caliper your device |
| Credit card as reference | ISO standard dimensions, always available | Must be coplanar with target; worn cards introduce error |

## 2. Checkerboard Calibration (not ChArUco)

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Classical checkerboard | Simple to print; OpenCV mature support | Requires full board visibility per frame |
| 9×6 inner corners | Standard size; good corner density | Must match printed pattern exactly |

ChArUco would improve partial-view detection but adds marker generation complexity — checkerboard is sufficient for 20+ varied images.

## 3. Model: DeepLabV3+ ResNet-50

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Semantic segmentation | Single object class; simpler than instance seg | Cannot separate multiple phones in one image |
| torchvision implementation | No custom repo dependency | Less flexible than MMsegmentation config system |
| Pretrained COCO weights | Strong feature extractor for small datasets | Domain gap if object very unlike COCO classes |

## 4. Oriented BBox for Measurement

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| `minAreaRect` on mask contours | Handles rotated objects | Sensitive to mask noise at corners |
| Average of width/height scale | Robust to slight card rotation | Assumes square pixels (valid after calibration) |

Axis-aligned bounding boxes would over-estimate rotated objects.

## 5. Undistort Before Labelling

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Label undistorted images | Pixel–mask alignment guaranteed | Label tool must use undistorted exports |

Labelling raw distorted images then undistorting masks would require remapping — error-prone.

## 6. Split Strategy

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Random 70/20/10 split | Assessment requirement | No stratification by scene — acceptable at N≈75 |
| Fixed seed (42) | Reproducibility | Same split every run |

## 7. Config-Driven Pipeline

All hyperparameters in YAML — separates code from experiment config, supports incremental git commits per pipeline stage.
