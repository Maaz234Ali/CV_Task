# Measurement Methodology

## Objective

Compute real-world **width** and **height** (mm) of the segmented smartphone from pixel coordinates.

## Reference Object

**ISO/IEC 7810 ID-1 credit card**

| Dimension | Standard (mm) |
|-----------|---------------|
| Width | 85.60 |
| Height | 53.98 |

The credit card is placed **coplanar** with the phone (same surface, same distance from camera).

## Derivation

### Step 1 — Oriented bounding boxes

For both reference and target binary masks, compute the minimum-area oriented rectangle:

```
(w_ref, h_ref) = oriented_bbox(reference_mask)
(w_tgt, h_tgt) = oriented_bbox(target_mask)
```

### Step 2 — Scale factors

```
scale_w = 85.60 / w_ref     (mm per pixel, from width)
scale_h = 53.98 / h_ref     (mm per pixel, from height)
scale   = (scale_w + scale_h) / 2
```

Averaging width- and height-derived scales reduces sensitivity to slight misalignment.

### Step 3 — Object dimensions

```
width_mm  = w_tgt × scale
height_mm = h_tgt × scale
```

## Implementation

See `src/measurement/measure.py` → `measure_from_mask()`.

## Accuracy Analysis

To validate, measure the phone with a digital caliper and compare:

```
error_mm = |predicted_mm - ground_truth_mm|
error_%  = error_mm / ground_truth_mm × 100
```

**Expected accuracy** (coplanar setup, good segmentation): ±2–5 mm (2–4% relative error).

### Error Sources

| Source | Impact |
|--------|--------|
| Segmentation boundary error | ±1–3 px → scales with object size |
| Reference not coplanar | Systematic scale bias |
| Camera angle (perspective) | Underestimates depth-separated objects |
| Credit card wear / not ID-1 | Reference dimension error |

### Recommended Protocol

1. Capture measurement image with phone + credit card on flat surface
2. Segment both objects (or provide reference mask manually)
3. Run `scripts/08_run_inference.py --reference-mask ref.png`
4. Compare output JSON `measurements_mm` against caliper ground truth
5. Report mean absolute error over ≥5 images

## Sample Output

```json
{
  "measurements_mm": {
    "width_mm": 158.3,
    "height_mm": 73.1,
    "scale_mm_per_px": 0.124,
    "width_px": 1276.4,
    "height_px": 589.2
  }
}
```
