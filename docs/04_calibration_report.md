# Camera Calibration Report

## Method

**Approximate fallback calibration** — checkerboard corner detection failed on most images (print quality). Focal length estimated from image width assuming ~63.0° horizontal FOV; distortion set to zero.

> Checkerboard corners could not be detected on enough images. Approximate intrinsics used (zero distortion, FOV-based focal length).

## Calibration Images

- Source directory: `data/calibration/raw`
- Total images: 34
- Images used (corners detected): 0

## Intrinsic Matrix (K)

```
fx = 3328.9774   0      cx = 2040.0000
0      fy = 3328.9774   cy = 1536.0000
0      0      1
```

| Parameter | Value |
|-----------|-------|
| fx | 3328.9774 |
| fy | 3328.9774 |
| cx | 2040.0000 |
| cy | 1536.0000 |

## Distortion Coefficients

k1=0.000000, k2=0.000000, p1=0.000000, p2=0.000000, k3=0.000000

## Quality Metrics

- Mean reprojection error: **0.0000 px**
- Image resolution: 4080×3072
- Checkerboard inner corners: [6, 8]
- Square size: 20.0 mm
