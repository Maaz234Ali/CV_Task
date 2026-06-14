# Assumptions & Limitations

## Assumptions

1. **Pinhole camera model** — valid for narrow-to-moderate FOV lenses after undistortion
2. **Fixed intrinsic parameters** — camera zoom/focus unchanged between calibration and all captures
3. **Rigid checkerboard** — printed board is flat; wrinkled paper introduces calibration error
4. **Coplanar measurement** — phone and credit card lie on the same plane relative to the camera
5. **Lambertian-ish surfaces** — specular phone screen may cause segmentation boundary drift
6. **Single object instance** — one phone per image during training and inference
7. **ID-1 credit card** — reference dimensions 85.60 × 53.98 mm (ISO/IEC 7810)

## Limitations

### Calibration

- Reprojection error typically 0.3–0.8 px for consumer webcams; higher with poor captures
- Does not model per-frame extrinsics for object images (static camera assumed)

### Segmentation

- ~75 images is small — expect IoU 0.75–0.90 with augmentation; more data improves robustness
- Model may fail on unseen backgrounds, extreme angles, or partial occlusion
- Screen-off vs screen-on appearance shift may require diverse training captures

### Measurement

- **Not depth-aware** — objects at different distances from the camera share the same scale only if coplanar
- Oriented bbox method measures **outer extent** of mask, not precise edge metrology
- Expected accuracy ±2–5 mm under good conditions; not suitable for sub-mm industrial QC without additional hardware (structured light, stereo)
- mAP metrics are IoU-threshold proxies for semantic segmentation, not identical to COCO instance mAP

### Scope

- Steps 1–2 only in this repository scaffold; Step 3+ (API deployment, production hardening) not included
- No real-time video pipeline — single-image batch inference
- Windows/Linux tested; macOS should work but webcam index may differ

## Future Improvements

- ChArUco board for partial-view calibration
- Depth camera or stereo pair for true metric 3D measurement
- Test-time augmentation and model ensembling
- Separate reference-object segmentation model or ArUco marker for automatic scale detection
