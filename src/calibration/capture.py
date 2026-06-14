"""Webcam / file-based image capture for calibration and dataset collection."""

from __future__ import annotations

import time
from pathlib import Path

import cv2


def capture_images(
    output_dir: str | Path,
    count: int,
    camera_index: int = 0,
    resolution: tuple[int, int] = (1280, 720),
    delay_seconds: float = 1.0,
    prefix: str = "img",
) -> list[Path]:
    """
    Capture images from a webcam and save to disk.

    Controls:
        SPACE  — save current frame
        q      — quit early

    Returns list of saved image paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])

    saved: list[Path] = []
    print(f"Capture {count} images → {output_dir}")
    print("SPACE = save | q = quit")

    while len(saved) < count:
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Failed to read frame from camera")

        display = frame.copy()
        cv2.putText(
            display,
            f"Saved: {len(saved)}/{count}  [SPACE=save  q=quit]",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Capture", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord(" "):
            path = output_dir / f"{prefix}_{len(saved):04d}.jpg"
            cv2.imwrite(str(path), frame)
            saved.append(path)
            print(f"  Saved {path.name}")
            time.sleep(delay_seconds)

    cap.release()
    cv2.destroyAllWindows()
    return saved
