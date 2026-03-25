"""Real-time CPU Virtual Try-On — main webcam loop.

Pipeline per frame:
    webcam → pose estimation → Kalman smoothing → TPS warp →
    lighting adaptation → alpha blend → display

Controls:
    q       quit
    n / p   next / previous garment
    s       save screenshot to current directory
"""

from __future__ import annotations

import glob
import os
import sys
import time

import cv2
import numpy as np

from . import config
from .blender import blend
from .evaluator import FPSTracker
from .kalman_smoother import PoseSmoother
from .lighting_adapter import adapt_lighting
from .pose_estimator import PoseEstimator
from .tps_warper import tps_warp


def _load_garment_paths() -> list[str]:
    """Return sorted list of garment image paths from the assets folder."""
    patterns = ("*.png", "*.jpg", "*.jpeg")
    paths: list[str] = []
    for pat in patterns:
        paths.extend(glob.glob(os.path.join(config.ASSETS_DIR, pat)))
    paths.sort()
    if not paths:
        print(f"[ERROR] No garment images found in {config.ASSETS_DIR}")
        sys.exit(1)
    return paths


def run() -> None:
    """Entry point — opens the webcam and runs the try-on loop."""
    garment_paths = _load_garment_paths()
    garment_idx = 0
    garment = cv2.imread(garment_paths[garment_idx])
    print(f"Loaded garment: {os.path.basename(garment_paths[garment_idx])}")

    cap = cv2.VideoCapture(config.WEBCAM_ID)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        sys.exit(1)

    pose_est = PoseEstimator()
    smoother = PoseSmoother()
    fps_tracker = FPSTracker()

    print("Virtual Try-On running.  Keys: q=quit  n/p=next/prev garment  s=screenshot")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)  # mirror for natural interaction

            landmarks = pose_est.estimate(frame)
            if landmarks is not None:
                smooth_lm = smoother.smooth(landmarks)
                try:
                    warped, mask = tps_warp(garment, smooth_lm, frame.shape)
                    warped = adapt_lighting(frame, warped, smooth_lm, mask)
                    frame = blend(frame, warped, mask)
                except Exception:
                    pass  # skip frame on warp failure

            fps_tracker.tick()
            fps_text = f"FPS: {fps_tracker.fps():.1f}"
            cv2.putText(
                frame, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )

            garment_name = os.path.basename(garment_paths[garment_idx])
            cv2.putText(
                frame, garment_name, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            cv2.imshow("Virtual Try-On", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("n"):
                garment_idx = (garment_idx + 1) % len(garment_paths)
                garment = cv2.imread(garment_paths[garment_idx])
                smoother = PoseSmoother()  # reset filters on garment change
                print(f"Garment → {os.path.basename(garment_paths[garment_idx])}")
            elif key == ord("p"):
                garment_idx = (garment_idx - 1) % len(garment_paths)
                garment = cv2.imread(garment_paths[garment_idx])
                smoother = PoseSmoother()
                print(f"Garment → {os.path.basename(garment_paths[garment_idx])}")
            elif key == ord("s"):
                fname = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(fname, frame)
                print(f"Saved {fname}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_est.close()


if __name__ == "__main__":
    run()
