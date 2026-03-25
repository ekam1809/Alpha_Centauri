"""Real-time CPU Virtual Try-On — main webcam loop.

Pipeline per frame:
    webcam → downscale → pose estimation → Kalman smoothing → TPS warp →
    lighting adaptation → alpha blend → upscale → display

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
from .tps_warper import tps_warp, DEBUG_INFO

PROC_W = config.FRAME_WIDTH
PROC_H = config.FRAME_HEIGHT

_GCP_LABELS = ["neck", "L-collar", "R-collar", "L-shldr", "R-shldr", "L-slv", "R-slv", "L-hip", "R-hip", "hem"]


def _draw_debug_overlay(frame: np.ndarray) -> None:
    """Draw bbox, control points, scale info onto *frame* in-place."""
    if not DEBUG_INFO:
        return

    # ── Bounding boxes ────────────────────────────────────────────────
    # Raw landmark bbox (cyan)
    rx0, ry0, rx1, ry1 = (int(v) for v in DEBUG_INFO["raw_bbox"])
    cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), (255, 255, 0), 1)

    # Padded + AR-corrected bbox (yellow)
    px0, py0, px1, py1 = (int(v) for v in DEBUG_INFO["padded_bbox"])
    cv2.rectangle(frame, (px0, py0), (px1, py1), (0, 220, 255), 2)

    # ── Raw landmarks (shoulders=blue, hips=magenta) ──────────────────
    lm = DEBUG_INFO.get("landmarks", {})
    for key, colour in [
        ("left_shoulder",  (255, 80,  80)),
        ("right_shoulder", (255, 80,  80)),
        ("left_hip",       (255,  80, 255)),
        ("right_hip",      (255,  80, 255)),
    ]:
        if key in lm:
            cx, cy = int(lm[key][0]), int(lm[key][1])
            cv2.circle(frame, (cx, cy), 5, colour, -1)

    # ── GCP src positions in affine/frame space (green circles) ───────
    for i, (sx, sy) in enumerate(DEBUG_INFO.get("src_pts", [])):
        cx, cy = int(sx), int(sy)
        cv2.circle(frame, (cx, cy), 5, (0, 200, 0), 2)
        label = _GCP_LABELS[i] if i < len(_GCP_LABELS) else str(i)
        cv2.putText(frame, f"S:{label}", (cx + 6, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 0), 1)

    # ── TPS dst positions on body (red X markers) ─────────────────────
    for i, (dx, dy) in enumerate(DEBUG_INFO.get("dst_pts", [])):
        cx, cy = int(dx), int(dy)
        cv2.drawMarker(frame, (cx, cy), (0, 0, 220),
                       cv2.MARKER_CROSS, 12, 2)
        label = _GCP_LABELS[i] if i < len(_GCP_LABELS) else str(i)
        cv2.putText(frame, f"D:{label}", (cx + 6, cy + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 220), 1)

    # ── Arrows: src → dst residual (shows TPS correction direction) ───
    for src, dst in zip(DEBUG_INFO.get("src_pts", []),
                        DEBUG_INFO.get("dst_pts", [])):
        sx, sy = int(src[0]), int(src[1])
        dx, dy = int(dst[0]), int(dst[1])
        cv2.arrowedLine(frame, (sx, sy), (dx, dy), (200, 200, 0), 1,
                        tipLength=0.3)

    # ── Text panel (top-left) ─────────────────────────────────────────
    sx_v = DEBUG_INFO.get("scale_x", 0)
    sy_v = DEBUG_INFO.get("scale_y", 0)
    nbh  = DEBUG_INFO.get("natural_bh", 0)
    gw_v = DEBUG_INFO.get("gw", 0)
    gh_v = DEBUG_INFO.get("gh", 0)
    raw_w = rx1 - rx0
    raw_h = ry1 - ry0
    pad_w = px1 - px0
    pad_h = py1 - py0
    xpand_x = pad_w / raw_w if raw_w else 0
    xpand_y = pad_h / raw_h if raw_h else 0
    g_ar = gh_v / gw_v if gw_v else 0
    b_ar = pad_h / pad_w if pad_w else 0
    lines = [
        "[DEBUG]",
        f"garment:  {gw_v}x{gh_v} AR={g_ar:.2f}",
        f"raw_bbox: {raw_w}x{raw_h}",
        f"pad_bbox: {pad_w}x{pad_h} AR={b_ar:.2f}",
        f"expand:   {xpand_x:.2f}x  {xpand_y:.2f}y",
        f"scale:    {sx_v:.3f}x  {sy_v:.3f}y",
        f"AR ratio: {sx_v/sy_v:.2f}x" if sy_v else "AR ratio: n/a",
        f"nat_bh:   {int(nbh)}px",
        "cyan=raw  yel=AR-bbox",
        "grn=src  red=dst",
    ]
    ybase = 95
    for line in lines:
        cv2.putText(frame, line, (10, ybase),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1,
                    cv2.LINE_AA)
        ybase += 17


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


def _load_garment(path: str) -> np.ndarray:
    """Load a garment image and flip it horizontally.

    The webcam feed is mirrored (``cv2.flip(frame, 1)``), so the garment
    must also be flipped to appear correctly.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load garment: {path}")
    return cv2.flip(img, 1)


def run() -> None:
    """Entry point — opens the webcam and runs the try-on loop."""
    garment_paths = _load_garment_paths()
    garment_idx = 0
    garment = _load_garment(garment_paths[garment_idx])
    print(f"Loaded garment: {os.path.basename(garment_paths[garment_idx])}")

    cap = cv2.VideoCapture(config.WEBCAM_ID)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        sys.exit(1)

    pose_est = PoseEstimator()
    smoother = PoseSmoother()
    fps_tracker = FPSTracker()

    debug_overlay = config.DEBUG_OVERLAY
    _dbg_frame = 0
    print("Virtual Try-On running.  Keys: q=quit  n/p=next/prev garment  s=screenshot  d=debug")

    try:
        while True:
            ret, frame_full = cap.read()
            if not ret:
                break
            frame_full = cv2.flip(frame_full, 1)

            # Downscale for processing
            frame = cv2.resize(frame_full, (PROC_W, PROC_H))

            landmarks = pose_est.estimate(frame)
            if landmarks is not None:
                smooth_lm = smoother.smooth(landmarks)
                try:
                    warped, mask = tps_warp(garment, smooth_lm, frame.shape)
                    warped = adapt_lighting(frame, warped, smooth_lm, mask)
                    frame = blend(frame, warped, mask)
                except Exception as e:
                    print(f"[WARN] warp failed: {e}")

            if debug_overlay:
                _draw_debug_overlay(frame)
                _dbg_frame += 1
                if _dbg_frame % 60 == 0 and DEBUG_INFO:
                    rb = DEBUG_INFO.get("raw_bbox", (0,0,0,0))
                    pb = DEBUG_INFO.get("padded_bbox", (0,0,0,0))
                    rw, rh = rb[2]-rb[0], rb[3]-rb[1]
                    pw, ph = pb[2]-pb[0], pb[3]-pb[1]
                    gw_d = DEBUG_INFO.get("gw", 0)
                    gh_d = DEBUG_INFO.get("gh", 0)
                    sx_d = DEBUG_INFO.get("scale_x", 0)
                    sy_d = DEBUG_INFO.get("scale_y", 0)
                    ar_r = sx_d/sy_d if sy_d else 0
                    print(
                        f"[DBG] raw={rw}x{rh} | "
                        f"bbox={pw}x{ph} AR={ph/pw if pw else 0:.2f} | "
                        f"expand={pw/rw if rw else 0:.2f}x {ph/rh if rh else 0:.2f}y | "
                        f"garment={gw_d}x{gh_d} AR={gh_d/gw_d if gw_d else 0:.2f} | "
                        f"scale={sx_d:.3f}x {sy_d:.3f}y | AR_ratio={ar_r:.2f}"
                    )

            fps_tracker.tick()
            cv2.putText(
                frame, f"FPS: {fps_tracker.fps():.1f}", (10, 30),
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
                garment = _load_garment(garment_paths[garment_idx])
                smoother = PoseSmoother()
                print(f"Garment -> {os.path.basename(garment_paths[garment_idx])}")
            elif key == ord("p"):
                garment_idx = (garment_idx - 1) % len(garment_paths)
                garment = _load_garment(garment_paths[garment_idx])
                smoother = PoseSmoother()
                print(f"Garment -> {os.path.basename(garment_paths[garment_idx])}")
            elif key == ord("s"):
                fname = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(fname, frame)
                print(f"Saved {fname}")
            elif key == ord("d"):
                debug_overlay = not debug_overlay
                config.DEBUG_OVERLAY = debug_overlay
                print(f"Debug overlay: {'ON' if debug_overlay else 'OFF'}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_est.close()


if __name__ == "__main__":
    run()
