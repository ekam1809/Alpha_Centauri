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
from .person_segmenter import PersonSegmenter
from .pose_estimator import PoseEstimator
from .silhouette import HemSmoother
from .tps_warper import tps_warp, DEBUG_INFO as TPS_DEBUG
from .mesh_warper import mesh_warp, DEBUG_INFO as MESH_DEBUG

PROC_W = config.FRAME_WIDTH
PROC_H = config.FRAME_HEIGHT

_GCP_LABELS = ["neck", "L-shldr", "R-shldr", "L-hip", "R-hip", "hem"]


def _draw_debug_overlay(frame: np.ndarray) -> None:
    """Draw bbox, control points, scale info onto *frame* in-place."""
    if not TPS_DEBUG:
        return

    # ── Bounding boxes ────────────────────────────────────────────────
    # Raw landmark bbox (cyan)
    rx0, ry0, rx1, ry1 = (int(v) for v in TPS_DEBUG["raw_bbox"])
    cv2.rectangle(frame, (rx0, ry0), (rx1, ry1), (255, 255, 0), 1)

    # Padded + AR-corrected bbox (yellow)
    px0, py0, px1, py1 = (int(v) for v in TPS_DEBUG["padded_bbox"])
    cv2.rectangle(frame, (px0, py0), (px1, py1), (0, 220, 255), 2)

    # ── Raw landmarks (shoulders=blue, hips=magenta) ──────────────────
    lm = TPS_DEBUG.get("landmarks", {})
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
    for i, (sx, sy) in enumerate(TPS_DEBUG.get("src_pts", [])):
        cx, cy = int(sx), int(sy)
        cv2.circle(frame, (cx, cy), 5, (0, 200, 0), 2)
        label = _GCP_LABELS[i] if i < len(_GCP_LABELS) else str(i)
        cv2.putText(frame, f"S:{label}", (cx + 6, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 0), 1)

    # ── TPS dst positions on body (red X markers) ─────────────────────
    for i, (dx, dy) in enumerate(TPS_DEBUG.get("dst_pts", [])):
        cx, cy = int(dx), int(dy)
        cv2.drawMarker(frame, (cx, cy), (0, 0, 220),
                       cv2.MARKER_CROSS, 12, 2)
        label = _GCP_LABELS[i] if i < len(_GCP_LABELS) else str(i)
        cv2.putText(frame, f"D:{label}", (cx + 6, cy + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 220), 1)

    # ── Arrows: src → dst residual (shows TPS correction direction) ───
    for src, dst in zip(TPS_DEBUG.get("src_pts", []),
                        TPS_DEBUG.get("dst_pts", [])):
        sx, sy = int(src[0]), int(src[1])
        dx, dy = int(dst[0]), int(dst[1])
        cv2.arrowedLine(frame, (sx, sy), (dx, dy), (200, 200, 0), 1,
                        tipLength=0.3)

    # ── Text panel (top-left) ─────────────────────────────────────────
    sx_v = TPS_DEBUG.get("scale_x", 0)
    sy_v = TPS_DEBUG.get("scale_y", 0)
    nbh  = TPS_DEBUG.get("natural_bh", 0)
    gw_v = TPS_DEBUG.get("gw", 0)
    gh_v = TPS_DEBUG.get("gh", 0)
    lines = [
        "[DEBUG]",
        f"garment: {gw_v}x{gh_v}",
        f"scale_x: {sx_v:.3f}",
        f"scale_y: {sy_v:.3f}",
        f"AR ratio: {sx_v/sy_v:.2f}x" if sy_v else "AR ratio: n/a",
        f"nat_bh:  {int(nbh)}px",
        f"bbox_w:  {px1-px0}px",
        f"bbox_h:  {py1-py0}px",
        f"sil_hem: {TPS_DEBUG.get('silhouette_hem_pts', 0)}",
        "cyan=raw  yel=AR-bbox",
        "grn=src  red=dst",
    ]
    ybase = 95
    for line in lines:
        cv2.putText(frame, line, (10, ybase),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                    cv2.LINE_AA)
        ybase += 18


def _draw_mesh_debug_overlay(frame: np.ndarray) -> None:
    """Draw triangle mesh wireframe and landmarks onto *frame* in-place."""
    if not MESH_DEBUG:
        return

    # Draw landmarks
    lm = MESH_DEBUG.get("landmarks", {})
    for key, colour in [
        ("left_shoulder",  (255, 80,  80)),
        ("right_shoulder", (255, 80,  80)),
        ("left_hip",       (255,  80, 255)),
        ("right_hip",      (255,  80, 255)),
        ("left_elbow",     (80, 255, 80)),
        ("right_elbow",    (80, 255, 80)),
    ]:
        if key in lm:
            cx, cy = int(lm[key][0]), int(lm[key][1])
            cv2.circle(frame, (cx, cy), 5, colour, -1)

    # Draw destination mesh wireframe
    dst = MESH_DEBUG.get("mesh_dst")
    tris = MESH_DEBUG.get("triangles")
    if dst is not None and tris is not None:
        for tri_idx in tris:
            pts = dst[tri_idx].astype(np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 200, 200), thickness=1)

    # Text
    n_verts = dst.shape[0] if dst is not None else 0
    n_tris = tris.shape[0] if tris is not None else 0
    lines = [
        "[MESH DEBUG]",
        f"vertices: {n_verts}",
        f"triangles: {n_tris}",
        f"grid: {config.MESH_COLS}x{config.MESH_ROWS}",
    ]
    ybase = 95
    for line in lines:
        cv2.putText(frame, line, (10, ybase),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                    cv2.LINE_AA)
        ybase += 18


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


def _make_person_segmenter():
    """MediaPipe selfie (default) or PyTorch U-Net if ``SEGMENTER_BACKEND=learned``."""
    backend = getattr(config, "SEGMENTER_BACKEND", "mediapipe").lower()
    if backend == "learned":
        try:
            from .learned_segmenter import LearnedPersonSegmenter

            seg = LearnedPersonSegmenter()
            print(f"[INFO] Using LEARNED segmenter (device={config.LEARNED_SEG_DEVICE})")
            return seg
        except Exception as exc:
            print(f"[WARN] Learned segmenter failed ({exc}); falling back to MediaPipe.")
            seg = PersonSegmenter()
            print("[INFO] Using MEDIAPIPE segmenter (fallback)")
            return seg
    print("[INFO] Using MEDIAPIPE segmenter")
    return PersonSegmenter()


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
    person_seg = _make_person_segmenter()
    hem_smoother = HemSmoother(alpha=config.SILHOUETTE_EMA)
    smoother = PoseSmoother()
    fps_tracker = FPSTracker()

    debug_overlay = config.DEBUG_OVERLAY
    warp_mode = config.WARP_MODE.lower()
    print(f"Virtual Try-On running (warp={warp_mode}).  Keys: q=quit  n/p=next/prev garment  s=screenshot  d=debug  w=toggle warp")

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
                person_mask = person_seg.segment(frame)
                try:
                    if warp_mode == "mesh":
                        warped, mask = mesh_warp(
                            garment,
                            smooth_lm,
                            frame.shape,
                            person_mask=person_mask,
                            hem_smoother=hem_smoother,
                        )
                    else:
                        warped, mask = tps_warp(
                            garment,
                            smooth_lm,
                            frame.shape,
                            person_mask=person_mask,
                            hem_smoother=hem_smoother,
                        )
                    warped = adapt_lighting(frame, warped, smooth_lm, mask)
                    frame = blend(frame, warped, mask)
                except Exception as e:
                    print(f"[WARN] warp failed: {e}")

            if debug_overlay:
                if warp_mode == "mesh":
                    _draw_mesh_debug_overlay(frame)
                else:
                    _draw_debug_overlay(frame)

            fps_tracker.tick()
            cv2.putText(
                frame, f"FPS: {fps_tracker.fps():.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )
            garment_name = os.path.basename(garment_paths[garment_idx])
            cv2.putText(
                frame, f"{garment_name}  [{warp_mode}]", (10, 60),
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
                hem_smoother.reset()
                print(f"Garment -> {os.path.basename(garment_paths[garment_idx])}")
            elif key == ord("p"):
                garment_idx = (garment_idx - 1) % len(garment_paths)
                garment = _load_garment(garment_paths[garment_idx])
                smoother = PoseSmoother()
                hem_smoother.reset()
                print(f"Garment -> {os.path.basename(garment_paths[garment_idx])}")
            elif key == ord("s"):
                fname = f"screenshot_{int(time.time())}.png"
                cv2.imwrite(fname, frame)
                print(f"Saved {fname}")
            elif key == ord("d"):
                debug_overlay = not debug_overlay
                config.DEBUG_OVERLAY = debug_overlay
                print(f"Debug overlay: {'ON' if debug_overlay else 'OFF'}")
            elif key == ord("w"):
                warp_mode = "mesh" if warp_mode == "tps" else "tps"
                print(f"Warp mode -> {warp_mode}")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_est.close()
        person_seg.close()


if __name__ == "__main__":
    run()
