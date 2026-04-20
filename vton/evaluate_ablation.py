"""Ablation evaluation script for the Virtual Try-On pipeline.

Runs four configurations on live webcam frames and measures:
  1. FPS (throughput)
  2. Inter-frame SSIM (temporal consistency / stability)
  3. Pairwise SSIM between ablated configs and the full pipeline

Configurations
--------------
  A  Naïve affine overlay  (no TPS, no Kalman, no lighting)
  B  Affine + TPS          (no Kalman, no lighting)
  C  Full w/o lighting     (TPS + Kalman, no lighting)
  D  Full pipeline         (TPS + Kalman + lighting)    ← reference

Usage
-----
    python -m vton.evaluate_ablation [--camera 0] [--frames 120] [--garment path.png]

The script captures ``--frames`` webcam frames, processes each through all
four configs, then prints a summary table with mean ± std for every metric.
Results are also saved to ``ablation_results.txt``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from . import config
from .blender import blend, generate_garment_mask
from .evaluator import FPSTracker, compute_ssim
from .kalman_smoother import PoseSmoother
from .lighting_adapter import adapt_lighting
from .pose_estimator import PoseEstimator
from .tps_warper import tps_warp

# ── Affine-only warp (baseline — skips TPS refinement) ───────────────

def _body_bbox(landmarks):
    ls = landmarks["left_shoulder"]
    rs = landmarks["right_shoulder"]
    lh = landmarks["left_hip"]
    rh = landmarks["right_hip"]
    xs = [ls[0], rs[0], lh[0], rh[0]]
    ys = [ls[1], rs[1], lh[1], rh[1]]
    return min(xs), min(ys), max(xs), max(ys)


def affine_warp(
    garment: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    frame_shape: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Affine-only garment overlay (no TPS refinement).

    Replicates the affine pre-alignment from tps_warper but skips
    the TPS kernel solve entirely, producing a simpler (less accurate)
    overlay that serves as the baseline.
    """
    fh, fw = frame_shape[:2]

    if garment.ndim == 3 and garment.shape[2] == 4:
        garment_bgr = garment[:, :, :3]
    else:
        garment_bgr = garment
    gh, gw = garment_bgr.shape[:2]

    garment_mask_f = generate_garment_mask(garment)
    mask_u8 = (garment_mask_f > 0.5).astype(np.uint8) * 255

    bx0, by0, bx1, by1 = _body_bbox(landmarks)
    bw = bx1 - bx0
    bh = by1 - by0

    pad_x = bw * 0.70
    pad_y_top = bh * 0.35
    pad_y_bot = bh * 0.45
    bx0 -= pad_x;  bx1 += pad_x
    by0 -= pad_y_top;  by1 += pad_y_bot
    bw = bx1 - bx0
    bh = by1 - by0

    natural_bh = bw * (gh / gw)
    if natural_bh > bh:
        extra = natural_bh - bh
        by0 -= extra * 0.50
        by1 += extra * 0.50
        bh = by1 - by0
    elif natural_bh < bh:
        natural_bw = bh * (gw / gh)
        extra_w = natural_bw - bw
        bx0 -= extra_w * 0.50
        bx1 += extra_w * 0.50
        bw = bx1 - bx0

    scale_x = bw / gw
    scale_y = bh / gh
    tx, ty = bx0, by0

    M = np.array([[scale_x, 0, tx], [0, scale_y, ty]], dtype=np.float64)

    warped = cv2.warpAffine(
        garment_bgr, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    mask_warped = cv2.warpAffine(
        mask_u8, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_warped = cv2.erode(mask_warped, erode_kernel, iterations=1)
    mask_out = cv2.GaussianBlur(
        mask_warped, (0, 0), config.MASK_BLUR_SIGMA,
    ).astype(np.float32) / 255.0

    return warped, mask_out


# ── Pipeline runner for each configuration ───────────────────────────

def _process_frame(
    frame: np.ndarray,
    garment: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    *,
    use_tps: bool,
    use_lighting: bool,
) -> np.ndarray:
    """Run the overlay pipeline on a single frame with toggled components."""
    if use_tps:
        warped, mask = tps_warp(garment, landmarks, frame.shape)
    else:
        warped, mask = affine_warp(garment, landmarks, frame.shape)

    if use_lighting:
        warped = adapt_lighting(frame, warped, landmarks, mask)

    return blend(frame, warped, mask)


# ── Configuration definitions ────────────────────────────────────────

CONFIGS = {
    "A_affine_only":   {"use_tps": False, "use_lighting": False, "use_kalman": False},
    "B_affine+tps":    {"use_tps": True,  "use_lighting": False, "use_kalman": False},
    "C_full_no_light": {"use_tps": True,  "use_lighting": False, "use_kalman": True},
    "D_full_pipeline": {"use_tps": True,  "use_lighting": True,  "use_kalman": True},
}


def _load_garment(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load garment: {path}")
    img = cv2.flip(img, 1)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _find_garment(cli_path: str | None) -> str:
    """Resolve garment path: CLI arg > default > first in assets."""
    if cli_path and os.path.isfile(cli_path):
        return cli_path
    if os.path.isfile(config.DEFAULT_GARMENT):
        return config.DEFAULT_GARMENT
    import glob
    patterns = ("*.png", "*.jpg", "*.jpeg")
    for pat in patterns:
        found = glob.glob(os.path.join(config.ASSETS_DIR, pat))
        if found:
            return sorted(found)[0]
    print(f"[ERROR] No garment images found. Use --garment <path> or add images to {config.ASSETS_DIR}")
    sys.exit(1)


# ── Main evaluation loop ─────────────────────────────────────────────

def run_evaluation(camera_id: int, num_frames: int, garment_path: str) -> None:
    garment = _load_garment(garment_path)
    print(f"Garment: {os.path.basename(garment_path)}")
    print(f"Capturing {num_frames} frames from camera {camera_id}...")

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_id}")
        sys.exit(1)

    pose_est = PoseEstimator()

    # ── Phase 1: Capture frames + raw poses ──────────────────────────
    frames: List[np.ndarray] = []
    raw_poses: List[Dict[str, Tuple[float, float]]] = []
    print("Capturing frames (move naturally, stay in frame)...")

    warmup = 15  # skip initial frames for camera auto-exposure
    captured = 0
    while captured < num_frames:
        ret, frame_full = cap.read()
        if not ret:
            break
        frame_full = cv2.flip(frame_full, 1)
        frame = cv2.resize(frame_full, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

        poses = pose_est.estimate(frame)
        if not poses:
            # Show frame with "no pose" indicator during capture
            cv2.putText(frame, "No pose detected — stay in frame", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("Ablation Capture", frame)
            cv2.waitKey(1)
            continue

        if warmup > 0:
            warmup -= 1
            cv2.putText(frame, f"Warming up... {warmup}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("Ablation Capture", frame)
            cv2.waitKey(1)
            continue

        frames.append(frame.copy())  # .copy() so putText below doesn't burn into stored frame
        raw_poses.append(poses[0])  # first detected person
        captured += 1

        disp = frame.copy()
        cv2.putText(disp, f"Capturing {captured}/{num_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Ablation Capture", disp)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose_est.close()

    if len(frames) < 10:
        print(f"[ERROR] Only captured {len(frames)} valid frames. Need at least 10.")
        sys.exit(1)

    print(f"Captured {len(frames)} frames. Running ablations...\n")

    # ── Phase 2: Run each configuration ──────────────────────────────
    results: Dict[str, Dict] = {}

    for cfg_name, cfg in CONFIGS.items():
        print(f"  Running config: {cfg_name} ...")
        outputs: List[np.ndarray] = []
        smoother = PoseSmoother()
        timings: List[float] = []

        for i, (frame, raw_lm) in enumerate(zip(frames, raw_poses)):
            t0 = time.perf_counter()

            if cfg["use_kalman"]:
                lm = smoother.smooth(raw_lm)
            else:
                lm = raw_lm

            try:
                out = _process_frame(
                    frame, garment, lm,
                    use_tps=cfg["use_tps"],
                    use_lighting=cfg["use_lighting"],
                )
            except Exception as e:
                print(f"    [WARN] frame {i} failed: {e}")
                out = frame.copy()

            t1 = time.perf_counter()
            timings.append(t1 - t0)
            outputs.append(out)

        # Compute FPS from timings
        fps_vals = [1.0 / t for t in timings if t > 0]
        fps_mean = np.mean(fps_vals) if fps_vals else 0
        fps_std = np.std(fps_vals) if fps_vals else 0

        # Inter-frame SSIM (temporal consistency)
        inter_ssims: List[float] = []
        for j in range(1, len(outputs)):
            s = compute_ssim(outputs[j - 1], outputs[j])
            inter_ssims.append(s)
        inter_mean = np.mean(inter_ssims) if inter_ssims else 0
        inter_std = np.std(inter_ssims) if inter_ssims else 0

        results[cfg_name] = {
            "outputs": outputs,
            "fps_mean": fps_mean,
            "fps_std": fps_std,
            "inter_ssim_mean": inter_mean,
            "inter_ssim_std": inter_std,
        }
        print(f"    FPS: {fps_mean:.1f} ± {fps_std:.1f}  |  "
              f"Inter-frame SSIM: {inter_mean:.4f} ± {inter_std:.4f}")

    # ── Phase 3: SSIM vs full pipeline (reference) ───────────────────
    ref_outputs = results["D_full_pipeline"]["outputs"]
    print("\n  Computing SSIM vs full pipeline (reference)...")

    for cfg_name in CONFIGS:
        if cfg_name == "D_full_pipeline":
            results[cfg_name]["vs_full_ssim_mean"] = 1.0
            results[cfg_name]["vs_full_ssim_std"] = 0.0
            continue

        cfg_outputs = results[cfg_name]["outputs"]
        vs_ssims: List[float] = []
        for a, b in zip(cfg_outputs, ref_outputs):
            vs_ssims.append(compute_ssim(a, b))

        vs_mean = np.mean(vs_ssims) if vs_ssims else 0
        vs_std = np.std(vs_ssims) if vs_ssims else 0
        results[cfg_name]["vs_full_ssim_mean"] = vs_mean
        results[cfg_name]["vs_full_ssim_std"] = vs_std

    # ── Phase 4: Print & save summary ────────────────────────────────
    header = (
        f"\n{'='*80}\n"
        f"ABLATION RESULTS  ({len(frames)} frames, garment: {os.path.basename(garment_path)})\n"
        f"{'='*80}\n"
    )
    col_hdr = (
        f"{'Config':<22} {'FPS':>14}  {'Inter-SSIM':>16}  {'vs Full SSIM':>16}\n"
        f"{'-'*22} {'-'*14}  {'-'*16}  {'-'*16}"
    )

    lines = [header, col_hdr]
    for cfg_name in CONFIGS:
        r = results[cfg_name]
        line = (
            f"{cfg_name:<22} "
            f"{r['fps_mean']:>6.1f} ± {r['fps_std']:<5.1f}  "
            f"{r['inter_ssim_mean']:>7.4f} ± {r['inter_ssim_std']:<6.4f}  "
            f"{r['vs_full_ssim_mean']:>7.4f} ± {r['vs_full_ssim_std']:<6.4f}"
        )
        lines.append(line)

    lines.append(f"\n{'='*80}")
    lines.append("Inter-SSIM  = avg SSIM between consecutive frames (higher = more temporally stable)")
    lines.append("vs Full SSIM = avg SSIM against full pipeline output (higher = closer to best config)")
    lines.append(f"{'='*80}\n")

    report = "\n".join(lines)
    print(report)

    # Save results to file
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ablation_results.txt")
    with open(out_path, "w") as f:
        f.write(report)
    print(f"Results saved to {out_path}")

    # Save sample frames side-by-side for visual comparison
    # Use raw landmarks for ALL configs so the comparison is fair
    # (Kalman's benefit is temporal, measured by inter-frame SSIM)
    sample_idx = min(int(len(frames) * 0.85), len(frames) - 1)
    sample_frame = frames[sample_idx]
    sample_lm = raw_poses[sample_idx]

    vis_configs = [
        ("A: Affine Only (Baseline)", {"use_tps": False, "use_lighting": False}),
        ("B: Affine + TPS",           {"use_tps": True,  "use_lighting": False}),
        ("C: TPS + Kalman",           {"use_tps": True,  "use_lighting": False}),
        ("D: Full Pipeline (Ours)",   {"use_tps": True,  "use_lighting": True}),
    ]
    # For D, use Kalman-smoothed landmarks from the stored outputs
    # For A-C, use raw landmarks for a fair single-frame comparison
    sample_frames = []
    for label, vcfg in vis_configs:
        try:
            out = _process_frame(
                sample_frame, garment, sample_lm,
                use_tps=vcfg["use_tps"],
                use_lighting=vcfg["use_lighting"],
            )
        except Exception:
            out = sample_frame.copy()
        # Draw label with dark background for readability
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (5, 5), (15 + tw, 15 + th), (0, 0, 0), -1)
        cv2.putText(out, label, (10, 10 + th),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        sample_frames.append(out)

    if len(sample_frames) == 4:
        top = np.hstack(sample_frames[:2])
        bot = np.hstack(sample_frames[2:])
        grid = np.vstack([top, bot])
        grid_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ablation_comparison.png")
        cv2.imwrite(grid_path, grid)
        print(f"Visual comparison saved to {grid_path}")

    # Clean up stored outputs to free memory
    for cfg_name in CONFIGS:
        del results[cfg_name]["outputs"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Ablation evaluation for Virtual Try-On pipeline"
    )
    p.add_argument("-c", "--camera", type=int, default=0,
                   help="Webcam device index (default: 0)")
    p.add_argument("-n", "--frames", type=int, default=120,
                   help="Number of frames to capture (default: 120)")
    p.add_argument("-g", "--garment", type=str, default=None,
                   help="Path to garment image (default: first in assets/)")
    args = p.parse_args(argv)

    garment_path = _find_garment(args.garment)
    run_evaluation(args.camera, args.frames, garment_path)


if __name__ == "__main__":
    main()
