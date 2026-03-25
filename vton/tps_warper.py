"""Thin-Plate Spline (TPS) garment warping with affine pre-alignment.

Pipeline
--------
1. Generate a garment mask from the original image (white-bg removal).
2. Affine pre-alignment: scale + translate the garment so its bounding box
   maps onto the body bounding box derived from shoulder/hip landmarks.
3. TPS refinement: warp the affine-aligned garment using thin-plate spline
   interpolation so that 8 garment control points land exactly on the
   corresponding body landmarks (within regularisation tolerance).
4. The mask is warped through the same affine + TPS pipeline.

Performance note
----------------
For n <= 12 control points the O(n^3) kernel solve is negligible.
The dense grid evaluation uses a coarse grid + bilinear upsample to stay
under 10 ms per frame on CPU.  If more control points are needed,
``scipy.interpolate.RBFInterpolator`` with ``kernel='thin_plate_spline'``
is a faster drop-in.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from . import config
from .blender import generate_garment_mask

# Populated every frame when config.DEBUG_OVERLAY is True
DEBUG_INFO: dict = {}


# ── helpers ─────────────────────────────────────────────────────────

def _tps_basis(r: np.ndarray) -> np.ndarray:
    """U(r) = r^2 * ln(r), with U(0) = 0."""
    out = np.zeros_like(r)
    mask = r > 0
    out[mask] = r[mask] ** 2 * np.log(r[mask])
    return out


def _build_kernel_matrix(pts: np.ndarray, lam: float) -> np.ndarray:
    n = pts.shape[0]
    diff = pts[:, None, :] - pts[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    K = _tps_basis(dists) + lam * np.eye(n)
    P = np.hstack([np.ones((n, 1)), pts])
    L = np.zeros((n + 3, n + 3), dtype=np.float64)
    L[:n, :n] = K
    L[:n, n:] = P
    L[n:, :n] = P.T
    return L


def _solve_tps(src, dst, lam):
    n = src.shape[0]
    L = _build_kernel_matrix(src, lam)
    rhs_x = np.zeros(n + 3); rhs_x[:n] = dst[:, 0]
    rhs_y = np.zeros(n + 3); rhs_y[:n] = dst[:, 1]
    wx = np.linalg.solve(L, rhs_x)
    wy = np.linalg.solve(L, rhs_y)
    return wx, wy


def _eval_tps(grid_pts, src, wx, wy):
    n = src.shape[0]
    diff = grid_pts[:, None, :] - src[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    U = _tps_basis(dists)
    P = np.hstack([np.ones((grid_pts.shape[0], 1)), grid_pts])
    out_x = U @ wx[:n] + P @ wx[n:]
    out_y = U @ wy[:n] + P @ wy[n:]
    return np.stack([out_x, out_y], axis=1)


# ── landmark → control-point mapping ───────────────────────────────

def _body_bbox(landmarks):
    ls = landmarks["left_shoulder"]
    rs = landmarks["right_shoulder"]
    lh = landmarks["left_hip"]
    rh = landmarks["right_hip"]
    xs = [ls[0], rs[0], lh[0], rh[0]]
    ys = [ls[1], rs[1], lh[1], rh[1]]
    return min(xs), min(ys), max(xs), max(ys)


def _body_target_points(landmarks):
    """(10, 2) destination points matching config.GARMENT_CONTROL_POINTS order."""
    ls = np.array(landmarks["left_shoulder"])
    rs = np.array(landmarks["right_shoulder"])
    lh = np.array(landmarks["left_hip"])
    rh = np.array(landmarks["right_hip"])

    neck_mid = (ls + rs) / 2
    torso_h = ((lh[1] + rh[1]) / 2) - neck_mid[1]
    neck_top = neck_mid.copy()
    neck_top[1] -= torso_h * 0.30

    # Expand shoulder/hip destinations outward (MediaPipe joints are inward
    # of the visible shirt edge).  Hip uses shoulder span as the base so the
    # shirt stays equally wide at the waist (anatomical hip span is narrower).
    shoulder_span = rs[0] - ls[0]
    shoulder_half = shoulder_span * 0.40
    hip_half      = shoulder_span * 0.40

    # Collar-edge anchors: lateral points on the neckline curve that give TPS
    # a curvature signal so the collar wraps rather than sitting flat.
    collar_half = shoulder_span * 0.18
    collar_y    = neck_top[1] + torso_h * 0.08
    lc_dst = np.array([neck_mid[0] - collar_half, collar_y])
    rc_dst = np.array([neck_mid[0] + collar_half, collar_y])

    ls_dst = ls.copy(); ls_dst[0] -= shoulder_half
    rs_dst = rs.copy(); rs_dst[0] += shoulder_half

    # Sleeve tip destinations: 40% of shoulder→elbow vector, starting from the
    # EXPANDED shoulder destination so TPS never pinches the chest inward.
    # Fraction matches garment sleeve hem at y=0.27 (short t-shirt sleeve).
    # Fall back to straight-down if elbows are not detected.
    le_raw = landmarks.get("left_elbow")
    re_raw = landmarks.get("right_elbow")
    le = np.array(le_raw) if le_raw is not None else ls + np.array([0.0, torso_h * 0.4])
    re = np.array(re_raw) if re_raw is not None else rs + np.array([0.0, torso_h * 0.4])
    ls_tip = ls_dst + 0.40 * (le - ls)
    rs_tip = rs_dst + 0.40 * (re - rs)

    # Push hip/hem destinations below the hip joint for natural shirt length.
    hem_drop = torso_h * 0.60
    hip_drop = torso_h * 0.20

    lh_dst = lh.copy(); lh_dst[0] -= hip_half; lh_dst[1] += hip_drop
    rh_dst = rh.copy(); rh_dst[0] += hip_half; rh_dst[1] += hip_drop

    hip_mid = (lh_dst + rh_dst) / 2
    hip_mid[1] += hem_drop

    return np.array([
        neck_top, lc_dst, rc_dst, ls_dst, rs_dst, ls_tip, rs_tip,
        lh_dst, rh_dst, hip_mid,
    ], dtype=np.float64)


# ── public API ──────────────────────────────────────────────────────

def tps_warp(
    garment: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    frame_shape: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp *garment* onto the body described by *landmarks*.

    Returns (warped_bgr, mask_float32) both at frame resolution.
    """
    fh, fw = frame_shape[:2]

    # ── Strip alpha channel for colour warping; keep for mask ────────
    if garment.ndim == 3 and garment.shape[2] == 4:
        garment_bgr = garment[:, :, :3]
    else:
        garment_bgr = garment
    gh, gw = garment_bgr.shape[:2]

    # ── Build garment mask BEFORE warping ────────────────────────────
    garment_mask_f = generate_garment_mask(garment)
    # Use a hard binary mask for warping — avoids pre-blur spreading into
    # the fill region produced by cv2.remap/warpAffine.
    mask_u8 = (garment_mask_f > 0.5).astype(np.uint8) * 255

    # ── Stage A: affine pre-alignment ────────────────────────────────
    bx0, by0, bx1, by1 = _body_bbox(landmarks)
    bw = bx1 - bx0
    bh = by1 - by0

    pad_x     = bw * 0.70
    pad_y_top = bh * 0.10
    pad_y_bot = bh * 0.10
    bx0 -= pad_x;  bx1 += pad_x
    by0 -= pad_y_top;  by1 += pad_y_bot
    bw = bx1 - bx0
    bh = by1 - by0

    # Preserve garment aspect ratio so scale_x == scale_y (no squash/stretch).
    # Case A: bbox is too short  → extend height symmetrically.
    # Case B: bbox is too narrow → extend width symmetrically (current case:
    #         bbox AR=1.54 > garment AR=1.33 → scale_y > scale_x → shirt narrow).
    natural_bh = bw * (gh / gw)
    if natural_bh > bh:
        extra = natural_bh - bh
        by0 -= extra * 0.50   # 50% above → collar/neck coverage
        by1 += extra * 0.50   # 50% below hips
        bh = by1 - by0
    elif natural_bh < bh:
        natural_bw = bh * (gw / gh)
        extra_w = natural_bw - bw
        bx0 -= extra_w * 0.50
        bx1 += extra_w * 0.50
        bw = bx1 - bx0

    # Ensure bbox bottom always covers the hem destination so TPS never
    # extrapolates below the placed garment (D:hem must stay inside bbox).
    _lh_y = (landmarks["left_hip"][1] + landmarks["right_hip"][1]) / 2
    _ls_y = (landmarks["left_shoulder"][1] + landmarks["right_shoulder"][1]) / 2
    _torso_h = _lh_y - _ls_y
    _hem_y = _lh_y + _torso_h * 0.80  # hip_drop(0.20) + hem_drop(0.60)
    if by1 < _hem_y:
        by1 = _hem_y
        bh = by1 - by0

    # Re-equalize width after the hem guard may have grown bh further.
    # Without this, scale_y > scale_x → shirt appears narrow.
    natural_bw_final = bh * (gw / gh)
    if natural_bw_final > bw:
        extra_w = natural_bw_final - bw
        bx0 -= extra_w * 0.50
        bx1 += extra_w * 0.50
        bw = bx1 - bx0

    scale_x = bw / gw
    scale_y = bh / gh
    tx, ty = bx0, by0

    if config.DEBUG_OVERLAY:
        _raw = _body_bbox(landmarks)
        DEBUG_INFO.update({
            "raw_bbox":   _raw,
            "padded_bbox": (bx0, by0, bx1, by1),
            "scale_x":    scale_x,
            "scale_y":    scale_y,
            "natural_bh": natural_bh,
            "gw": gw, "gh": gh,
        })

    M = np.array([[scale_x, 0, tx], [0, scale_y, ty]], dtype=np.float64)

    garment_affine = cv2.warpAffine(
        garment_bgr, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    mask_affine = cv2.warpAffine(
        mask_u8, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # ── Stage B: TPS refinement ─────────────────────────────────────
    gcp = np.array(config.GARMENT_CONTROL_POINTS, dtype=np.float64)
    src_pts = np.column_stack([
        gcp[:, 0] * gw * scale_x + tx,
        gcp[:, 1] * gh * scale_y + ty,
    ])
    dst_pts = _body_target_points(landmarks)

    if config.DEBUG_OVERLAY:
        DEBUG_INFO["src_pts"] = src_pts.copy()
        DEBUG_INFO["dst_pts"] = dst_pts.copy()
        DEBUG_INFO["landmarks"] = landmarks

    wx_inv, wy_inv = _solve_tps(dst_pts, src_pts, config.TPS_LAMBDA)

    gcols, grows = config.COARSE_GRID_SIZE
    gx, gy = np.meshgrid(
        np.linspace(0, fw - 1, gcols),
        np.linspace(0, fh - 1, grows),
    )
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])

    mapped = _eval_tps(grid_pts, dst_pts, wx_inv, wy_inv)
    map_x_c = mapped[:, 0].reshape(grows, gcols).astype(np.float32)
    map_y_c = mapped[:, 1].reshape(grows, gcols).astype(np.float32)

    map_x = cv2.resize(map_x_c, (fw, fh), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(map_y_c, (fw, fh), interpolation=cv2.INTER_LINEAR)

    # Clamp sampling coords to frame bounds to stop TPS extrapolation
    # from pulling in fill pixels at extreme map values.
    map_x = np.clip(map_x, 0, fw - 1)
    map_y = np.clip(map_y, 0, fh - 1)

    warped = cv2.remap(
        garment_affine, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    warped_mask = cv2.remap(
        mask_affine, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    warped_mask = cv2.erode(warped_mask, erode_kernel, iterations=1)
    mask_out = cv2.GaussianBlur(
        warped_mask, (0, 0), config.MASK_BLUR_SIGMA,
    ).astype(np.float32) / 255.0

    return warped, mask_out
