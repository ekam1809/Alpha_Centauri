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

Garment **colour** uses ``BORDER_REPLICATE`` by default when sampling outside the
source (see ``config.WARP_WHITE_GARMENT_BORDER``) so debug no longer shows a
semi-opaque white “card” around the shirt from ``(255,255,255)`` fill bleeding
through the blurred mask.

Optional **opaque-crop** mode (``config.WARP_OPAQUE_CROP`` or ``opaque_crop_mode=``):
crop the garment to the union of mask foreground and template control-point
bounds, remap normalized control points onto the crop, then run affine+TPS.
Transparent letterbox margins no longer shrink the overlay on the body.

Performance note
----------------
For n <= 12 control points the O(n^3) kernel solve is negligible.
The dense grid evaluation uses a coarse grid + bilinear upsample to stay
under 10 ms per frame on CPU.  If more control points are needed,
``scipy.interpolate.RBFInterpolator`` with ``kernel='thin_plate_spline'``
is a faster drop-in.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from . import config
from .blender import generate_garment_mask
from .garment_presets import control_points_for_preset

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

def _warp_crop_rect(
    mask_u8: np.ndarray,
    gw: int,
    gh: int,
    gcp_norm: np.ndarray,
) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(x0, y0, x1, y1)`` inclusive-exclusive crop: union of mask
    foreground and the axis-aligned box of *gcp_norm* in pixel space, plus margin.

    If the crop would be degenerate, return *None* (caller keeps full image).
    """
    bbox_m: Optional[Tuple[int, int, int, int]] = None
    ys, xs = np.where(mask_u8 > 127)
    if xs.size > 0:
        bbox_m = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    px = gcp_norm[:, 0] * float(gw)
    py = gcp_norm[:, 1] * float(gh)
    x0c = int(np.floor(px.min()))
    y0c = int(np.floor(py.min()))
    x1c = int(np.ceil(px.max())) + 1
    y1c = int(np.ceil(py.max())) + 1
    bbox_c = (x0c, y0c, x1c, y1c)

    if bbox_m is None:
        x0, y0, x1, y1 = bbox_c
    else:
        x0 = min(bbox_m[0], bbox_c[0])
        y0 = min(bbox_m[1], bbox_c[1])
        x1 = max(bbox_m[2], bbox_c[2])
        y1 = max(bbox_m[3], bbox_c[3])

    margin = max(2, int(0.01 * min(gw, gh)))
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(gw, x1 + margin)
    y1 = min(gh, y1 + margin)

    if x1 <= x0 or y1 <= y0:
        return None
    if (x1 - x0) * (y1 - y0) < 32:
        return None
    # Skip crop if it already covers (almost) the full canvas
    if (x1 - x0) >= gw - 1 and (y1 - y0) >= gh - 1:
        return None
    return x0, y0, x1, y1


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
    *,
    opaque_crop_mode: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp *garment* onto the body described by *landmarks*.

    Parameters
    ----------
    opaque_crop_mode
        If True, crop to mask ∪ control-point bbox before affine/TPS so
        transparent margins are ignored. If *None*, use ``config.WARP_OPAQUE_CROP``.

    Returns (warped_bgr, mask_float32) both at frame resolution.
    """
    fh, fw = frame_shape[:2]

    use_crop = (
        config.WARP_OPAQUE_CROP if opaque_crop_mode is None else opaque_crop_mode
    )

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

    gcp = np.array(
        control_points_for_preset(config.GARMENT_PRESET),
        dtype=np.float64,
    )
    gw_full, gh_full = gw, gh
    crop_meta: Optional[Tuple[int, int, int, int]] = None

    if use_crop:
        rect = _warp_crop_rect(mask_u8, gw_full, gh_full, gcp)
        if rect is not None:
            x0, y0, x1, y1 = rect
            crop_meta = rect
            garment = np.ascontiguousarray(garment[y0:y1, x0:x1])
            if garment.ndim == 2:
                garment_bgr = cv2.cvtColor(garment, cv2.COLOR_GRAY2BGR)
            elif garment.ndim == 3 and garment.shape[2] == 1:
                garment_bgr = cv2.cvtColor(garment, cv2.COLOR_GRAY2BGR)
            elif garment.ndim == 3 and garment.shape[2] == 4:
                garment_bgr = garment[:, :, :3]
            else:
                garment_bgr = garment
            garment_mask_f = garment_mask_f[y0:y1, x0:x1]
            mask_u8 = mask_u8[y0:y1, x0:x1]
            cw = x1 - x0
            ch = y1 - y0
            px = gcp[:, 0] * gw_full
            py = gcp[:, 1] * gh_full
            gcp = np.column_stack([(px - x0) / cw, (py - y0) / ch])
            gh, gw = garment_bgr.shape[:2]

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
            "opaque_crop_full": crop_meta,
            "garment_preset": config.GARMENT_PRESET,
        })

    M = np.array([[scale_x, 0, tx], [0, scale_y, ty]], dtype=np.float64)

    if config.WARP_WHITE_GARMENT_BORDER:
        _g_border = (cv2.BORDER_CONSTANT, (255, 255, 255))
    else:
        _g_border = (cv2.BORDER_REPLICATE, 0)

    garment_affine = cv2.warpAffine(
        garment_bgr, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=_g_border[0],
        borderValue=_g_border[1],
    )
    mask_affine = cv2.warpAffine(
        mask_u8, M, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # ── Stage B: TPS refinement ─────────────────────────────────────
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
        borderMode=_g_border[0],
        borderValue=_g_border[1],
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
