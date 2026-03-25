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

The dense TPS displacement field is evaluated on a *coarse* grid
(``config.COARSE_GRID_SIZE``) and bilinearly up-sampled to full resolution
before being fed to ``cv2.remap``.  This keeps the per-frame cost at
~5-10 ms on CPU.

Performance note
----------------
For n <= 12 control points the O(n^3) kernel solve is negligible.
The real cost is the dense grid evaluation (640x480 = 307 K points).
The coarse-grid + upsample trick cuts this to ~768 points + a cheap
``cv2.resize``.  If you ever need n >> 12 control points,
``scipy.interpolate.RBFInterpolator`` with ``kernel='thin_plate_spline'``
is a faster drop-in because it uses BLAS-optimised linear algebra; but
for the current 8-point setup pure NumPy is sufficient.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from . import config
from .blender import generate_garment_mask


# ── helpers ─────────────────────────────────────────────────────────

def _tps_basis(r: np.ndarray) -> np.ndarray:
    """Evaluate the TPS radial basis function U(r) = r^2 * ln(r).

    Handles r == 0 gracefully (returns 0).
    """
    out = np.zeros_like(r)
    mask = r > 0
    out[mask] = r[mask] ** 2 * np.log(r[mask])
    return out


def _build_kernel_matrix(pts: np.ndarray, lam: float) -> np.ndarray:
    """Build the (n+3) x (n+3) TPS system matrix."""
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


def _solve_tps(
    src: np.ndarray, dst: np.ndarray, lam: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the TPS system for x and y displacements."""
    n = src.shape[0]
    L = _build_kernel_matrix(src, lam)

    rhs_x = np.zeros(n + 3)
    rhs_x[:n] = dst[:, 0]
    rhs_y = np.zeros(n + 3)
    rhs_y[:n] = dst[:, 1]

    weights_x = np.linalg.solve(L, rhs_x)
    weights_y = np.linalg.solve(L, rhs_y)
    return weights_x, weights_y


def _eval_tps(
    grid_pts: np.ndarray,
    src: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
) -> np.ndarray:
    """Evaluate TPS mapping at arbitrary grid points."""
    n = src.shape[0]
    diff = grid_pts[:, None, :] - src[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    U = _tps_basis(dists)

    ones = np.ones((grid_pts.shape[0], 1))
    P = np.hstack([ones, grid_pts])

    out_x = U @ wx[:n] + P @ wx[n:]
    out_y = U @ wy[:n] + P @ wy[n:]
    return np.stack([out_x, out_y], axis=1)


# ── public API ──────────────────────────────────────────────────────

def _body_bbox(
    landmarks: Dict[str, Tuple[float, float]]
) -> Tuple[float, float, float, float]:
    """Compute (x_min, y_min, x_max, y_max) from shoulder + hip landmarks."""
    ls = landmarks["left_shoulder"]
    rs = landmarks["right_shoulder"]
    lh = landmarks["left_hip"]
    rh = landmarks["right_hip"]
    xs = [ls[0], rs[0], lh[0], rh[0]]
    ys = [ls[1], rs[1], lh[1], rh[1]]
    return min(xs), min(ys), max(xs), max(ys)


def _body_target_points(
    landmarks: Dict[str, Tuple[float, float]]
) -> np.ndarray:
    """Return (8, 2) destination points in frame space matching the
    ordering of ``config.GARMENT_CONTROL_POINTS``.
    """
    ls = np.array(landmarks["left_shoulder"])
    rs = np.array(landmarks["right_shoulder"])
    lh = np.array(landmarks["left_hip"])
    rh = np.array(landmarks["right_hip"])
    neck_mid = (ls + rs) / 2
    torso_h = ((lh[1] + rh[1]) / 2) - neck_mid[1]
    neck_top = neck_mid.copy()
    neck_top[1] -= torso_h * 0.20

    le = np.array(landmarks.get("left_elbow", ls))
    re = np.array(landmarks.get("right_elbow", rs))
    hip_mid = (lh + rh) / 2

    return np.array([
        neck_top,
        ls,
        rs,
        le,
        re,
        lh,
        rh,
        hip_mid,
    ], dtype=np.float64)


def tps_warp(
    garment: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    frame_shape: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp *garment* onto the body described by *landmarks*.

    Parameters
    ----------
    garment : (Hg, Wg, 3) BGR garment image
    landmarks : smoothed landmark dict from ``PoseSmoother``
    frame_shape : (H, W, C) of the camera frame

    Returns
    -------
    warped : (H, W, 3) warped garment image (black where no garment)
    mask   : (H, W) float32 in [0, 1] garment mask after warping
    """
    fh, fw = frame_shape[:2]
    gh, gw = garment.shape[:2]

    # ── Build garment mask BEFORE warping (white-bg removal) ─────────
    garment_mask = generate_garment_mask(garment)
    # Convert to uint8 for warpAffine / remap
    mask_u8 = (garment_mask * 255).astype(np.uint8)

    # ── Stage A: affine pre-alignment ────────────────────────────────
    bx0, by0, bx1, by1 = _body_bbox(landmarks)
    bw = bx1 - bx0
    bh = by1 - by0
    pad_x, pad_y = bw * 0.15, bh * 0.05
    bx0 -= pad_x
    bx1 += pad_x
    by0 -= pad_y
    by1 += pad_y
    bw = bx1 - bx0
    bh = by1 - by0

    scale_x = bw / gw
    scale_y = bh / gh
    tx = bx0
    ty = by0

    M_affine = np.array(
        [[scale_x, 0, tx],
         [0, scale_y, ty]],
        dtype=np.float64,
    )

    garment_affine = cv2.warpAffine(
        garment, M_affine, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    mask_affine = cv2.warpAffine(
        mask_u8, M_affine, (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # ── Stage B: TPS refinement ─────────────────────────────────────
    gcp = np.array(config.GARMENT_CONTROL_POINTS, dtype=np.float64)
    src_pts = np.column_stack([
        gcp[:, 0] * gw * scale_x + tx,
        gcp[:, 1] * gh * scale_y + ty,
    ])
    dst_pts = _body_target_points(landmarks)

    # Inverse TPS: for cv2.remap we need dest→src mapping
    wx_inv, wy_inv = _solve_tps(dst_pts, src_pts, config.TPS_LAMBDA)

    # Build coarse remap grid
    gcols, grows = config.COARSE_GRID_SIZE
    grid_x = np.linspace(0, fw - 1, gcols)
    grid_y = np.linspace(0, fh - 1, grows)
    gx, gy = np.meshgrid(grid_x, grid_y)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])

    mapped_inv = _eval_tps(grid_pts, dst_pts, wx_inv, wy_inv)
    map_x_coarse = mapped_inv[:, 0].reshape(grows, gcols).astype(np.float32)
    map_y_coarse = mapped_inv[:, 1].reshape(grows, gcols).astype(np.float32)

    # Upsample to full resolution
    map_x = cv2.resize(map_x_coarse, (fw, fh), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(map_y_coarse, (fw, fh), interpolation=cv2.INTER_LINEAR)

    # Warp both garment and mask through the same remap
    warped = cv2.remap(
        garment_affine, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.remap(
        mask_affine, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Smooth the mask edges
    mask_out = cv2.GaussianBlur(
        warped_mask, (0, 0), config.MASK_BLUR_SIGMA,
    ).astype(np.float32) / 255.0

    return warped, mask_out
