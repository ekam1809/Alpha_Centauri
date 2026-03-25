"""Triangle-mesh garment warping with per-triangle affine transforms.

Each mesh vertex is placed **directly** from pose landmarks using
piecewise-linear interpolation of the 6 garment control-point <-> body
landmark correspondences.  This gives tight real-time coupling between
body movement and garment deformation — when you move your shoulders,
the shirt moves with them immediately.

Runs entirely on CPU (OpenCV + NumPy).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from . import config
from .blender import generate_garment_mask
from .silhouette import HemSmoother

# Populated every frame when config.DEBUG_OVERLAY is True
DEBUG_INFO: dict = {}

MESH_COLS = getattr(config, "MESH_COLS", 10)
MESH_ROWS = getattr(config, "MESH_ROWS", 12)


# ── fixed grid topology (precomputed) ───────────────────────────────

def _build_grid(cols: int, rows: int) -> np.ndarray:
    """(rows*cols, 2) normalised [0,1] grid."""
    xs = np.linspace(0.0, 1.0, cols)
    ys = np.linspace(0.0, 1.0, rows)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def _triangulate_grid(cols: int, rows: int) -> np.ndarray:
    """(T, 3) triangle index array for a regular grid."""
    tris = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            i0 = r * cols + c
            i1 = i0 + 1
            i2 = (r + 1) * cols + c
            i3 = i2 + 1
            tris.append([i0, i1, i2])
            tris.append([i1, i3, i2])
    return np.array(tris, dtype=np.int32)


_GRID_NORM = _build_grid(MESH_COLS, MESH_ROWS)
_TRIANGLES = _triangulate_grid(MESH_COLS, MESH_ROWS)


# ── direct landmark-driven vertex placement ──────────────────────────

def _compute_dst_vertices(
    landmarks: Dict[str, Tuple[float, float]],
    grid_norm: np.ndarray,
) -> np.ndarray:
    """Map each normalised (u, v) vertex directly to body-space pixels.

    Simple proportional mapping: the garment rectangle [0,1]x[0,1] is
    stretched to a body trapezoid defined by shoulder and hip landmarks.
    The garment's own proportions handle the rest — the neckline, shoulders,
    and hem naturally land in the right places.
    """
    ls = np.array(landmarks["left_shoulder"], dtype=np.float64)
    rs = np.array(landmarks["right_shoulder"], dtype=np.float64)
    lh = np.array(landmarks["left_hip"], dtype=np.float64)
    rh = np.array(landmarks["right_hip"], dtype=np.float64)

    neck_mid = (ls + rs) / 2.0
    hip_mid = (lh + rh) / 2.0
    torso_h = max(hip_mid[1] - neck_mid[1], 1.0)
    shoulder_w = rs[0] - ls[0]
    hip_w = rh[0] - lh[0]

    # ── Vertical: simple linear stretch ───────────────────────────────
    # body_top chosen so garment neckline (v=0.08) lands at neck level
    # body_bottom chosen so garment waist (v=0.88) lands below hips
    body_top = neck_mid[1] - torso_h * 0.15
    body_bottom = hip_mid[1] + torso_h * 0.35
    body_h = body_bottom - body_top

    u = grid_norm[:, 0]
    v = grid_norm[:, 1]

    body_y = body_top + v * body_h

    # ── Horizontal: body trapezoid (wider at shoulders, varies at hips) ─
    pad = 0.35
    top_left  = ls[0] - shoulder_w * pad
    top_right = rs[0] + shoulder_w * pad
    bot_left  = lh[0] - hip_w * pad
    bot_right = rh[0] + hip_w * pad

    # Interpolate left/right edges from top to bottom
    left_x  = top_left  * (1.0 - v) + bot_left  * v
    right_x = top_right * (1.0 - v) + bot_right * v

    body_x = left_x + u * (right_x - left_x)

    return np.column_stack([body_x, body_y])


def _apply_elbow_pull(
    dst_verts: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    grid_norm: np.ndarray,
) -> None:
    """Pull sleeve-area vertices toward elbows for arm tracking."""
    u = grid_norm[:, 0]
    v = grid_norm[:, 1]

    le = landmarks.get("left_elbow")
    re = landmarks.get("right_elbow")

    if le is not None:
        le_arr = np.array(le, dtype=np.float64)
        # Gaussian weight: strong at left edge (u~0) and mid-height (v~0.35)
        w_u = np.exp(-((u / 0.12) ** 2))
        w_v = np.exp(-(((v - 0.35) / 0.15) ** 2))
        pull = w_u * w_v * 0.35
        dst_verts[:, 0] += pull * (le_arr[0] - dst_verts[:, 0])
        dst_verts[:, 1] += pull * (le_arr[1] - dst_verts[:, 1])

    if re is not None:
        re_arr = np.array(re, dtype=np.float64)
        w_u = np.exp(-(((1.0 - u) / 0.12) ** 2))
        w_v = np.exp(-(((v - 0.35) / 0.15) ** 2))
        pull = w_u * w_v * 0.35
        dst_verts[:, 0] += pull * (re_arr[0] - dst_verts[:, 0])
        dst_verts[:, 1] += pull * (re_arr[1] - dst_verts[:, 1])


def _apply_silhouette_conform(
    dst_verts: np.ndarray,
    person_mask: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    grid_norm: np.ndarray,
) -> None:
    """Pull garment vertices that land outside the body silhouette inward.

    For each mesh row, find the left/right body edges from the person mask.
    Any vertex outside those edges is pulled inward (with a small margin
    for natural fabric overhang).  This makes the garment conform to the
    actual body shape at every vertical level — waist, chest, abdomen.
    """
    fh, fw = person_mask.shape[:2]
    pm_bin = (person_mask > 0.45).astype(np.uint8)
    beta = 0.45  # pull strength

    for row in range(MESH_ROWS):
        row_start = row * MESH_COLS
        row_y = int(np.clip(
            np.mean(dst_verts[row_start:row_start + MESH_COLS, 1]), 0, fh - 1
        ))

        row_data = pm_bin[row_y, :]
        fg_cols = np.flatnonzero(row_data)
        if fg_cols.size < 5:
            continue
        body_left = float(fg_cols[0])
        body_right = float(fg_cols[-1])
        body_w = body_right - body_left
        margin = body_w * 0.05  # allow 5% overhang

        for c in range(MESH_COLS):
            vi = row_start + c
            vx = dst_verts[vi, 0]
            # Pull inward if vertex is beyond body edge + margin
            if vx < body_left - margin:
                dst_verts[vi, 0] += beta * (body_left - margin - vx)
            elif vx > body_right + margin:
                dst_verts[vi, 0] -= beta * (vx - body_right - margin)


def _apply_silhouette_hem(
    dst_verts: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    person_mask: np.ndarray,
    hem_smoother: Optional[HemSmoother],
) -> None:
    """Adjust bottom row of mesh to follow the person silhouette hem."""
    from .silhouette import _torso_person_binary, sample_person_hem

    tb = _torso_person_binary(person_mask, landmarks)
    if tb is None:
        return

    n_samples = MESH_COLS
    dst_hem = sample_person_hem(tb, landmarks, n_samples)
    if dst_hem is None:
        return
    if hem_smoother is not None:
        dst_hem = hem_smoother.smooth(dst_hem)

    beta = float(config.SILHOUETTE_HEM_BLEND)
    bottom_start = (MESH_ROWS - 1) * MESH_COLS
    for i in range(min(MESH_COLS, dst_hem.shape[0])):
        vi = bottom_start + i
        old = dst_verts[vi].copy()
        dst_verts[vi][0] = (1.0 - beta) * old[0] + beta * dst_hem[i, 0]
        dst_verts[vi][1] = (1.0 - beta) * old[1] + beta * dst_hem[i, 1]


# ── per-triangle affine warp ─────────────────────────────────────────

def _warp_triangle(src_img, dst_img, src_tri, dst_tri,
                   mask_src=None, mask_dst=None):
    """Warp one triangle from src_img into dst_img (in-place)."""
    sr = cv2.boundingRect(np.float32([src_tri]))
    dr = cv2.boundingRect(np.float32([dst_tri]))

    sh, sw = src_img.shape[:2]
    dh, dw = dst_img.shape[:2]

    sx0 = max(sr[0], 0); sy0 = max(sr[1], 0)
    sx1 = min(sr[0] + sr[2], sw); sy1 = min(sr[1] + sr[3], sh)
    dx0 = max(dr[0], 0); dy0 = max(dr[1], 0)
    dx1 = min(dr[0] + dr[2], dw); dy1 = min(dr[1] + dr[3], dh)

    sw2 = sx1 - sx0; sh2 = sy1 - sy0
    dw2 = dx1 - dx0; dh2 = dy1 - dy0
    if sw2 <= 0 or sh2 <= 0 or dw2 <= 0 or dh2 <= 0:
        return

    src_tri_l = src_tri - np.float32([sx0, sy0])
    dst_tri_l = dst_tri - np.float32([dx0, dy0])

    src_patch = src_img[sy0:sy1, sx0:sx1]
    if src_patch.size == 0:
        return

    M = cv2.getAffineTransform(np.float32(src_tri_l), np.float32(dst_tri_l))

    warped_patch = cv2.warpAffine(
        src_patch, M, (dw2, dh2),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    tri_mask = np.zeros((dh2, dw2), dtype=np.uint8)
    cv2.fillConvexPoly(tri_mask, np.int32(dst_tri_l), 255)
    tri_f = tri_mask[:, :, np.newaxis].astype(np.float32) / 255.0

    roi = dst_img[dy0:dy1, dx0:dx1]
    if roi.shape[:2] != warped_patch.shape[:2]:
        return
    roi[:] = (roi.astype(np.float32) * (1.0 - tri_f)
              + warped_patch.astype(np.float32) * tri_f).astype(np.uint8)

    if mask_src is not None and mask_dst is not None:
        mp = mask_src[sy0:sy1, sx0:sx1]
        if mp.size == 0:
            return
        wmp = cv2.warpAffine(mp, M, (dw2, dh2),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mr = mask_dst[dy0:dy1, dx0:dx1]
        if mr.shape[:2] == wmp.shape[:2]:
            t1 = tri_mask.astype(np.float32) / 255.0
            mr[:] = (mr.astype(np.float32) * (1.0 - t1)
                     + wmp.astype(np.float32) * t1).astype(np.uint8)


# ── public API ───────────────────────────────────────────────────────

def mesh_warp(
    garment: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    frame_shape: Tuple[int, int, int],
    person_mask: Optional[np.ndarray] = None,
    hem_smoother: Optional[HemSmoother] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp *garment* onto the body using triangle-mesh warping.

    Drop-in replacement for ``tps_warp``.
    Returns (warped_bgr, mask_float32) at frame resolution.
    """
    fh, fw = frame_shape[:2]

    if garment.ndim == 3 and garment.shape[2] == 4:
        garment_bgr = garment[:, :, :3]
    else:
        garment_bgr = garment
    gh, gw = garment_bgr.shape[:2]

    garment_mask_f = generate_garment_mask(garment)
    mask_u8 = (garment_mask_f > 0.5).astype(np.uint8) * 255

    # Source vertices: normalised grid -> garment pixel coords
    src_verts = _GRID_NORM.copy()
    src_verts[:, 0] *= (gw - 1)
    src_verts[:, 1] *= (gh - 1)

    # Destination vertices: directly from landmarks
    dst_verts = _compute_dst_vertices(landmarks, _GRID_NORM)

    # Elbow pull for sleeve tracking
    _apply_elbow_pull(dst_verts, landmarks, _GRID_NORM)

    # Silhouette-based body conforming: pull garment edges to match body outline
    if person_mask is not None and config.USE_SILHOUETTE:
        _apply_silhouette_conform(dst_verts, person_mask, landmarks, _GRID_NORM)
        _apply_silhouette_hem(dst_verts, landmarks, person_mask, hem_smoother)

    if config.DEBUG_OVERLAY:
        DEBUG_INFO["mesh_src"] = src_verts.copy()
        DEBUG_INFO["mesh_dst"] = dst_verts.copy()
        DEBUG_INFO["triangles"] = _TRIANGLES.copy()
        DEBUG_INFO["landmarks"] = landmarks

    # Warp each triangle
    dst_bgr = np.full((fh, fw, 3), 255, dtype=np.uint8)
    dst_mask = np.zeros((fh, fw), dtype=np.uint8)

    for tri_idx in _TRIANGLES:
        s_tri = src_verts[tri_idx].astype(np.float32)
        d_tri = dst_verts[tri_idx].astype(np.float32)
        area = abs(np.cross(d_tri[1] - d_tri[0], d_tri[2] - d_tri[0]))
        if area < 1.0:
            continue
        _warp_triangle(garment_bgr, dst_bgr, s_tri, d_tri, mask_u8, dst_mask)

    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dst_mask = cv2.erode(dst_mask, erode_kernel, iterations=1)
    mask_out = cv2.GaussianBlur(
        dst_mask, (0, 0), config.MASK_BLUR_SIGMA,
    ).astype(np.float32) / 255.0

    return dst_bgr, mask_out
