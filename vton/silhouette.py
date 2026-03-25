"""Silhouette-driven control points for TPS: map template hem to live hem.

Uses person segmentation + pose torso ROI so hem samples follow the visible
shirt / torso outline instead of falling to the feet.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from . import config


def torso_roi_mask(
    landmarks: Dict[str, Tuple[float, float]],
    fh: int,
    fw: int,
) -> np.ndarray:
    """Binary mask (uint8 0/255) limiting segmentation to upper torso."""
    ls = landmarks["left_shoulder"]
    rs = landmarks["right_shoulder"]
    lh = landmarks["left_hip"]
    rh = landmarks["right_hip"]
    shoulder_w = abs(rs[0] - ls[0])
    mid_sh = (ls[1] + rs[1]) * 0.5
    mid_hip = (lh[1] + rh[1]) * 0.5
    torso_h = max(mid_hip - mid_sh, 1.0)

    y_top = int(mid_sh - 0.18 * torso_h)
    y_bot = int(mid_hip + config.SILHOUETTE_HEM_DROP * torso_h)
    x0 = int(min(ls[0], lh[0]) - config.SILHOUETTE_TORSO_PAD_X * shoulder_w)
    x1 = int(max(rs[0], rh[0]) + config.SILHOUETTE_TORSO_PAD_X * shoulder_w)

    roi = np.zeros((fh, fw), dtype=np.uint8)
    cv2.rectangle(
        roi,
        (max(0, x0), max(0, y_top)),
        (min(fw - 1, x1), min(fh - 1, y_bot)),
        255,
        thickness=-1,
    )
    return roi


def _torso_person_binary(
    person_mask: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
) -> Optional[np.ndarray]:
    """(H, W) uint8 0/255 person & torso intersection."""
    fh, fw = person_mask.shape[:2]
    pm = (person_mask > config.SILHOUETTE_MASK_THRESH).astype(np.uint8) * 255
    roi = torso_roi_mask(landmarks, fh, fw)
    m = cv2.bitwise_and(pm, roi)
    if int(m.sum()) < config.SILHOUETTE_MIN_FOREGROUND:
        return None
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    return m


def sample_person_hem(
    torso_bin: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    n: int,
) -> Optional[np.ndarray]:
    """Sample ``n`` hem points (x, y) along the bottom of *torso_bin* (left→right)."""
    fh, fw = torso_bin.shape[:2]
    ls, rs = landmarks["left_shoulder"], landmarks["right_shoulder"]
    lh, rh = landmarks["left_hip"], landmarks["right_hip"]
    shoulder_w = max(abs(rs[0] - ls[0]), 8.0)
    x_min = float(min(ls[0], lh[0]) - 0.22 * shoulder_w)
    x_max = float(max(rs[0], rh[0]) + 0.22 * shoulder_w)
    x_min = max(1.0, min(x_min, fw - 3))
    x_max = max(x_min + 4.0, min(x_max, fw - 2))

    xs = np.linspace(x_min, x_max, n, dtype=np.float64)
    pts: list[list[float]] = []
    for x in xs:
        xi = int(np.clip(round(x), 0, fw - 1))
        col = torso_bin[:, xi] > 127
        ys = np.flatnonzero(col)
        if ys.size == 0:
            continue
        y = float(ys.max())
        pts.append([float(x), y])

    if len(pts) < max(3, n // 2):
        return None
    arr = np.asarray(pts, dtype=np.float64)
    # Resample to exactly n along arc length if we got extras/misses
    if arr.shape[0] != n:
        t_old = np.linspace(0, 1, arr.shape[0])
        t_new = np.linspace(0, 1, n)
        arr = np.column_stack([
            np.interp(t_new, t_old, arr[:, 0]),
            np.interp(t_new, t_old, arr[:, 1]),
        ])
    return arr


def sample_template_hem_affine(
    garment_mask_f: np.ndarray,
    gw: int,
    gh: int,
    scale_x: float,
    scale_y: float,
    tx: float,
    ty: float,
    n: int,
) -> Optional[np.ndarray]:
    """Bottom boundary of template garment → affine frame coordinates (n, 2)."""
    mask = garment_mask_f > 0.5
    if not mask.any():
        return None

    xs_frac = np.linspace(0.18, 0.82, n, dtype=np.float64)
    pts: list[list[float]] = []
    for xf in xs_frac:
        xg = int(np.clip(round(xf * (gw - 1)), 0, gw - 1))
        col = mask[:, xg]
        ys = np.flatnonzero(col)
        if ys.size == 0:
            yg = gh - 1
        else:
            yg = int(ys.max())
        xa = xf * gw * scale_x + tx
        ya = yg * scale_y + ty
        pts.append([xa, ya])
    return np.asarray(pts, dtype=np.float64)


class HemSmoother:
    """EMA on stacked hem destination points for temporal stability."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self._prev: Optional[np.ndarray] = None

    def smooth(self, pts: np.ndarray) -> np.ndarray:
        if self._prev is None or self._prev.shape != pts.shape:
            self._prev = pts.copy()
            return pts
        out = self.alpha * pts + (1.0 - self.alpha) * self._prev
        self._prev = out.copy()
        return out

    def reset(self) -> None:
        self._prev = None


def silhouette_hem_adjustment(
    garment_mask_f: np.ndarray,
    gw: int,
    gh: int,
    scale_x: float,
    scale_y: float,
    tx: float,
    ty: float,
    person_mask: np.ndarray,
    landmarks: Dict[str, Tuple[float, float]],
    hem_smoother: Optional[HemSmoother],
    dst_pts: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Silhouette refines only the **hem centre** destination (last row of *dst_pts*).

    Stacking many extra hem pairs into TPS caused fold / tear artifacts (garment
    fragments at face + hips).  We keep 6 landmark anchors and n‑sample the
    live hem to get a stable mean Y and X; blend that into ``dst_pts[-1]``.
    Returns ``(src_centre, dst_centre)`` in frame space for debug, or *None*.
    """
    if not config.USE_SILHOUETTE:
        return None
    tb = _torso_person_binary(person_mask, landmarks)
    if tb is None:
        return None
    n = config.SILHOUETTE_HEM_SAMPLES
    dst_hem = sample_person_hem(tb, landmarks, n)
    if dst_hem is None:
        return None
    if hem_smoother is not None:
        dst_hem = hem_smoother.smooth(dst_hem)

    hem_y = float(np.median(dst_hem[:, 1]))
    hem_x = float(np.median(dst_hem[:, 0]))

    lh = landmarks["left_hip"][1]
    rh = landmarks["right_hip"][1]
    hip_y_ref = max(lh, rh)
    neck_y = (landmarks["left_shoulder"][1] + landmarks["right_shoulder"][1]) * 0.5
    if hem_y < hip_y_ref + 2.0:
        hem_y = hip_y_ref + 2.0
    if hem_y < neck_y + 30.0:
        return None

    beta = float(config.SILHOUETTE_HEM_BLEND)
    old = dst_pts[-1].copy()
    blended = old.copy()
    blended[0] = (1.0 - beta) * old[0] + beta * hem_x
    blended[1] = (1.0 - beta) * old[1] + beta * hem_y
    dst_pts[-1] = blended

    src_row = sample_template_hem_affine(
        garment_mask_f, gw, gh, scale_x, scale_y, tx, ty, n,
    )
    if src_row is None:
        dst_pts[-1] = old
        return None
    src_mid = src_row[len(src_row) // 2]
    return src_mid, blended
