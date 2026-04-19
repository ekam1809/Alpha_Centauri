"""Garment template presets: flatlay (HRVITON-style) vs catalog (centred packshot).

``detect_garment_preset`` picks a default from the file path; the main loop can
override with key ``t``. See ``config.GARMENT_CATALOG_*`` markers."""

from __future__ import annotations

import os
from typing import List, Tuple

from . import config

PresetName = str  # "flatlay" | "catalog"


def detect_garment_preset(path: str) -> PresetName:
    """Return ``\"catalog\"`` or ``\"flatlay\"`` from *path*."""
    norm = os.path.normpath(path)
    parts = norm.split(os.sep)
    cat_dir = config.GARMENT_CATALOG_DIR_NAME.lower()
    if any(p.lower() == cat_dir for p in parts):
        return "catalog"
    base = os.path.basename(norm).lower()
    for marker in config.GARMENT_CATALOG_NAME_MARKERS:
        if marker.lower() in base:
            return "catalog"
    return "flatlay"


def control_points_for_preset(preset: PresetName) -> List[Tuple[float, float]]:
    if preset == "catalog":
        return list(config.GARMENT_CONTROL_POINTS_CATALOG)
    return list(config.GARMENT_CONTROL_POINTS)
