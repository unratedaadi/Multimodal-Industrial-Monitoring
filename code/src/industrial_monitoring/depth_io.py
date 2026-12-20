"""Metric depth loading. PNG values need an explicit units-per-count factor."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image


def read_depth(path: Path, meters_per_unit: float = 1.0) -> np.ndarray:
    if not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("meters_per_unit must be positive and finite")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        raw = np.load(path, allow_pickle=False)
    elif suffix in {".png", ".tif", ".tiff"}:
        with Image.open(path) as image:
            raw = np.asarray(image)
    else:
        raise ValueError("depth must be .npy, .png or .tif")
    if raw.ndim != 2 or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("depth must be a 2D numeric array")
    depth = np.asarray(raw, dtype=np.float32) * meters_per_unit
    depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
    if not np.isfinite(depth).any():
        raise ValueError("no valid depth measurements")
    return depth
