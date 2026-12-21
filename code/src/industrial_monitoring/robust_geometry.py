"""Normal-only, per-pixel robust Z reference for registered XYZ scans."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
from scipy.ndimage import median_filter

from .geometry import geometry_score
from .mvtec3d import xyz_to_depth


@dataclass
class RobustZReference:
    median: np.ndarray
    scale: np.ndarray
    train_count: int
    floor: float
    median_filter_size: int = 3
    image_quantile: float = 0.95

    @classmethod
    def fit(cls, paths: list[Path], *, max_samples: int = 32) -> "RobustZReference":
        if not paths or max_samples < 2:
            raise ValueError("at least two normal scans are required")
        scans = [xyz_to_depth(path) for path in paths[:max_samples]]
        if len({scan.shape for scan in scans}) != 1:
            raise ValueError("normal scans must have identical registered shapes")
        stack = np.stack(scans)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            median = np.nanmedian(stack, axis=0)
            absolute = np.abs(stack - median)
            mad = np.nanmedian(absolute, axis=0)
            floor = float(np.nanmedian(absolute))
        if not np.isfinite(floor) or floor <= 0:
            positive = absolute[np.isfinite(absolute) & (absolute > 0)]
            floor = float(np.median(positive)) if positive.size else 1e-6
        floor = max(floor, 1e-6)
        scale = 1.4826 * np.maximum(mad, floor)
        median = np.where(np.isfinite(median), median, 0).astype(np.float32)
        scale = np.where(np.isfinite(scale), scale, 1.4826 * floor).astype(np.float32)
        return cls(median, scale, len(scans), floor)

    def predict(self, path: Path) -> tuple[float, np.ndarray]:
        depth = xyz_to_depth(path)
        if depth.shape != self.median.shape:
            raise ValueError("XYZ scan shape differs from normal reference")
        valid = np.isfinite(depth) & (depth > 0) & (self.median > 0)
        if not valid.any():
            raise ValueError("no valid overlapping Z pixels")
        anomaly = np.zeros(depth.shape, dtype=np.float32)
        anomaly[valid] = np.abs(depth[valid] - self.median[valid]) / self.scale[valid]
        if self.median_filter_size > 1:
            anomaly = median_filter(anomaly, size=self.median_filter_size)
        anomaly[~valid] = 0
        return geometry_score(anomaly, self.image_quantile), anomaly

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, median=self.median, scale=self.scale,
                            train_count=self.train_count, floor=self.floor,
                            median_filter_size=self.median_filter_size,
                            image_quantile=self.image_quantile)

    @classmethod
    def load(cls, path: Path) -> "RobustZReference":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["median"], data["scale"], int(data["train_count"]),
                       float(data["floor"]), int(data["median_filter_size"]),
                       float(data["image_quantile"]))
