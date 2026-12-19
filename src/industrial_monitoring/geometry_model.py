"""Normal-reference depth detector for registered products of one type/pose."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .depth_io import read_depth
from .geometry import depth_residual, geometry_score


@dataclass
class ReferenceDepthModel:
    reference: np.ndarray
    meters_per_unit: float
    product_type: str
    median_filter_size: int = 3
    quantile: float = .95

    @classmethod
    def fit(cls, paths: list[Path], product_type: str, meters_per_unit: float = 1.0, median_filter_size: int = 3, quantile: float = .95):
        if not paths or not product_type.strip():
            raise ValueError("normal depth paths and product type required")
        arrays = [read_depth(path, meters_per_unit) for path in paths]
        if len({a.shape for a in arrays}) != 1:
            raise ValueError("normal depths must have identical registered shape")
        stack = np.stack(arrays)
        valid = np.isfinite(stack)
        counts = valid.sum(axis=0)
        if not np.all(counts):
            raise ValueError("every reference pixel needs a valid normal measurement")
        # nanmedian is robust to isolated invalid sensor readings.
        reference = np.nanmedian(stack, axis=0).astype(np.float32)
        return cls(reference, meters_per_unit, product_type, median_filter_size, quantile)

    def predict(self, path: Path) -> tuple[float, np.ndarray]:
        depth = read_depth(path, self.meters_per_unit)
        anomaly = depth_residual(depth, self.reference, self.median_filter_size)
        return geometry_score(anomaly, self.quantile), anomaly

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, reference=self.reference, meters_per_unit=self.meters_per_unit,
                            product_type=self.product_type, median_filter_size=self.median_filter_size, quantile=self.quantile)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["reference"], float(data["meters_per_unit"]), str(data["product_type"]),
                       int(data["median_filter_size"]), float(data["quantile"]))
