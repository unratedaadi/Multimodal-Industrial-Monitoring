"""Simple reference-depth residual baseline, for aligned product poses."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import median_filter


def depth_residual(depth: np.ndarray, reference: np.ndarray, median_filter_size: int = 3) -> np.ndarray:
    """Absolute depth deviation in input units; zero-valued pixels are invalid."""
    depth = np.asarray(depth, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if depth.ndim != 2 or depth.shape != reference.shape or median_filter_size < 1:
        raise ValueError("depth and reference must be equal 2D arrays")
    valid = np.isfinite(depth) & np.isfinite(reference) & (depth > 0) & (reference > 0)
    if not valid.any():
        raise ValueError("no valid overlapping depth pixels")
    residual = np.zeros_like(depth)
    residual[valid] = np.abs(depth[valid] - reference[valid])
    if median_filter_size > 1:
        residual = median_filter(residual, size=median_filter_size)
    residual[~valid] = 0
    return residual


def geometry_score(map_: np.ndarray, quantile: float = .95) -> float:
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0, 1]")
    return float(np.quantile(map_, quantile))


def depth_to_pointcloud(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float):
    """Convert a metric depth image to Open3D points with pinhole intrinsics."""
    import open3d as o3d
    if fx <= 0 or fy <= 0:
        raise ValueError("focal lengths must be positive")
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("depth must be 2D")
    y, x = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    points = np.column_stack(((x[valid] - cx) * z / fx, (y[valid] - cy) * z / fy, z))
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    return cloud
