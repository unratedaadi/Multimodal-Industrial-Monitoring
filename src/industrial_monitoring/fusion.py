"""Transparent RGB/depth fusion baselines. Calibration parameters come from training data."""
import numpy as np


def late_fusion(rgb_score: float, depth_score: float, rgb_scale: float, depth_scale: float, rgb_weight: float = .5) -> float:
    if rgb_scale <= 0 or depth_scale <= 0 or not 0 <= rgb_weight <= 1:
        raise ValueError("invalid calibration scale or weight")
    return float(rgb_weight * rgb_score / rgb_scale + (1 - rgb_weight) * depth_score / depth_scale)


def early_fusion_features(rgb_features: np.ndarray, depth_features: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb_features)
    depth = np.asarray(depth_features)
    if rgb.shape[:-1] != depth.shape[:-1] or rgb.ndim < 2:
        raise ValueError("feature grids must align")
    return np.concatenate((rgb, depth), axis=-1)
