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


def available_score_fusion(rgb_score: float | None, depth_score: float | None,
                           rgb_scale: float, depth_scale: float, rgb_weight: float = .5) -> tuple[float, dict[str, float]]:
    """Return calibrated score and actual modality contributions.

    Missing inputs are excluded and remaining weights are renormalized. This is
    a deterministic fallback, not a validated missing-modality robustness result.
    """
    if rgb_scale <= 0 or depth_scale <= 0 or not 0 <= rgb_weight <= 1:
        raise ValueError("invalid calibration scale or weight")
    available = {}
    if rgb_score is not None:
        if not np.isfinite(rgb_score): raise ValueError("nonfinite RGB score")
        available["rgb"] = (float(rgb_score) / rgb_scale, rgb_weight)
    if depth_score is not None:
        if not np.isfinite(depth_score): raise ValueError("nonfinite depth score")
        available["depth"] = (float(depth_score) / depth_scale, 1 - rgb_weight)
    if not available:
        raise ValueError("at least one modality required")
    total = sum(weight for _, weight in available.values())
    if total <= 0:
        raise ValueError("available modality has zero weight")
    contributions = {name: value * weight / total for name, (value, weight) in available.items()}
    return sum(contributions.values()), contributions
