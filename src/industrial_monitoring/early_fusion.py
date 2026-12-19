"""Pixel-level RGB/depth feature fusion trained on aligned, labelled images."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .fusion import early_fusion_features


class PixelFusion:
    """Supervised baseline; requires pixel masks and aligned feature grids.

    Fit only on training groups. Validation sets the decision threshold; test is held out.
    """
    def __init__(self, seed: int = 42):
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
        self.fitted = False

    def fit(self, rgb_grids: list[np.ndarray], depth_grids: list[np.ndarray], masks: list[np.ndarray]):
        if not rgb_grids or len(rgb_grids) != len(depth_grids) or len(rgb_grids) != len(masks):
            raise ValueError("aligned RGB, depth and mask lists required")
        features, labels = [], []
        for rgb, depth, mask in zip(rgb_grids, depth_grids, masks, strict=True):
            joined = early_fusion_features(rgb, depth)
            truth = np.asarray(mask)
            if truth.shape != joined.shape[:2] or not np.isin(truth, [0, 1]).all():
                raise ValueError("binary mask must align with features")
            if not np.isfinite(joined).all():
                raise ValueError("nonfinite features")
            features.append(joined.reshape(-1, joined.shape[-1]))
            labels.append(truth.ravel().astype(int))
        x, y = np.concatenate(features), np.concatenate(labels)
        if len(np.unique(y)) != 2:
            raise ValueError("training masks must include normal and defect pixels")
        self.classifier.fit(self.scaler.fit_transform(x), y)
        self.fitted = True
        return self

    def predict_map(self, rgb_grid: np.ndarray, depth_grid: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise ValueError("fusion model is not fitted")
        joined = early_fusion_features(rgb_grid, depth_grid)
        shape = joined.shape[:2]
        scores = self.classifier.predict_proba(self.scaler.transform(joined.reshape(-1, joined.shape[-1])))[:, 1]
        return scores.reshape(shape)
