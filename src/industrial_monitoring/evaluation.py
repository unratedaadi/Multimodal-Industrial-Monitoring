"""Research metrics. Undefined metrics are returned as None."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support


def classification_metrics(labels, scores, threshold: float) -> dict:
    truth = np.asarray(labels, dtype=int)
    values = np.asarray(scores, dtype=float)
    if truth.ndim != 1 or values.shape != truth.shape or not np.isfinite(values).all() or not np.isin(truth, [0, 1]).all():
        raise ValueError("invalid labels or scores")
    if len(truth) == 0:
        raise ValueError("empty evaluation")
    predictions = (values >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predictions, average="binary", zero_division=0)
    return {"n": len(truth), "auroc": float(roc_auc_score(truth, values)) if len(np.unique(truth)) == 2 else None,
            "precision": float(precision), "recall": float(recall), "f1": float(f1), "threshold": float(threshold)}


def pixel_auroc(masks, heatmaps) -> float | None:
    truth = np.concatenate([np.asarray(mask, dtype=bool).ravel() for mask in masks])
    scores = np.concatenate([np.asarray(heatmap, dtype=float).ravel() for heatmap in heatmaps])
    if truth.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("mask/heatmap mismatch")
    return float(roc_auc_score(truth, scores)) if len(np.unique(truth)) == 2 else None
