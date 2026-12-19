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


def aupro(masks, heatmaps, max_fpr: float = .3, steps: int = 200) -> float | None:
    """Area under per-region overlap versus false-positive rate, normalized to max_fpr.

    Returns None when there are no defect regions or no normal pixels. AUPRO is
    computed over the supplied held-out set; threshold selection is not fitted here.
    """
    from scipy.ndimage import label

    if not 0 < max_fpr <= 1 or steps < 2 or len(masks) != len(heatmaps) or not masks:
        raise ValueError("invalid AUPRO inputs")
    truth = [np.asarray(mask, dtype=bool) for mask in masks]
    maps = [np.asarray(heatmap, dtype=float) for heatmap in heatmaps]
    if any(mask.ndim != 2 or mask.shape != amap.shape or not np.isfinite(amap).all()
           for mask, amap in zip(truth, maps, strict=True)):
        raise ValueError("masks and heatmaps must be aligned finite 2D arrays")
    regions = []
    for index, mask in enumerate(truth):
        components, count = label(mask)
        regions.extend((index, components == component) for component in range(1, count + 1))
    normal_count = sum((~mask).sum() for mask in truth)
    if not regions or normal_count == 0:
        return None
    values = np.concatenate([amap.ravel() for amap in maps])
    thresholds = np.r_[np.inf, np.quantile(values, np.linspace(1, 0, steps)), -np.inf]
    points = []
    for threshold in thresholds:
        predicted = [amap >= threshold for amap in maps]
        fpr = sum(np.count_nonzero(pred & ~mask) for pred, mask in zip(predicted, truth, strict=True)) / normal_count
        pro = float(np.mean([np.count_nonzero(predicted[index] & region) / region.sum()
                             for index, region in regions]))
        points.append((fpr, pro))
    points.sort()
    # At equal FPR retain the best overlap; this gives the upper monotone envelope.
    unique_fpr, best_pro = [], []
    for fpr, pro in points:
        if unique_fpr and fpr == unique_fpr[-1]:
            best_pro[-1] = max(best_pro[-1], pro)
        else:
            unique_fpr.append(fpr)
            best_pro.append(pro)
    envelope = np.maximum.accumulate(best_pro)
    grid = np.r_[np.array(unique_fpr)[np.array(unique_fpr) < max_fpr], max_fpr]
    overlaps = np.interp(grid, unique_fpr, envelope)
    return float(np.trapezoid(overlaps, grid) / max_fpr)
