"""Group-safe RGB/depth comparison from precomputed, calibrated scores."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .evaluation import classification_metrics
from .fusion import late_fusion


def evaluate_score_table(path: Path, output: Path) -> dict:
    """CSV-free JSONL table keeps score provenance explicit; no scores are invented."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty score table")
    required = {"event_id", "batch_id", "split", "label", "rgb_score", "depth_score"}
    if any(not required <= row.keys() for row in rows):
        raise ValueError("missing score fields")
    if len({row["event_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate events")
    groups: dict[str, str] = {}
    for row in rows:
        if row["split"] not in {"validation", "test"} or type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError("invalid split or label")
        old = groups.setdefault(row["batch_id"], row["split"])
        if old != row["split"]:
            raise ValueError("batch leakage")
    validation = [row for row in rows if row["split"] == "validation"]
    test = [row for row in rows if row["split"] == "test"]
    if not validation or not test:
        raise ValueError("validation and test both required")
    if any(not np.isfinite(float(row[key])) for row in rows for key in ("rgb_score", "depth_score")):
        raise ValueError("nonfinite scores")
    scales = {key: float(np.quantile([row[key] for row in validation], .95)) for key in ("rgb_score", "depth_score")}
    if any(not np.isfinite(value) or value <= 0 for value in scales.values()):
        raise ValueError("nonpositive calibration scale")
    def scores(subset, key):
        return [float(row[key]) / scales[key] for row in subset]
    for row in rows:
        row["fused_score"] = late_fusion(float(row["rgb_score"]), float(row["depth_score"]), scales["rgb_score"], scales["depth_score"])
    result = {"calibration_scales": scales, "test_batches": sorted({row["batch_id"] for row in test}), "methods": {}}
    for method in ("rgb_score", "depth_score", "fused_score"):
        calibration = [row[method] if method == "fused_score" else row[method] / scales[method] for row in validation]
        threshold = float(np.quantile(calibration, .95))
        values = [row[method] if method == "fused_score" else row[method] / scales[method] for row in test]
        result["methods"][method] = classification_metrics([row["label"] for row in test], values, threshold)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result
