"""Summarize frozen public test scores with stratified bootstrap uncertainty."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(scores: list[dict], methods: tuple[str, ...], *, repeats: int = 2000, seed: int = 42) -> dict:
    if repeats < 2:
        raise ValueError("at least two bootstrap repeats required")
    test = [row for row in scores if row.get("split", "test") == "test"]
    labels = np.asarray([row["label"] for row in test], dtype=int)
    if len(set(labels)) != 2:
        raise ValueError("test set must contain both normal and defective samples")
    good = np.flatnonzero(labels == 0)
    bad = np.flatnonzero(labels == 1)
    rng = np.random.default_rng(seed)
    draws = [np.concatenate((rng.choice(good, len(good)), rng.choice(bad, len(bad))))
             for _ in range(repeats)]
    result = {"n_test": len(test), "n_good": len(good), "n_defective": len(bad),
              "bootstrap": {"type": "stratified image resampling", "repeats": repeats, "seed": seed},
              "methods": {}}
    replicates_by_method = {}
    auc_by_method = {}
    for method in methods:
        values = np.asarray([row[method] for row in test], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite {method} scores")
        auc = float(roc_auc_score(labels, values))
        replicates = np.asarray([roc_auc_score(labels[idx], values[idx]) for idx in draws])
        auc_by_method[method] = auc
        replicates_by_method[method] = replicates
        result["methods"][method] = {
            "image_auroc": auc,
            "bootstrap_95_percentile_interval": [float(x) for x in np.quantile(replicates, [0.025, 0.975])],
        }
    result["paired_image_auroc_differences"] = {}
    for left, right in (("late_fusion", "rgb"), ("robust_z", "depth")):
        if left in methods and right in methods:
            delta = replicates_by_method[left] - replicates_by_method[right]
            result["paired_image_auroc_differences"][f"{left}_minus_{right}"] = {
                "estimate": auc_by_method[left] - auc_by_method[right],
                "bootstrap_95_percentile_interval": [float(x) for x in np.quantile(delta, [0.025, 0.975])],
            }
    return result


def defect_recall(scores: list[dict], thresholds: dict[str, float]) -> dict:
    grouped = defaultdict(list)
    for row in scores:
        if row.get("split", "test") == "test" and row["label"] == 1:
            grouped[row["defect_type"]].append(row)
    return {defect: {method: {"n": len(rows),
                               "recall": sum(row[method] >= threshold for row in rows) / len(rows)}
                     for method, threshold in thresholds.items()}
            for defect, rows in sorted(grouped.items())}


def run(original: Path, robust: Path, output: Path) -> dict:
    original_rows = read_jsonl(original / "scores.jsonl")
    robust_rows = read_jsonl(robust / "scores.jsonl")
    robust_by_key = {(row["defect_type"], row["sample_id"]): row for row in robust_rows}
    test_keys = {(row["defect_type"], row["sample_id"]) for row in original_rows if row["split"] == "test"}
    n_original_test = sum(row["split"] == "test" for row in original_rows)
    if (test_keys != set(robust_by_key) or len(test_keys) != n_original_test
            or len(robust_by_key) != len(robust_rows)):
        raise ValueError("robust and original test samples differ")
    combined = []
    for row in original_rows:
        if row["split"] != "test":
            continue
        robust_row = robust_by_key[(row["defect_type"], row["sample_id"])]
        if row["label"] != robust_row["label"]:
            raise ValueError("test labels differ")
        combined.append({**row, "robust_z": robust_row["score"]})
    methods = ("rgb", "depth", "late_fusion", "early_fusion", "robust_z")
    report = summarize(combined, methods)
    original_report = json.loads((original / "report.json").read_text())
    robust_report = json.loads((robust / "report.json").read_text())
    thresholds = {method: original_report["metrics"][method]["threshold"] for method in methods[:-1]}
    thresholds["robust_z"] = robust_report["validation_threshold"]
    report["defect_recall_at_normal_validation_threshold"] = defect_recall(combined, thresholds)
    report["note"] = "Intervals describe test sample variability, not uncertainty across factories or acquisition days. Methods were fixed before this analysis."
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_output", type=Path)
    parser.add_argument("robust_output", type=Path)
    parser.add_argument("report_output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.original_output, args.robust_output, args.report_output), indent=2))
