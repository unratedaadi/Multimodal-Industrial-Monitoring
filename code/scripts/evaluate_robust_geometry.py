"""Evaluate a frozen robust Z reference on an official MVTec 3D-AD split.

Only normal training scans fit the reference. Normal validation scans set the
decision threshold. Test masks are consumed solely by the official evaluator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from industrial_monitoring.evaluation import classification_metrics
from industrial_monitoring.mvtec3d import scan_category
from industrial_monitoring.robust_geometry import RobustZReference


def run(root: Path, category: str, output: Path, *, max_samples: int = 32) -> dict:
    rows = scan_category(root, category)
    train = [row for row in rows if row.split == "train"]
    validation = [row for row in rows if row.split == "validation"]
    test = [row for row in rows if row.split == "test"]
    if not train or not validation or not test:
        raise ValueError("official train, validation and test splits required")
    model = RobustZReference.fit([row.xyz_path for row in train], max_samples=max_samples)
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "robust_z_reference.npz")
    validation_scores = [model.predict(row.xyz_path)[0] for row in validation]
    threshold = float(np.quantile(validation_scores, 0.99))
    if threshold == 0:
        threshold = float(np.nextafter(0.0, 1.0))
    scores = []
    for row in test:
        score, anomaly = model.predict(row.xyz_path)
        target = output / "anomaly_maps" / "robust_z" / category / "test" / row.defect_type / f"{row.sample_id}.tiff"
        target.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(target, anomaly.astype(np.float32))
        scores.append({"sample_id": row.sample_id, "defect_type": row.defect_type,
                       "label": int(row.defect_type != "good"), "score": float(score)})
    metrics = classification_metrics([row["label"] for row in scores],
                                     [row["score"] for row in scores], threshold)
    report = {"dataset": "MVTec 3D-AD", "category": category,
              "method": "normal-only per-pixel median/MAD Z reference",
              "protocol": "official split; fixed 32 normal training scans; 99th-percentile normal validation threshold",
              "counts": {"train": len(train), "validation": len(validation), "test": len(test)},
              "reference_train_samples": model.train_count, "mad_floor": model.floor,
              "validation_threshold": threshold, "image_metrics": metrics,
              "localization": "Run MVTec official evaluator on anomaly_maps/robust_z"}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scores))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("category")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.dataset_root, args.category, args.output), indent=2))
