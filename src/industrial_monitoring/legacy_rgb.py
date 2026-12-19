"""Read-only audit of legacy Anomalib 1.2 RGB benchmark artifacts."""
from __future__ import annotations
import json
from pathlib import Path

REQUIRED_METRICS = ("image_auroc", "pixel_auroc", "aupro_max_fpr_0_3")


def audit_report(project_root: Path, report_path: Path) -> dict:
    """Check report/checkpoint/config linkage without loading a pickle checkpoint.

    This checks provenance and basic consistency, not inference reproducibility.
    """
    root = project_root.resolve()
    report = report_path.resolve()
    if not report.is_relative_to(root / "reports") or not report.is_file():
        raise ValueError("report must be inside the legacy reports directory")
    data = json.loads(report.read_text())
    if data.get("model") not in {"patchcore", "efficientad"} or not isinstance(data.get("category"), str):
        raise ValueError("invalid model or category")
    checkpoint = (root / data["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(root / "models/runs") or not checkpoint.is_file():
        raise ValueError("checkpoint missing or outside model directory")
    config_file = checkpoint.parent.parent / "run_config.json"
    if not config_file.is_file():
        raise ValueError("run configuration missing")
    config = json.loads(config_file.read_text())
    if config.get("anomalib_version") != "1.2.0" or config.get("model") != data["model"] or config.get("category") != data["category"]:
        raise ValueError("report and run configuration disagree")
    if any(key not in data or not isinstance(data[key], (float, int)) or not 0 <= data[key] <= 1 for key in REQUIRED_METRICS):
        raise ValueError("missing or invalid metrics")
    if data.get("n_test", 0) != data.get("n_normal", -1) + data.get("n_defective", -1):
        raise ValueError("inconsistent test counts")
    return {"source_report": report.name, "model": data["model"], "category": data["category"],
            "report_image_size": data.get("image_size"), "run_image_size": config.get("image_size"),
            "test_count": data["n_test"], "metrics": {key: data[key] for key in REQUIRED_METRICS},
            "checkpoint_present": True, "checkpoint_bytes": checkpoint.stat().st_size,
            "anomalib_version": config["anomalib_version"],
            "verification": "report/config/file consistency only; inference not rerun"}
