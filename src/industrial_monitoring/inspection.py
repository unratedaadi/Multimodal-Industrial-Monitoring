"""Paired product inference; scores and maps remain separately attributable."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from PIL import Image
from .fusion import late_fusion
from .geometry_model import ReferenceDepthModel


def save_heatmap(values: np.ndarray, path: Path):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("heatmap must be finite 2D")
    cap = float(np.quantile(values, .99))
    gray = np.uint8(np.clip(values / cap, 0, 1) * 255) if cap > 0 else np.zeros(values.shape, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gray).save(path)


def inspect_pair(event_id: str, rgb_path: Path, depth_path: Path, rgb_predictor,
                 geometry_model: ReferenceDepthModel, rgb_scale: float, depth_scale: float,
                 output_dir: Path) -> dict:
    if not event_id or any(character in event_id for character in "/\\"):
        raise ValueError("invalid event_id")
    rgb_score, rgb_map = rgb_predictor(rgb_path)
    depth_score, depth_map = geometry_model.predict(depth_path)
    fused = late_fusion(rgb_score, depth_score, rgb_scale, depth_scale)
    event_dir = output_dir / event_id
    event_dir.mkdir(parents=True, exist_ok=True)
    save_heatmap(rgb_map, event_dir / "rgb_heatmap.png")
    save_heatmap(depth_map, event_dir / "depth_heatmap.png")
    result = {"event_id": event_id, "rgb_score": rgb_score, "depth_score": depth_score,
              "fused_score": fused, "rgb_heatmap": str(event_dir / "rgb_heatmap.png"),
              "depth_heatmap": str(event_dir / "depth_heatmap.png")}
    (event_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
