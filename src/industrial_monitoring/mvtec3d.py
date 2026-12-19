"""Read-only validation of the official MVTec 3D-AD RGB/XYZ benchmark layout."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
import tifffile


@dataclass(frozen=True)
class BenchmarkPair:
    category: str
    split: str
    defect_type: str
    sample_id: str
    rgb_path: Path
    xyz_path: Path
    mask_path: Path | None


def scan_category(root: Path, category: str) -> list[BenchmarkPair]:
    """Verify pairs and masks; preserve official train/test semantics."""
    base = (root / category).resolve()
    if not base.is_dir() or not (base / "train/good").is_dir() or not (base / "validation/good").is_dir() or not (base / "test").is_dir():
        raise ValueError("missing MVTec 3D-AD category layout")
    pairs: list[BenchmarkPair] = []
    for split in ("train", "validation", "test"):
        classes = [base / split / "good"] if split != "test" else sorted(p for p in (base / "test").iterdir() if p.is_dir())
        for group in classes:
            rgb_files = sorted((group / "rgb").glob("*.png"))
            xyz_files = {p.stem: p for p in (group / "xyz").glob("*.tiff")}
            if not rgb_files or {p.stem for p in rgb_files} != set(xyz_files):
                raise ValueError(f"unpaired RGB/XYZ files in {group}")
            for rgb_path in rgb_files:
                xyz_path = xyz_files[rgb_path.stem]
                mask_path = group / "gt" / f"{rgb_path.stem}.png" if group.name != "good" else None
                if mask_path is not None and not mask_path.is_file():
                    raise ValueError(f"missing defect mask: {mask_path}")
                with Image.open(rgb_path) as image:
                    rgb_size = image.size
                    image.verify()
                xyz = tifffile.imread(xyz_path)
                if xyz.ndim != 3 or xyz.shape[:2] != (rgb_size[1], rgb_size[0]) or xyz.shape[2] != 3:
                    raise ValueError(f"XYZ dimensions do not align with RGB: {xyz_path}")
                if not np.isfinite(xyz).any():
                    raise ValueError(f"XYZ contains no finite coordinates: {xyz_path}")
                if mask_path:
                    with Image.open(mask_path) as image:
                        if image.size != rgb_size:
                            raise ValueError(f"mask dimensions do not align: {mask_path}")
                pairs.append(BenchmarkPair(category, split, group.name, rgb_path.stem, rgb_path, xyz_path, mask_path))
    if not pairs:
        raise ValueError("empty benchmark category")
    return pairs


def xyz_to_depth(path: Path) -> np.ndarray:
    """Extract organized Z coordinates. Units come from dataset documentation."""
    xyz = tifffile.imread(path)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError("expected H x W x 3 XYZ TIFF")
    z = np.asarray(xyz[..., 2], dtype=np.float32)
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    if not np.isfinite(z).any():
        raise ValueError("no valid positive Z coordinates")
    return z
