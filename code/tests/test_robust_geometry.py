from pathlib import Path

import numpy as np
import tifffile

from industrial_monitoring.robust_geometry import RobustZReference


def _scan(path: Path, depth: np.ndarray) -> Path:
    xyz = np.zeros((*depth.shape, 3), dtype=np.float32)
    xyz[..., 2] = depth
    tifffile.imwrite(path, xyz)
    return path


def test_robust_reference_detects_local_defect_and_round_trips(tmp_path: Path):
    base = np.full((16, 16), 2.0, dtype=np.float32)
    normals = [_scan(tmp_path / f"normal_{i}.tiff", base + 0.01 * i) for i in range(4)]
    model = RobustZReference.fit(normals)
    normal = _scan(tmp_path / "heldout_normal.tiff", base + 0.015)
    defective = base.copy()
    defective[5:11, 5:11] += 0.5
    defect = _scan(tmp_path / "defect.tiff", defective)
    _, normal_map = model.predict(normal)
    _, defect_map = model.predict(defect)
    assert defect_map[7, 7] > 10 * normal_map[7, 7]
    saved = tmp_path / "reference.npz"
    model.save(saved)
    np.testing.assert_allclose(RobustZReference.load(saved).predict(defect)[1], defect_map)
