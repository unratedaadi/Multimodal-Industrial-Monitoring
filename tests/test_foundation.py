from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pytest
from industrial_monitoring.data import ProductEvent, load_manifest, split_by_batch
from industrial_monitoring.geometry import depth_residual, geometry_score
from industrial_monitoring.fusion import early_fusion_features, late_fusion


def test_manifest_and_group_split(tmp_path: Path):
    rows = []
    for i in range(6):
        for suffix in ('rgb', 'depth'):
            (tmp_path / f'{i}-{suffix}').write_text(f'{i}-{suffix}')
        rows.append(dict(event_id=f'e{i}', product_id=f'p{i}', batch_id=f'b{i}', timestamp='2026-01-01T00:00:00+00:00', rgb_path=f'{i}-rgb', depth_path=f'{i}-depth', label=0))
    manifest = tmp_path / 'events.jsonl'
    manifest.write_text('\n'.join(map(json.dumps, rows)))
    events = load_manifest(manifest, tmp_path)
    parts = split_by_batch(events)
    assert sum(map(len, parts.values())) == 6
    assert all(set(x.batch_id for x in parts[a]).isdisjoint(x.batch_id for x in parts[b]) for a, b in [('train', 'test'), ('train', 'validation'), ('validation', 'test')])
    rows[0]['timestamp'] = '2026-01-01T00:00:00'
    manifest.write_text('\n'.join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match='timezone'):
        load_manifest(manifest, tmp_path)


def test_geometry_and_fusion():
    reference = np.ones((5, 5), dtype=np.float32)
    measured = reference.copy()
    measured[1:4, 1:4] = 1.5
    anomaly = depth_residual(measured, reference)
    assert geometry_score(anomaly) > 0
    assert late_fusion(2, 1, 2, 1) == 1
    assert early_fusion_features(np.zeros((2, 2, 3)), np.zeros((2, 2, 1))).shape == (2, 2, 4)


def test_trainable_early_fusion():
    from industrial_monitoring.early_fusion import PixelFusion
    rgb = np.zeros((4, 4, 1)); depth = np.zeros((4, 4, 1)); mask = np.zeros((4, 4), dtype=int)
    rgb[1:3, 1:3, 0] = 2; depth[1:3, 1:3, 0] = 1; mask[1:3, 1:3] = 1
    model = PixelFusion().fit([rgb], [depth], [mask])
    scores = model.predict_map(rgb, depth)
    assert scores.shape == mask.shape and scores[1, 1] > scores[0, 0]
