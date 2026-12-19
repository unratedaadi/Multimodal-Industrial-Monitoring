import numpy as np
import pytest
from industrial_monitoring.evaluation import aupro
from industrial_monitoring.fusion import available_score_fusion


def test_aupro_perfect_and_undefined():
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:3, 1:3] = True
    scores = mask.astype(float)
    assert aupro([mask], [scores]) == pytest.approx(1.0)
    assert aupro([np.zeros_like(mask)], [scores]) is None
    with pytest.raises(ValueError, match='aligned'):
        aupro([mask], [scores[:2]])


def test_missing_modality_fusion():
    score, parts = available_score_fusion(2.0, None, 2.0, 1.0)
    assert score == 1.0 and parts == {'rgb': 1.0}
    score, parts = available_score_fusion(2.0, 1.0, 2.0, 1.0)
    assert score == 1.0 and sum(parts.values()) == score
    with pytest.raises(ValueError, match='at least one'):
        available_score_fusion(None, None, 2.0, 1.0)
