import json
import pytest
from industrial_monitoring.experiment import evaluate_score_table


def test_score_comparison_uses_held_out_batches(tmp_path):
    rows = [dict(event_id=f'e{i}', batch_id=f'b{i}', split='validation' if i < 4 else 'test', label=i%2, rgb_score=float(i%2+.2), depth_score=float(i%2+.4)) for i in range(8)]
    source = tmp_path/'scores.jsonl'; output = tmp_path/'report.json'
    source.write_text('\n'.join(json.dumps(row) for row in rows))
    report = evaluate_score_table(source, output)
    assert set(report['methods']) == {'rgb_score','depth_score','fused_score'}
    assert report['methods']['fused_score']['auroc'] == 1.0
    assert output.exists()
    rows[0]['batch_id'] = rows[-1]['batch_id']
    source.write_text('\n'.join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match='leakage'):
        evaluate_score_table(source, output)
