import json
import pytest
from industrial_monitoring.legacy_rgb import audit_report


def test_report_audit_checks_linkage(tmp_path):
    run = tmp_path/'models/runs/patchcore_part'
    (run/'weights').mkdir(parents=True)
    (run/'weights/model.ckpt').write_bytes(b'fixture only')
    (run/'run_config.json').write_text(json.dumps({'anomalib_version':'1.2.0','model':'patchcore','category':'part','image_size':256}))
    reports = tmp_path/'reports'; reports.mkdir()
    report = reports/'result.json'
    row = {'model':'patchcore','category':'part','checkpoint':'models/runs/patchcore_part/weights/model.ckpt',
           'n_test':3,'n_normal':2,'n_defective':1,'image_auroc':.8,'pixel_auroc':.7,'aupro_max_fpr_0_3':.6}
    report.write_text(json.dumps(row))
    assert audit_report(tmp_path,report)['checkpoint_present']
    row['category']='other'; report.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='disagree'):
        audit_report(tmp_path,report)
