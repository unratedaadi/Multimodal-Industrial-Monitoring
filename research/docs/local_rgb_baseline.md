# Local RGB benchmark audit

A separate local DefectVision research project contains saved KolektorSDD fold-0 reports and Anomalib 1.2.0 checkpoints. The read-only `code/scripts/audit_legacy_rgb.py` checked report/config/model/category linkage, checkpoint presence, and test counts. It **did not rerun inference** or independently validate the metrics.

| Saved report | Input size | Test normal / defect | Image AUROC | Pixel AUROC | AUPRO ≤ 0.3 FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| PatchCore `patchcore_ksdd_fold0_20261216_192623.json` | 256 | 117 / 18 | 0.8575 | 0.8507 | 0.7390 |
| EfficientAD `efficientad_ksdd_fold0_20261216_191412.json` | 256 | 117 / 18 | 0.7707 | 0.7454 | 0.5664 |

These are **pre-existing RGB-only benchmark reports**. They are not results from this multimodal repository and do not establish RGB–3D fusion performance or factory generalization. The checkpoints were produced with Anomalib 1.2.0, while this project's PatchCore adapter targets Anomalib 2.7.0. Use the original runtime for any actual checkpoint inference until parity is tested. Neither images nor weights are copied into Git.
