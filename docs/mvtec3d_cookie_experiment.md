# MVTec 3D-AD Cookie: frozen baseline comparison

Source: [official MVTec 3D-AD category download](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad/downloads), licensed CC BY-NC-SA 4.0. Archive SHA-256: `43ba4677564df2544dd822e0c21b013faf795d4fc33ba8f9e19071ed712e047a`. Raw data, checkpoint, and maps are local and excluded from Git.

The same methods, preprocessing, training budgets, normal-only calibration, and official evaluation procedure used for [Cable Gland](mvtec3d_cable_gland_experiment.md) were applied without choosing settings from Cookie test labels. All 363 RGB/XYZ pairs passed dimension and mask validation: 210 normal training, 22 normal validation, and 131 test pairs (28 good; 25 combined, 25 contamination, 27 crack, and 26 hole anomalies). PatchCore used 10,000 candidate patches and a 500-patch coreset. The new checkpoint SHA-256 is `4f1924c5066caf317231b76814ba3f0cf5723b89050daa4a81b36b2c911e6d30`.

| Method | Image AUROC from model score | Official map-max AUROC | Official AU-PRO at FPR 0.3 |
| --- | ---: | ---: | ---: |
| RGB PatchCore | 0.6387 | **0.6685** | **0.8370** |
| Geometry | 0.7403 | 0.5853 | 0.5287 |
| Late fusion | **0.7902** | 0.6099 | 0.6391 |
| Early fusion | 0.4449 | 0.4840 | 0.5800 |

Late fusion improved the project's image-score AUROC over RGB on Cookie (0.790 vs 0.639), but its official map-based AUROC and localization AU-PRO were lower. On Cable Gland, RGB was strongest on both image-score AUROC and AU-PRO. Across these two categories there is **no consistent multimodal improvement**. The image-score AUROC and official map-max AUROC use different scoring functions and must be reported separately.

The 99th-percentile normal-validation decision threshold gave test recall 0.194 for RGB, 0.388 for geometry, 0.505 for late fusion, and 0.330 for early fusion. These figures are exploratory evidence about a public benchmark, not factory sensitivity claims. Thresholds were not retuned on test defects.

The [machine-readable result](../results/mvtec3d_cookie.json) records exact metrics and calibration values. All 524 full-resolution maps were evaluated with MVTec's official evaluation code version 2.0 using `--evaluated_objects cookie` and `--pro_integration_limit 0.3`. The local category, checkpoint, maps, and evaluator reside under `~/ResearchData/MultimodalIndustrialMonitoring/MVTec3DAD` and are linked into the project folder. The public split has no factory batch IDs, and a second public category cannot replace group-held-out factory validation.
