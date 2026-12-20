# MVTec 3D-AD Cable Gland: first paired benchmark

Run date: 2026-12-19/20 (Asia/Kolkata). Source: [MVTec 3D-AD official category download](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad/downloads), `cable_gland.tar.xz`. The downloaded archive SHA-256 was `63728f5ab3b37feaa03a796eefd44e572afe74e49b28e8fc3b19ec98838aeaed`. The category is licensed CC BY-NC-SA 4.0 and is stored locally outside Git.

## Protocol

The scanner verified 331 RGB/XYZ pairs, matching 400×400 dimensions, and defect-mask alignment. The official split has 223 normal training pairs, 23 normal validation pairs, and 108 test pairs (21 good; 21 bent, 22 cut, 22 hole, and 22 thread defects). Models were fitted using normal training pairs only. Score scales and the image decision thresholds used normal validation pairs only. The official test split was used once for the comparison below.

- **RGB:** Anomalib 2.7 PatchCore with pretrained ResNet-18 `layer2` and `layer3` features, 224×224 inputs, 10,000 candidate patches, a 5% coreset (500 patches), one nearest neighbor, and seed 42. The saved checkpoint SHA-256 is `374fb4503f2fad41b8596383d115851deaee0499f784bd1dd33174a5f1b8b548`; config SHA-256 is `f19d681c7948f30e1c89f4733761285e88833c8f6a07fbdf6dd8bad3be6bd2b5`.
- **Geometry:** Median Z reference from the first 32 normal training scans, with a 3×3 residual median filter and 95th-percentile image score.
- **Late fusion:** Equal-weight RGB and geometry scores/maps after normalization using normal validation data.
- **Early fusion:** Isolation Forest on 64×64 aligned RGB, Z, and Z-gradient grids sampled from normal training pairs (up to 50,000 patches, 100 trees, seed 42).

## Held-out results

| Method | Image AUROC from model score | Official map-max AUROC | Official AU-PRO at FPR 0.3 |
| --- | ---: | ---: | ---: |
| RGB PatchCore | 0.6951 | 0.6891 | **0.8011** |
| Geometry | 0.5501 | 0.5074 | 0.5824 |
| Late fusion | 0.6344 | 0.5670 | 0.7649 |
| Early fusion | 0.6853 | 0.5939 | 0.5532 |

The first AUROC column uses each method's image score as emitted by the project runner. The second uses the maximum value of its anomaly map, as required by MVTec's official evaluation code, version 2.0. All 108 test maps for each method were passed to that evaluator. Its AU-PRO integrates to false-positive rate 0.3. These two AUROC definitions must not be interchanged.

RGB alone was strongest on both the model-score AUROC and official AU-PRO. Neither fusion baseline improved on it in this category. The geometry reference assumes consistent pose and uses only Z, so it is a limited 3D baseline. The early fusion model uses coarse raw features rather than a learned joint representation. These results do not establish a multimodal benefit.

The 99th-percentile normal-validation decision thresholds yielded test recall of 0.023 for RGB, 0.011 for geometry, 0.023 for late fusion, and 0.046 for early fusion. That sensitivity is unsuitable for a production defect gate. Thresholds were not retuned on test defects.

## Reproduction and limits

Run `scripts/validate_mvtec3d.py`, `scripts/train_mvtec3d_rgb.py`, then `scripts/evaluate_mvtec3d.py` as shown in the [README](../../README.md). The [machine-readable result](../results/mvtec3d_cable_gland.json) is tracked. The local output contains `report.json`, `scores.jsonl`, four sets of TIFF anomaly maps, and MVTec evaluator `metrics.json` files. Dataset files, weights, and dense maps stay outside Git. The 12 software tests passed in the clean Python 3.11 `uv` checkout, and the checkpoint loaded for actual inference.

The official evaluator was run once per method with `--dataset_base_dir ../research/data/raw/mvtec3d`, `--anomaly_maps_dir ../research/outputs/mvtec3d/cable_gland/anomaly_maps/<method>`, `--evaluated_objects cable_gland`, and `--pro_integration_limit 0.3`. Its version 2.0 code is retained locally under `~/ResearchData/MultimodalIndustrialMonitoring/MVTec3DAD/reference_code/evaluation_code` and is not vendored into this repository.

This is one public category and its official split. It has no factory batch or product-event IDs, so it cannot satisfy the planned group-held-out factory experiment. Permissioned factory RGB/3D data and masks, a stronger registered geometry baseline, multiple public categories, independently verified EfficientAD, and target edge hardware measurements remain to be done before broader claims.
