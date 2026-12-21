# Research status and limits

The project is a research prototype with two measured public benchmark categories. It is not a validated factory inspection system.

## Evidence available

- Python 3.11 environment and dependency lockfile; CI runs the Python tests and frontend build from a clean checkout.
- Paired RGB/XYZ and mask dimension checks passed for 331 Cable Gland and 363 Cookie MVTec 3D-AD samples. This checks file pairing and pixel dimensions, not independent physical calibration or registration accuracy.
- Category-specific Anomalib 2.7 PatchCore checkpoints were trained on normal images, saved, hashed, loaded, and used for inference. Weights stay local and are not shipped in Git.
- Geometry-only, calibrated late fusion, and a trained Isolation Forest early fusion baseline were evaluated on the official test splits. The early fusion baseline uses coarse aligned RGB, Z, and Z-gradient features; it is not a learned deep joint representation.
- Full-resolution anomaly maps were scored with MVTec's official evaluator, including image AUROC and AU-PRO at FPR 0.3. See the [Cable Gland](mvtec3d_cable_gland_experiment.md) and [Cookie](mvtec3d_cookie_experiment.md) reports and [machine-readable results](../results/).
- RGB PatchCore had the highest AU-PRO in both categories (0.8011 and 0.8370). Late fusion improved image-score AUROC on Cookie but did not improve localization AU-PRO. The current results do not show a consistent fusion benefit.
- An exploratory per-pixel median/MAD Z reference and stratified bootstrap analysis were run on the same two categories. It improved Cookie image-score AUROC but reduced AU-PRO on both. See the [ablation report](robust_z_ablation.md). Both test sets were already used, so another category is needed for confirmatory method selection.

## Evidence missing

- Independently integrated and verified EfficientAD in this multimodal runtime.
- Stronger registered 3D and fusion methods, more public categories with untouched test sets, and deeper failure analysis.
- Written permission and paired factory RGB/3D data with verified event IDs, batch IDs, labels, masks, calibration, and registration quality.
- Frozen group-held-out factory experiments, target edge-device measurements, and production operations validation.

The public MVTec split has no factory batch IDs. Its measurements cannot support factory performance, generalization, or deployment claims. The [next-experiments plan](next_experiments.md) records the research completion work.
