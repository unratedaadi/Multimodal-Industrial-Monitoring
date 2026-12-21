# Robust Z reference: exploratory public ablation

The [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad/downloads) Cable Gland and Cookie categories were evaluated with a second, normal-only geometry baseline. Both category test sets had already been used for the original RGB, geometry, and fusion comparison, so this ablation is **exploratory**. No model choice based on these results can be claimed to have an untouched test set. A new category must be reserved before method selection for confirmatory testing.

## Method and protocol

For each category, the first 32 official normal training XYZ scans fit a per-pixel Z median and median absolute deviation (MAD). The anomaly map is the absolute Z residual divided by 1.4826 times the local MAD, with a floor equal to the pooled median absolute deviation across the training scans. A 3×3 median filter smooths the map; its 95th percentile is the image score. These choices were fixed before running this ablation and were not adjusted using test labels. The 99th percentile of normal validation image scores sets the decision threshold. Test masks are used only by MVTec's official evaluator, version 2.0, with AU-PRO integrated to FPR 0.3.

This approach accounts for spatial variation in normal Z measurements. It still assumes aligned product poses, treats missing depth as zero anomaly, and uses only Z rather than complete 3D geometry. The [implementation](../../code/src/industrial_monitoring/robust_geometry.py) and [runner](../../code/scripts/evaluate_robust_geometry.py) save the fitted reference, test scores, full-resolution TIFF anomaly maps, and a report locally. The images, reference arrays, and maps are excluded from Git. Small [machine-readable results](../results/robust_z_ablation.json) are tracked.

## Measured results

| Category and method | Image-score AUROC | Official map-max AUROC | Official AU-PRO at FPR 0.3 | Recall at normal-validation threshold |
| --- | ---: | ---: | ---: | ---: |
| Cable Gland, original Z residual | 0.5501 | 0.5074 | 0.5824 | 0.011 |
| Cable Gland, robust Z | 0.3366 | 0.4997 | 0.4055 | 0.011 |
| Cookie, original Z residual | 0.7403 | 0.5853 | 0.5287 | 0.388 |
| Cookie, robust Z | 0.8121 | 0.5947 | 0.4591 | 0.350 |

The robust score ranked Cookie images better, but its localization AU-PRO fell in both categories. It does not improve the current geometry baseline for the primary localization outcome. The larger image-score AUROC on Cookie should not be read as an overall method improvement.

## Uncertainty and failure cases

The [Cable Gland](../results/cable_gland_uncertainty.json) and [Cookie](../results/cookie_uncertainty.json) analyses use 2,000 stratified bootstrap resamples of the frozen test images (seed 42). These intervals describe sample variability within each public category, not variability across factories, production days, or scanner setups. For Cookie, the paired robust-Z minus original-Z image AUROC difference was +0.072 with a 95% percentile interval of −0.016 to +0.160. For Cable Gland it was −0.213 (−0.305 to −0.118). The Cookie improvement is therefore uncertain even on image ranking.

At the fixed normal-validation thresholds, every method missed most Cable Gland defects. On Cookie, the original late fusion detected 24 of 27 crack images but none of 26 hole images. Robust Z detected 14 of 27 crack images and 7 of 26 hole images. These are image-level counts from the reported recall fractions, not a region localization assessment. The poor Cable Gland detection and the Cookie localization drop are the principal observed failures.

## Reproduction

From `code/`, run `scripts/evaluate_robust_geometry.py <dataset_root> <category> <output_dir>`, then MVTec's official `evaluate_experiment.py` with `<output_dir>/anomaly_maps/robust_z` and `--pro_integration_limit 0.3`. Run `scripts/analyze_public_results.py <original_output> <robust_output> <report_output>` for bootstrap intervals and defect recall. The original benchmark reports record dataset archive and PatchCore checkpoint hashes. This ablation uses no RGB checkpoint.

The next research step is to freeze a stronger registered geometry or point-feature method using normal training and validation data, then evaluate on a category whose test labels have not guided method selection. Independently verified EfficientAD and permissioned factory data remain open.
