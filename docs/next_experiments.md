# Next research protocol

The Cable Gland test split has already been examined. Do not use it to select new architectures, weights, thresholds, or postprocessing. Treat any further Cable Gland results as exploratory.

## Public paired benchmark

1. Choose at least two additional MVTec 3D-AD categories before opening their test labels or masks. Record archive SHA-256, category counts, code commit, model configuration, and random seeds.
2. Fit RGB PatchCore and an independent geometry model on normal training pairs. Fit fusion only on normal training pairs. Calibrate score scales and decision thresholds on normal validation pairs.
3. Evaluate the frozen methods once on each category's official test split. Report per-category image AUROC, official map-max AUROC, AU-PRO at FPR 0.3, thresholded recall and false-positive rate, and runtime. Include all categories, including failures.
4. Integrate EfficientAD as a separate RGB baseline with its own verified training checkpoint and inference round trip. Record the exact library version and preprocessing. Do not substitute a checkpoint trained on another dataset or Anomalib version.
5. Compare paired methods against RGB-only and geometry-only baselines at the same category and test samples. A fusion claim requires improvement on multiple untouched categories, not post-hoc tuning on Cable Gland.

## Factory data intake gate

Before a factory experiment, obtain written permission for research use and a data dictionary. Each inspection event needs immutable event ID, product and batch IDs, acquisition timestamp, RGB image, registered 3D scan, defect label, and defect mask when available. Record sensor calibration, units, camera pose, missingness, and annotation provenance. Keep raw media and identifiers outside Git. Reject unpaired or ambiguous events.

Split by product event and hold out entire batches or production runs. Freeze the split and evaluation protocol before examining held-out labels. Report confidence intervals over batches, leakage checks, failure cases, and performance by product type and defect class.

## Deployment gate

Only after factory evaluation meets a written acceptance target should the prototype be hardened for production or machine-sensor monitoring be coupled to inspections. Target edge-device latency, memory, reliability, and recovery must be measured on the actual hardware.
