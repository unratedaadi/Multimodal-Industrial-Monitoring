# Milestone 1 status

## Working software

- Python 3.11 `uv.lock`; Anomalib 2.7.0, PyTorch 2.13.0, torchvision 0.28.0, and Open3D 0.19.0 imported on Apple M4.
- Paired manifest validation and batch-held-out split utility.
- Metric-depth ingestion from `.npy`, PNG and TIFF with explicit unit conversion.
- Reference-depth model fitted from registered normal samples; anomaly map, score, save/load and Open3D point-cloud conversion.
- PatchCore checkpoint adapter for the audited DefectVision Pro artifact format. It has no supplied trained checkpoint.
- Separate RGB and depth maps plus late-fused score from paired inference.
- Group-aware evaluation of precomputed RGB, depth and fused scores.
- Basic API, inspection-history UI, and five passing Python tests.

## Acceptance criteria still open

- Obtain written permission and verified paired product data with masks and batch identifiers.
- Train or import a valid PatchCore checkpoint; verify its artifact and model outputs against DefectVision Pro.
- Train and test EfficientAD independently.
- Train and validate the implemented supervised pixel-fusion baseline on permissioned aligned data, then compare against late fusion and single modalities.
- Validate RGB/depth geometric alignment and evaluate pixel/region localization, including AUPRO.
- Run locked, group-held-out evaluations and publish a report with real results and failure cases.

No factory performance or edge hardware result has been measured. Sensor intelligence remains outside this milestone.
