# Research status and limits

The project is a software prototype, not a validated factory inspection system.

## Evidence available

- Python 3.11 dependency lockfile and local Apple M4 import check for Anomalib, PyTorch, torchvision and Open3D.
- Software fixtures test manifest handling, geometry fitting, paired inference, score comparison, and API persistence.
- The geometry detector assumes identical product pose, registration, resolution, and metric depth units.
- PatchCore loading expects a checkpoint matching the DefectVision Pro model configuration; no checkpoint or weights are shipped.
- The supervised pixel fusion class requires aligned features and expert masks. Its software test does not establish industrial performance.

## Evidence missing

No written factory permission, paired industrial dataset, verified defect masks, trained PatchCore or EfficientAD checkpoints, frozen group-held-out evaluation, measured accuracy, or target edge device is present. Accordingly, no claim of defect-detection performance, fusion improvement, generalization, or edge readiness is supported.

## Research completion gate

Obtain permissioned paired data, verify annotations and alignment, train and validate both RGB models, compare RGB-only/depth-only/early/late fusion on held-out batches, evaluate localization, record failure cases and reproducible configurations, and test target hardware before making deployment claims.
