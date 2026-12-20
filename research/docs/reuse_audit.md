# DefectVision Pro reuse audit

Audited public commit `1db0d2dca0327e657351a6da8b10baaa53ea8a7a`.

- `ml/patchcore.py`: Anomalib PatchCore model builder, fit, image preprocessing, predictor and CPU/MPS fallback. Reuse via a documented adapter, subject to source license review.
- `ml/dataset.py`: MVTec AD validation and content-hash duplicate checks. Adapt its validation ideas; its category-specific split cannot represent factory batches or paired RGB/depth events.
- `ml/evaluate.py`, `ml/metrics.py`: RGB evaluation and calibration logic. Extend for group-aware paired comparisons, geometric localization and AUPRO.
- `backend/app/services/patchcore.py`: checkpoint consistency and API inference adapter. Defer API reuse until research pipeline is validated.
- EfficientAD: absent from the audited repository. Source and compatibility remain open.

No source files have been copied into this project. The current baseline is independently implemented for paired geometry data.

A separate local research project under `~/Documents/iit delhi projects/Project 1- PatchCore and EfficientAD reproduced with benchmark results/` was later found. It contains both PatchCore and EfficientAD checkpoints and uses Anomalib 1.2.0. Its checkpoints must be verified in that runtime; they are not known to load through this repository’s 2.7.0 adapter.
