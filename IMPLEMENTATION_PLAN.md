# Multimodal Industrial Monitoring: implementation plan

## Current state (19 December 2026)

- The repository is empty and has no commits, application code, tests, dataset, or `AGENTS.md`.
- The development machine is an Apple M4 Mac with 16 GB RAM, Python 3.9.6 and Node 24.22.3. A project Python environment and compatible package versions still need selection.
- DefectVision Pro at https://github.com/unratedaadi/defectvision-pro/ contains a working Anomalib PatchCore wrapper, RGB preprocessing, MVTec validation, evaluation, calibration, artifact checks, API adapter and tests. Its public repository contains no EfficientAD implementation. Audit snapshot: commit `1db0d2dca0327e657351a6da8b10baaa53ea8a7a`.
- No factory data, written usage permission, annotations, synchronized event records, or target edge device is present. Research results and edge claims depend on these inputs.

## Architecture

### Research hypotheses

Primary: Combining RGB and 3D geometry improves product defect detection and localization over either modality alone, particularly for visually subtle geometric defects. Secondary: modality-aware fusion is more reliable than conventional fusion when an input is unavailable. Both are hypotheses to test, not conclusions.

Use a modular Python package for acquisition, validation, RGB, geometry, sensors, fusion, evaluation and inference. Keep immutable raw data outside Git; store manifests with event, product, batch, machine, timestamp, modality paths, labels, annotation provenance and permission status. Associate modalities only through verified event IDs and bounded timestamp differences. Keep product defect and machine condition as separate prediction targets.

Expose ingestion, validation, inference jobs, results, alerts and reports through FastAPI. Use PostgreSQL and SQLAlchemy for metadata and inspection history; store large media in private object storage or a configured local directory. Run long inference in a worker. Build a React/TypeScript UI against these APIs. Version model artifacts and experiment configurations, including data manifest hashes and group split assignments.

## Phases and acceptance gates

The first research milestone is **RGB + 3D product inspection**. Run RGB-only, geometry-only and RGB+geometry on the same verified, group-held-out product events. Complete this milestone before sensor intelligence or a full dashboard. A small, permissioned synchronized pilot dataset is sufficient to begin; 20,000 images is not a prerequisite.

1. **Foundation and validation:** Create the package, configuration, database schema, migrations and manifest validator. Reject missing timestamps, duplicate media hashes, invalid labels, missing masks and inconsistent event associations. Test valid and invalid fixture manifests. No fixture is research evidence.
2. **RGB and geometry first milestone:** Reuse DefectVision Pro's PatchCore components with attribution and integration tests. Add EfficientAD through a separately verified implementation, since it is absent from that repository. Add depth and Open3D point-cloud preprocessing, a documented geometric baseline, early feature fusion and late score fusion. Produce separate maps and scores. Gate: real paired image/depth inspection, RGB-only, geometry-only and fusion comparisons on group-held-out events, saved configurations and reproducible evaluation report. Do not claim measured improvement until evaluated.
3. **Sensors:** Implement statistical and Isolation Forest baselines plus a 1D CNN experiment, with window labels and false-alert rate. Gate: machine-level splits and traceable alert windows.
4. **Fusion:** Implement feature, score and learned attention fusion with modality masks. Train only on verified synchronized events. Report per-modality contributions and maintain separate product and machine outputs. Gate: pairwise/three-way comparisons and missing-modality tests.
5. **Evaluation:** Add group-aware splits, AUROC/F1, pixel AUROC/AUPRO, geometric localization, robustness and generalization experiments. Gate: saved configs, seeds, manifest hashes, and machine-readable results; report unavailable metrics as unavailable.
6. **Application:** Connect FastAPI, PostgreSQL, worker and React views for inspections, maps, geometry, sensor trends, alerts, history and exports. Gate: API integration tests and a real end-to-end inspection using permitted data or an explicitly labelled software fixture.
7. **Edge and delivery:** Export supported models to ONNX, benchmark CPU/quantization on the Mac, then test actual target hardware when available. Add Docker, CI, documentation, manuscript and presentation. Gate: measured latency/memory, reproducible installation and clearly identified hardware and data limitations.

## Immediate dependencies

Use the installed Python 3.11 and `uv` with a project lockfile. DefectVision Pro pins Anomalib 2.7.0, PyTorch 2.13.0 and torchvision 0.28.0 for its ML package; validate these pins with Open3D and the selected EfficientAD source on Apple Silicon before freezing this project's lockfile. Start with CPU or small MPS batches and measure memory. Obtain a source/license for EfficientAD, written factory permission, paired pilot data, annotation policy and target edge hardware. Do not publish factory data or identifying metadata without explicit permission.

## Proposed first-milestone files

`src/data/manifest.py`, `src/data/splits.py`, `src/rgb/patchcore_adapter.py`, `src/rgb/efficientad_adapter.py`, `src/geometry/depth.py`, `src/geometry/pointcloud.py`, `src/geometry/baseline.py`, `src/fusion/early.py`, `src/fusion/late.py`, `src/evaluation/product.py`, `configs/milestone1.yaml`, `scripts/run_milestone1.py`, `tests/`, and `docs/reuse_audit.md`. Keep machine monitoring under a separate future `src/machine/` package with its own labels and metrics.

## Milestone checklist

- [ ] Confirm DefectVision Pro reuse terms and pin its audited commit.
- [ ] Validate Python 3.11 dependencies and lock compatible versions.
- [ ] Validate paired event manifest, permissions, labels, masks, timestamps and group splits.
- [ ] Run PatchCore and EfficientAD with independently tested RGB outputs.
- [ ] Run depth and point-cloud preprocessing plus geometric anomaly maps.
- [ ] Run early and late RGB/geometry fusion with calibration confined to training/validation data.
- [ ] Produce group-aware RGB-only, geometry-only and fusion metrics and report data limitations.
- [ ] Pass automated tests and document reproducible commands.
