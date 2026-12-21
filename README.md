# Multimodal Industrial Monitoring

Research workspace for paired RGB and 3D product inspection. The repository has two top-level work areas: [`code/`](code/) for implementation, tests and reproducible environments, and [`research/`](research/) for plans, reports, results and local artifact links. It includes paired-data validation, Anomalib PatchCore training and inference, geometry and fusion baselines, held-out evaluation, and a prototype API and UI. Public benchmark work is separate from future factory research claims.

## Setup

Use Python 3.11 and `uv`:

```sh
cd code
uv sync --locked --group rgb --group dev
uv run --locked --group dev pytest -q
```

The PatchCore path uses Anomalib 2.7, the same model family used by the separate DefectVision Pro project. Its Anomalib 1.2 checkpoints are version and dataset specific. This project trains a new checkpoint on normal MVTec images. EfficientAD integration is a separate later experiment.

## Public paired benchmark

[MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) provides paired RGB and XYZ images with an official train, validation, and test split. From `code/`, with a category under `../research/data/raw/mvtec3d`, run:

```sh
uv run --locked --group rgb python scripts/validate_mvtec3d.py ../research/data/raw/mvtec3d cable_gland
uv run --locked --group rgb python scripts/train_mvtec3d_rgb.py ../research/data/raw/mvtec3d cable_gland ../research/models/mvtec3d/cable_gland
uv run --locked --group rgb python scripts/evaluate_mvtec3d.py ../research/data/raw/mvtec3d cable_gland ../research/models/mvtec3d/cable_gland/patchcore.pt ../research/models/mvtec3d/cable_gland/config.json ../research/outputs/mvtec3d/cable_gland
```

The evaluator compares RGB PatchCore, a normal XYZ reference, late score fusion, and an Isolation Forest trained on aligned RGB and XYZ patch features. Training uses normal training pairs. Score scales and thresholds use normal validation pairs. Test samples remain untouched until evaluation. The runner writes image metrics and full-resolution float TIFF anomaly maps. Run MVTec's official evaluator on those maps for localization AU-PRO at FPR 0.3. See [benchmark data status](research/docs/benchmark_data_status.md) for source, license, and storage details.

MVTec has no factory batch IDs. Its official test split cannot support group-held-out factory claims. Dataset images, model weights, and prediction maps are ignored by Git.

The first completed public run is the [Cable Gland experiment](research/docs/mvtec3d_cable_gland_experiment.md). On its 108 held-out test pairs, RGB PatchCore reached official AU-PRO 0.801 at FPR 0.3; the two fusion baselines did not improve on RGB. The report records the dataset and checkpoint hashes, both image AUROC definitions, and limitations.

A second frozen run on [Cookie](research/docs/mvtec3d_cookie_experiment.md) validated 363 pairs. Late fusion improved image-score AUROC there, but RGB still led official localization AU-PRO. Together, these two categories do not establish a consistent fusion gain.

An [exploratory robust-Z ablation](research/docs/robust_z_ablation.md) compared a per-pixel median/MAD depth reference with the original Z residual on those same categories. It improved Cookie image ranking but reduced localization AU-PRO on both categories. The report includes stratified bootstrap intervals and defect-type failures; confirmatory method selection requires an untouched category.

## Factory event protocol

The private JSONL manifest has one event per line with `event_id`, `product_id`, `batch_id`, timezone-aware `timestamp`, `rgb_path`, `depth_path`, and integer `label` (0 normal, 1 defective). Defective events require `mask_path`. Media paths are relative to a private data root. RGB and depth must represent the same verified production event. The evaluation code can create group-held-out splits by batch ID. No permissioned paired factory data is available yet, so no factory performance claim is made.

The geometry baseline requires registered, same-unit depth and a reference from a matching product pose. The early fusion baseline trains on normal aligned RGB, Z, and Z-gradient patches. Late fusion combines independently calibrated RGB and geometry scores. Their performance must be measured on real data. See the [implementation plan](research/IMPLEMENTATION_PLAN.md).

## Prototype application

From `code/`, start the API with `uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8000` and the UI with `npm --prefix frontend run dev`. The API stores inspection records in local SQLite by default; set `MIM_DATABASE_URL` for another SQLAlchemy database. The UI reads the API through Vite's local proxy. API docs are at `/docs`. This is a research prototype, not a factory deployment.

For precomputed model scores from verified paired events, use `uv run --locked python scripts/evaluate_scores.py scores.jsonl report.json`. Validation batches calibrate scales and thresholds; test batches are held out. The report does not invent metrics.

## Remaining acceptance work

Broader public category experiments and a stronger registered geometry model; independently verified EfficientAD; permissioned factory RGB/XYZ pairs, masks, and batch IDs; group-held-out factory experiments; sensor models and event association; production database, deployment, security, and operations work; edge benchmarks on target hardware; manuscript and presentation. Factory claims and deployment readiness depend on those later steps.

The separate local PatchCore/EfficientAD project has saved KolektorSDD reports and checkpoints. This repository includes [a read-only audit](research/docs/local_rgb_baseline.md) but does not claim to reproduce those metrics or fuse them with depth.
