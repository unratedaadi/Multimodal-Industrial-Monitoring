# Multimodal Industrial Monitoring

Research project under construction. The current foundation supports paired product-event manifest validation, batch-held-out splits, a reference-depth residual baseline, Open3D point-cloud conversion, and transparent early/late fusion primitives. It contains no trained model or factory results.

## Setup

Use Python 3.11 and `uv`:

```sh
uv sync --locked --group dev
uv run --locked --group dev pytest -q
```

The `rgb` dependency group resolves Anomalib/PyTorch for upcoming PatchCore integration; install it with `uv sync --locked --group rgb --group dev` after checking available disk space. The RGB implementation from [DefectVision Pro](https://github.com/unratedaadi/defectvision-pro/) is the reuse candidate; it has not yet been imported. No EfficientAD implementation was found there.

## Manifest

Use JSONL with one event per line. Required fields: `event_id`, `product_id`, `batch_id`, timezone-aware `timestamp`, `rgb_path`, `depth_path`, and integer `label` (0 normal, 1 defective). Defective events require `mask_path`. Media paths are relative to a private data root. RGB and depth must represent the same verified production event. Keep factory data out of Git. Software fixtures in tests do not constitute research evidence.

## Current limits

The geometry baseline requires registered, same-unit depth and a reference depth image from a matching product pose. It has no learned calibration or verified performance. Early fusion currently concatenates aligned feature grids; late fusion combines externally calibrated scores. Neither is an end-to-end trained detector yet. See [implementation plan](IMPLEMENTATION_PLAN.md).

## Application and score evaluation

Start the API with `uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8000` and the UI with `npm --prefix frontend run dev`. The API stores inspection records in local SQLite by default; set `MIM_DATABASE_URL` for another SQLAlchemy database. The UI reads the API through Vite's local proxy. API docs are at `/docs`. This is a research workspace, not a finished factory deployment.

To compare precomputed model scores, use `uv run --locked python scripts/evaluate_scores.py scores.jsonl report.json`. Each row must contain `event_id`, `batch_id`, `split` (`validation` or `test`), integer `label`, `rgb_score`, and `depth_score`. Scores must come from actual model inference on verified paired events. Validation groups calibrate scales and thresholds; test groups are held out. The report does not invent metrics. Early feature concatenation and a trainable pixel-level logistic baseline are present, but no model has been trained on industrial data.

## Work remaining for full acceptance

PatchCore training integration and checkpoint validation; independently sourced EfficientAD; registered paired factory depth and masks; trained early fusion; pixel AUPRO; sensor models and verified event association; PostgreSQL migrations and background workers; full dashboard views and exports; edge benchmarking on target hardware; manuscript and presentation. These require substantial implementation and, for scientific claims, permissioned data. None is marked complete.

## Paired prototype inference

The optional RGB group (`uv sync --locked --group rgb --group dev`) installed and imported successfully on this Apple M4. To fit the registered normal-depth baseline:

```sh
uv run --locked python scripts/fit_geometry.py models/geometry/reference.npz data/normal-depth-1.npy data/normal-depth-2.npy --product-type part-a --meters-per-unit 1
```

Run `scripts/inspect_pair.py --help` for paired inference arguments. It requires an existing trained PatchCore checkpoint, its training configuration, a fitted geometry reference, and positive score scales derived from validation data. It writes separate RGB/depth heatmaps and a JSON result. The existing DefectVision Pro PatchCore training pipeline is the candidate source for the checkpoint; no trained checkpoint ships here. Anomalib 2.7.0 also provides an EfficientAd model, but its training and inference integration is still pending.

Depth inputs must be spatially registered, in a shared coordinate frame and unit, and match the reference product type and pose. This prototype does not establish that any real factory pair meets those conditions.

## Public paired benchmark

The project can validate an extracted MVTec 3D-AD category with `scripts/validate_mvtec3d.py`. See [benchmark data status](docs/benchmark_data_status.md) for acquisition, license, storage and checkpoint-version details. The dataset itself is not included in Git.

## Existing RGB benchmark audit

The separate local PatchCore/EfficientAD project has saved KolektorSDD reports and checkpoints. This repository includes a read-only consistency auditor and [a clearly scoped summary](docs/local_rgb_baseline.md); it does not claim to reproduce those metrics or fuse them with depth.
