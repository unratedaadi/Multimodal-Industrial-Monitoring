# Research artifacts

This folder holds the implementation plan, evidence and experiment reports, and machine-readable benchmark results.

- [`docs/`](docs/) — study protocols, dataset provenance, audits, and interpretation.
- [`results/`](results/) — small JSON summaries of measured public benchmark results.
- `data/`, `models/`, `outputs/` — ignored local links to licensed MVTec data, trained checkpoints, and dense prediction maps. Their large contents are stored under `~/ResearchData/MultimodalIndustrialMonitoring/MVTec3DAD` and are not published in Git.

The two completed public-category comparisons are [Cable Gland](docs/mvtec3d_cable_gland_experiment.md) and [Cookie](docs/mvtec3d_cookie_experiment.md). Neither is a factory validation or a deployment claim. No permissioned paired factory data or edge-device measurement is available.

The [robust Z ablation](docs/robust_z_ablation.md) adds an exploratory depth model, uncertainty intervals, and defect-type failure analysis on those two previously evaluated categories.

Run experiments from [`../code/`](../code/) using the commands in the repository [README](../README.md).
