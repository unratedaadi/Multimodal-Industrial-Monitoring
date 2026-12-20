# Paired benchmark data and checkpoint status

## MVTec 3D-AD

The official MVTec 3D-AD Cable Gland category was downloaded after the user authorized the required noncommercial acknowledgment. Archive SHA-256: `63728f5ab3b37feaa03a796eefd44e572afe74e49b28e8fc3b19ec98838aeaed`. It contains 331 aligned RGB/XYZ samples and masks for anomalous test samples. Local validation passed. Its CC BY-NC-SA 4.0 terms apply; data and trained weights are ignored by Git.

The Cookie category was subsequently downloaded from the same official source (archive SHA-256 `43ba4677564df2544dd822e0c21b013faf795d4fc33ba8f9e19071ed712e047a`). Its 363 pairs and masks passed local validation. The frozen comparison and official localization results are in [the Cookie report](mvtec3d_cookie_experiment.md).

The category, archive, checkpoint, generated maps, and MVTec evaluation code live under `~/ResearchData/MultimodalIndustrialMonitoring/MVTec3DAD`. Both project checkouts contain ignored symlinks at `research/data/raw/mvtec3d/cable_gland`, `research/models/mvtec3d/cable_gland`, and `research/outputs/mvtec3d/cable_gland`. The first public experiment, including MVTec's official localization metrics, is in [the Cable Gland report](mvtec3d_cable_gland_experiment.md). The public dataset has no factory batch identifiers and cannot establish group-held-out factory performance.

## Local RGB assets

A separate local project under `~/Documents/iit delhi projects/Project 1- PatchCore and EfficientAD reproduced with benchmark results/` contains KolektorSDD RGB images, masks, benchmark reports, and PatchCore/EfficientAD checkpoints. Its run configurations identify Anomalib 1.2.0 and 256-pixel inputs. This project uses Anomalib 2.7.0. Those checkpoints were not used for MVTec inference; a new category-specific PatchCore checkpoint was trained and loaded. No images or weights from the separate project were copied into Git.

## Factory research boundary

No permissioned paired factory RGB/3D data with verified event and batch IDs has been supplied. The public MVTec experiment is a reproducible benchmark, not a factory validation or deployment claim.
