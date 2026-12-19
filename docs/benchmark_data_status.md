# Benchmark acquisition and local RGB reuse

## Local RGB assets

A separate local project under `~/Documents/iit delhi projects/Project 1- PatchCore and EfficientAD reproduced with benchmark results/` contains KolektorSDD RGB images, masks, benchmark reports, and PatchCore/EfficientAD checkpoints. Its run configurations identify Anomalib **1.2.0** and 256-pixel inputs. The current multimodal project uses Anomalib **2.7.0**. These checkpoint formats are not assumed compatible; use the original project's runtime for verified predictions until an adapter is tested. The source project is left unchanged. No images or weights are copied into this repository.

## Paired 3D benchmark

[MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) is the selected public benchmark for paired RGB and 3D anomaly research. Its official download currently requires a form with name, email and acknowledgment of the noncommercial-use restriction. The user must complete that form. The dataset is licensed CC BY-NC-SA 4.0. Do not put its images or scans in this Git repository.

The full dataset is roughly 13 GB uncompressed in published descriptions, while this Mac recently had about 11 GB free. Download one category if offered, or prepare external storage before taking the full archive. Once extracted, run `uv run --locked python scripts/validate_mvtec3d.py /path/to/mvtec_3d_anomaly_detection bagel` (substitute an actual category). The validator checks RGB/XYZ pairs, dimensions, and defect masks; it retains the official split labels. It does not fabricate factory batch IDs or timestamps.

No paired MVTec 3D-AD dataset is currently present locally. The existing KolektorSDD RGB-only images cannot be treated as RGB/3D pairs.

## Evaluation functions prepared

The repository implements pixel AUROC, AUPRO (per connected defect region, normalized to false-positive rate 0.3 by default), and a deterministic missing-modality score fallback. These functions have software fixtures but have not been applied to MVTec 3D-AD data. Once data is obtained, preserve official train/test partitions and keep threshold calibration on validation images only.
