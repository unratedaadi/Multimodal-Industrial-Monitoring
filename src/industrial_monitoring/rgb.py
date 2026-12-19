"""RGB inference adapter for calibrated Anomalib PatchCore artifacts.

The checkpoint must be produced by the audited DefectVision Pro training pipeline.
No training or benchmark result is implied by this adapter.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps


class PatchCorePredictor:
    def __init__(self, checkpoint: Path, config: dict, device: str = "cpu"):
        import torch
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel
        from torchvision import transforms
        self.torch = torch
        self.device = device
        self.transform = transforms.Compose([
            transforms.Resize((config["image_size"], config["image_size"]), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])
        self.model = PatchcoreModel(layers=config["layers"], backbone=config["backbone"], pre_trained=False, num_neighbors=config["num_neighbors"])
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model = self.model.to(device).eval()

    def __call__(self, image_path: Path) -> tuple[float, np.ndarray]:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            sample = self.transform(image).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            output = self.model(sample)
        score = float(output.pred_score.reshape(-1)[0].item())
        heatmap = output.anomaly_map.squeeze().detach().cpu().numpy()
        if heatmap.ndim != 2 or not np.isfinite(heatmap).all() or not np.isfinite(score):
            raise ValueError("invalid PatchCore output")
        return score, heatmap


def train_patchcore(normal_images: list[Path], output_dir: Path, *, image_size: int = 224,
                    max_patches: int = 20000, coreset_ratio: float = .05, seed: int = 42,
                    device: str = "cpu") -> tuple[Path, Path]:
    """Fit an Anomalib 2.7 PatchCore memory bank on normal RGB images only.

    The output checkpoint is compatible with :class:`PatchCorePredictor`.
    We bound candidate patches to avoid exhausting development-machine RAM.
    """
    import json
    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    from torchvision import transforms

    if not normal_images or image_size < 64 or max_patches < len(normal_images) or not 0 < coreset_ratio <= 1:
        raise ValueError("invalid PatchCore training inputs or patch budget")
    if device not in {"cpu", "mps"} or (device == "mps" and not torch.backends.mps.is_available()):
        raise ValueError("requested device unavailable")
    config = {"backbone": "resnet18", "layers": ["layer2", "layer3"], "image_size": image_size,
              "num_neighbors": 1, "max_patches": max_patches, "coreset_ratio": coreset_ratio, "seed": seed}
    torch.manual_seed(seed)
    random = torch.Generator().manual_seed(seed)
    transform = transforms.Compose([transforms.Resize((image_size, image_size), antialias=True),
                                    transforms.ToTensor(),
                                    transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
    model = PatchcoreModel(layers=config["layers"], backbone=config["backbone"],
                           pre_trained=True, num_neighbors=1).to(device).train()
    model.feature_extractor.eval()
    selected = []
    with torch.no_grad():
        for index, path in enumerate(normal_images):
            with Image.open(path) as source:
                sample = transform(ImageOps.exif_transpose(source).convert("RGB")).unsqueeze(0).to(device)
            embedding = model(sample).cpu()
            model.embedding_store.clear()
            quota = max_patches * (index + 1) // len(normal_images) - max_patches * index // len(normal_images)
            selected.append(embedding[torch.randperm(len(embedding), generator=random)[:quota]])
    model = model.cpu()
    model.embedding_store.append(torch.cat(selected))
    model.subsample_embedding(coreset_ratio)
    if len(model.memory_bank) == 0:
        raise ValueError("empty PatchCore memory bank")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "patchcore.pt"
    settings = output_dir / "config.json"
    torch.save(model.state_dict(), checkpoint)
    settings.write_text(json.dumps(config, indent=2) + "\n")
    return checkpoint, settings
