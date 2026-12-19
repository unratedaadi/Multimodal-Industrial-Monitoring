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
