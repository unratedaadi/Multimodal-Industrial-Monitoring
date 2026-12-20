"""Unsupervised early RGB+XYZ feature fusion for normal-only training."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from .mvtec3d import xyz_to_depth


def paired_features(rgb_path: Path, xyz_path: Path, grid_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Aligned RGB, Z and Z-gradient features on a coarse grid."""
    with Image.open(rgb_path) as source:
        full_rgb = ImageOps.exif_transpose(source).convert('RGB')
        source_shape = (full_rgb.height, full_rgb.width)
        rgb = np.asarray(full_rgb.resize((grid_size,grid_size)),dtype=np.float32)/255
    z = xyz_to_depth(xyz_path)
    if z.shape[:2] != source_shape:
        raise ValueError('RGB and XYZ dimensions differ')
    valid = np.isfinite(z)
    filled = np.nan_to_num(z,nan=0.0)
    z_small = np.asarray(Image.fromarray(filled,mode='F').resize((grid_size,grid_size),Image.Resampling.BILINEAR),dtype=np.float32)
    valid_small = np.asarray(Image.fromarray(valid.astype(np.uint8)*255).resize((grid_size,grid_size),Image.Resampling.NEAREST))>0
    gy,gx = np.gradient(z_small)
    features = np.concatenate((rgb,z_small[...,None],gx[...,None],gy[...,None]),axis=-1)
    if not np.isfinite(features).all(): raise ValueError('nonfinite early-fusion features')
    return features,valid_small


class NormalEarlyFusion:
    def __init__(self, grid_size: int=64, seed: int=42):
        if grid_size < 8: raise ValueError('grid_size too small')
        self.grid_size=grid_size
        self.seed=seed
        self.scaler=StandardScaler()
        self.model=IsolationForest(n_estimators=100,max_samples=256,random_state=seed,n_jobs=1)
        self.fitted=False

    def fit(self, pairs: list[tuple[Path,Path]], max_patches: int=50000):
        if not pairs or max_patches < 256: raise ValueError('normal pairs and patch budget required')
        rng=np.random.default_rng(self.seed)
        quota=max(1,max_patches//len(pairs))
        selected=[]
        for rgb,xyz in pairs:
            features,valid=paired_features(rgb,xyz,self.grid_size)
            rows=features[valid]
            if len(rows)==0: raise ValueError('pair has no valid XYZ pixels')
            selected.append(rows[rng.choice(len(rows),size=min(len(rows),quota),replace=False)])
        train=np.concatenate(selected)
        self.model.fit(self.scaler.fit_transform(train))
        self.fitted=True
        return self

    def predict(self,rgb_path: Path,xyz_path: Path) -> tuple[float,np.ndarray]:
        if not self.fitted: raise ValueError('early fusion model not fitted')
        features,valid=paired_features(rgb_path,xyz_path,self.grid_size)
        scores=-self.model.score_samples(self.scaler.transform(features.reshape(-1,features.shape[-1]))).reshape(valid.shape)
        scores[~valid]=0
        return float(np.quantile(scores[valid],.95)),scores.astype(np.float32)
