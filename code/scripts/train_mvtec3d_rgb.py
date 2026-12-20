"""Train a PatchCore RGB baseline on official MVTec 3D-AD normal training images."""
import argparse
from pathlib import Path
from industrial_monitoring.mvtec3d import scan_category
from industrial_monitoring.rgb import train_patchcore

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('dataset_root', type=Path)
parser.add_argument('category')
parser.add_argument('output', type=Path)
parser.add_argument('--device', choices=['cpu','mps'], default='cpu')
parser.add_argument('--image-size', type=int, default=224)
parser.add_argument('--max-patches', type=int, default=10000)
parser.add_argument('--coreset-ratio', type=float, default=.05)
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()
rows = scan_category(args.dataset_root,args.category)
normal_train = [row.rgb_path for row in rows if row.split == 'train' and row.defect_type == 'good']
checkpoint,config = train_patchcore(normal_train,args.output,device=args.device,
                                    image_size=args.image_size,max_patches=args.max_patches,
                                    coreset_ratio=args.coreset_ratio,seed=args.seed)
print(checkpoint)
print(config)
