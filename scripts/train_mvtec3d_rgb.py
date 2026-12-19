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
args = parser.parse_args()
rows = scan_category(args.dataset_root,args.category)
normal_train = [row.rgb_path for row in rows if row.split == 'train' and row.defect_type == 'good']
checkpoint,config = train_patchcore(normal_train,args.output,device=args.device)
print(checkpoint)
print(config)
