"""Validate one extracted MVTec 3D-AD category without copying media."""
import argparse
from pathlib import Path
from collections import Counter
from industrial_monitoring.mvtec3d import scan_category

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
parser.add_argument('category')
args = parser.parse_args()
rows = scan_category(args.root, args.category)
print(dict(Counter((row.split, row.defect_type) for row in rows)))
