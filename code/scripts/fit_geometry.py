"""Fit a reference from explicitly selected normal, registered depth files."""
import argparse
from pathlib import Path
from industrial_monitoring.geometry_model import ReferenceDepthModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("normals", nargs="+", type=Path)
parser.add_argument("--product-type", required=True)
parser.add_argument("--meters-per-unit", type=float, required=True)
args = parser.parse_args()
ReferenceDepthModel.fit(args.normals, args.product_type, args.meters_per_unit).save(args.output)
