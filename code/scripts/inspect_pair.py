"""Inspect one verified paired product event using existing trained artifacts."""
import argparse
from pathlib import Path
import yaml
from industrial_monitoring.geometry_model import ReferenceDepthModel
from industrial_monitoring.inspection import inspect_pair
from industrial_monitoring.rgb import PatchCorePredictor

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--event-id', required=True)
parser.add_argument('--rgb', type=Path, required=True)
parser.add_argument('--depth', type=Path, required=True)
parser.add_argument('--patchcore-checkpoint', type=Path, required=True)
parser.add_argument('--patchcore-config', type=Path, required=True)
parser.add_argument('--geometry-model', type=Path, required=True)
parser.add_argument('--rgb-scale', type=float, required=True)
parser.add_argument('--depth-scale', type=float, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
args = parser.parse_args()
with args.patchcore_config.open() as stream:
    config = yaml.safe_load(stream)
rgb_predictor = PatchCorePredictor(args.patchcore_checkpoint, config, args.device)
geometry_model = ReferenceDepthModel.load(args.geometry_model)
result = inspect_pair(args.event_id, args.rgb, args.depth, rgb_predictor,
                      geometry_model, args.rgb_scale, args.depth_scale, args.output_dir)
print(result)
