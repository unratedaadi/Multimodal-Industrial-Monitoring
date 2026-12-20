"""Audit a saved PatchCore or EfficientAD benchmark from the separate RGB project."""
import argparse
import json
from pathlib import Path
from industrial_monitoring.legacy_rgb import audit_report

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('legacy_root', type=Path)
parser.add_argument('report', type=Path)
args = parser.parse_args()
print(json.dumps(audit_report(args.legacy_root, args.report), indent=2))
