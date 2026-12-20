import argparse
from pathlib import Path
from industrial_monitoring.experiment import evaluate_score_table

parser = argparse.ArgumentParser(description="Evaluate precomputed paired RGB/depth scores")
parser.add_argument("scores", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
evaluate_score_table(args.scores, args.output)
