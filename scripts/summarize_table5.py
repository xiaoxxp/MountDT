"""Recreate the fixed-teacher distillation summary from the per-run CSV."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev


METHODS = ("MIMIC", "MGD", "CWD", "PKD")
METRICS = ("mAP50", "mAP50_95", "AP50_Mounting", "AP50_oestrus_1", "AP50_oestrus_2", "F1")
SOURCE = Path(__file__).resolve().parents[1] / "results" / "table5_distillation_runs.csv"


def summarize(path):
    runs = {method: {} for method in METHODS}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            method, seed = row["method"], row["seed"]
            if method not in runs or seed in runs[method]:
                raise ValueError(f"Unexpected method or duplicate run: {method} / {seed}")
            runs[method][seed] = row
    seeds = set(runs["PKD"])
    if len(seeds) != 3 or any(set(group) != seeds for group in runs.values()):
        raise ValueError("Require the same three paired seeds for all four methods")
    for method, group in runs.items():
        statistics = []
        for metric in METRICS:
            values = [float(row[metric]) for row in group.values()]
            if any(not 0 <= value <= 100 for value in values):
                raise ValueError(f"{method} {metric} must be in [0, 100]")
            statistics.append(f"{mean(values):.2f} ± {stdev(values):.2f}")
        yield method, *statistics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    args = parser.parse_args()
    rows = [("Method", *METRICS), ("---",) * (len(METRICS) + 1), *summarize(args.input)]
    for row in rows:
        print("| " + " | ".join(row) + " |")
