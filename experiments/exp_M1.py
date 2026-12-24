"""Compact-plant comparison across eleven plant families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.experiments.specs import PAPER_SEEDS, TABLE1_METHODS
from src.experiments.synthetic_plants import FAMILIES, current_invariance
from src.experiments.synthetic_suite import calibrate, evaluate_job
from utils.io import write_csv, write_json


ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "exp_M1"
METHODS = TABLE1_METHODS + ("matched_pulse",)
GAINS = (0.20, 0.50)
BUDGETS = (1,)
METRICS = {
    "severity_crps": "min",
    "interval_coverage": "max",
    "compensation_error": "min",
    "probes_to_confident": "min",
    "worst_mechanism_error": "min",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--family", action="append", dest="families")
    arguments = parser.parse_args()
    trials = 4 if arguments.smoke else 40
    seeds = (0,) if arguments.smoke else PAPER_SEEDS
    families = tuple(arguments.families or FAMILIES)

    ROOT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float]] = []
    premise: dict[str, float] = {}
    for family_name in families:
        family = FAMILIES[family_name]
        premise[family_name] = current_invariance(family, 11)
        print(
            f"[exp_M1] {family_name}: calibrating shared channel "
            f"(dormancy MSE {premise[family_name]:.2e})"
        )
        edges, channel = calibrate(family)
        for true_gain in GAINS:
            for budget in BUDGETS:
                for method in METHODS:
                    for seed in seeds:
                        rows.append(
                            evaluate_job(
                                family_name,
                                method,
                                seed,
                                trials=trials,
                                true_gain=true_gain,
                                stage2_budget=budget,
                                edges=edges,
                                channel=channel,
                            )
                        )
                    print(f"  {family_name} g={true_gain} {method}: done")

    write_csv(ROOT / "aggregate.csv", rows)

    report: dict = {"dormancy_mse": premise, "metrics": {}}
    for metric, mode in METRICS.items():
        report["metrics"][metric] = {}
        for family_name in families:
            means = {}
            for method in METHODS:
                values = [
                    row[metric]
                    for row in rows
                    if row["family"] == family_name
                    and row["method"] == method
                    and np.isfinite(row[metric])
                ]
                if values:
                    means[method] = float(np.mean(values))
            if not means:
                continue
            order = sorted(means, key=means.get, reverse=(mode == "max"))
            report["metrics"][metric][family_name] = {
                "mode": mode,
                "means": means,
                "ranking": order,
                "ours_rank": order.index("ours") + 1,
            }
    write_json(ROOT / "report.json", report)

    print("\nrank of EG-MPT (out of 9 methods), every metric and family:")
    header = f"{'metric':<24}" + "".join(f"{f[:11]:>12}" for f in families)
    print(header)
    for metric in METRICS:
        line = f"{metric:<24}"
        for family_name in families:
            entry = report["metrics"][metric].get(family_name)
            line += f"{entry['ours_rank']:>12}" if entry else f"{'-':>12}"
        print(line)
    print(f"\nwrote {ROOT}")
    print(json.dumps(report["dormancy_mse"], indent=2))


if __name__ == "__main__":
    main()
