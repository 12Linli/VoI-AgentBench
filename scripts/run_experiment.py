#!/usr/bin/env python3
"""Run the offline baselines and write results.

Usage:
    python3 scripts/run_experiment.py 42                    # -> results/
    python3 scripts/run_experiment.py 42 --out-dir /tmp/out # -> /tmp/out

Writes summary.json, per_case.csv (split=all), per_case_by_split.csv
(actual dev/test runs), failures.json, failures_by_split.json and charts.
Verify the output independently with scripts/check_results.py.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from voi_agentbench.runner import run  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", nargs="?", type=int, default=42,
                        help="random seed (default 42)")
    parser.add_argument("--out-dir", default=str(ROOT / "results"),
                        help="output directory (default: results/)")
    args = parser.parse_args()
    summary = run(seed=args.seed, out_dir=args.out_dir)
    for split in ("dev", "test"):
        print(f"== {split} ==")
        for name, m in summary[split].items():
            print(name, "acc", m["decision_accuracy"], m["accuracy_ci95"],
                  "regret", m["mean_regret"], m["regret_ci95"],
                  "viol", m["constraint_violation_rate"],
                  "cost", m["mean_verification_cost"])
    print(f"wrote {args.out_dir}")
