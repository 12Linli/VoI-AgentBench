#!/usr/bin/env python3
"""Audit the synthetic case set: duplicates, category balance, difficulty.

Usage:
    python3 scripts/audit_cases.py                 # human-readable summary
    python3 scripts/audit_cases.py --json out.json # also write full report
    python3 scripts/audit_cases.py --strict        # warnings also fail

Exit code 1 if the audit finds errors (exact/structural duplicates,
unknown categories, split id overlap), or warnings under --strict.
Descriptive statistics over hand-constructed synthetic cases only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voi_agentbench.cases import CASES, split_cases  # noqa: E402
from voi_agentbench.quality import audit_cases  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", metavar="PATH",
                        help="write the full JSON report to PATH")
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero on warnings as well as errors")
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.6,
                        help="token Jaccard threshold for near-duplicate "
                             "text warnings (default 0.6)")
    args = parser.parse_args(argv)

    dev, test = split_cases()
    report = audit_cases(
        CASES,
        near_duplicate_threshold=args.near_duplicate_threshold,
        splits={"dev": dev, "test": test},
    )

    bal = report["category_balance"]
    diff = report["difficulty"]
    print(f"cases: {report['n_cases']} (synthetic, hand-constructed)")
    print(f"category counts: {bal['counts']}")
    print(f"balance: max/min={bal['max_min_ratio']} "
          f"chi2_vs_uniform={bal['chi_square_vs_uniform']} "
          f"(df={bal['chi_square_df']}) "
          f"normalised_entropy={bal['normalised_entropy']}")
    print(f"difficulty buckets (regret of acting unchecked): {diff['buckets']} "
          f"shares={diff['bucket_shares']}")
    print(f"mean regret_no_info={diff['mean_regret_no_info']} "
          f"max={diff['max_regret_no_info']} "
          f"verify_affordable={diff['verify_affordable']} "
          f"verify_pays={diff['verify_pays']} "
          f"abstain_optimal={diff['abstain_optimal']} "
          f"observed_best_infeasible={diff['observed_best_infeasible']}")
    print(f"distinct shapes: {report['shapes']['n_distinct_shapes']}; "
          f"largest shape group: "
          f"{len(report['shapes']['largest_shape_groups'][0])} cases")
    for name in ("dev", "test"):
        s = report["splits"][name]
        print(f"split {name}: n={s['n_cases']} "
              f"counts={s['category_balance']['counts']} "
              f"buckets={s['difficulty']['buckets']}")
    print(f"split id overlap: {report['splits']['id_overlap']}")
    for e in report["errors"]:
        print(f"ERROR {e['code']}: {e.get('case_ids', e)}")
    for w in report["warnings"]:
        print(f"warning {w['code']}: "
              f"{w.get('case_ids', w.get('note', ''))}")
    print("OK" if report["ok"] else "FAILED (errors above)")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json}")

    if report["errors"] or (args.strict and report["warnings"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
