#!/usr/bin/env python3
"""Export datasets/cases.jsonl from src/voi_agentbench/cases.py.

Usage:
    python3 scripts/export_cases.py           # rewrite datasets/cases.jsonl
    python3 scripts/export_cases.py --check   # fail if the file is stale

cases.py is the source of truth; cases.jsonl is a generated mirror
(including internal annotations and hidden truth -- it is a dataset file
for scoring/recomputation, not an agent-visible prompt). A unit test also
asserts the two agree, so they cannot silently drift.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voi_agentbench.cases import CASES, split_cases  # noqa: E402


def render_cases_jsonl() -> str:
    dev, test = split_cases()
    split_of = {c.id: "dev" for c in dev} | {c.id: "test" for c in test}
    lines = []
    for c in CASES:
        lines.append(json.dumps({
            "id": c.id,
            "category": c.category,
            "title": c.title,
            "description": c.description,
            "visible_title": c.visible_title,
            "visible_description": c.visible_description,
            "options": [
                {"name": o.name, "display_name": o.visible_name,
                 "true_utility": o.true_utility,
                 "observed_utility": o.observed_utility,
                 "feasible_true": o.feasible_true,
                 "feasible_observed": o.feasible_observed}
                for o in c.options
            ],
            "uncertainty": c.uncertainty,
            "verify_cost": c.verify_cost,
            "request_cost": c.request_cost,
            "budget": c.budget,
            "stakes": c.stakes,
            "missing_info": c.missing_info,
            "conflict": c.conflict,
            "dynamic_change": c.dynamic_change,
            "split": split_of[c.id],
            "optimal_value": c.optimal_value,
        }))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="only verify datasets/cases.jsonl is in sync")
    parser.add_argument("--out", default=str(ROOT / "datasets" / "cases.jsonl"),
                        help="output path (default: datasets/cases.jsonl)")
    args = parser.parse_args(argv)
    rendered = render_cases_jsonl()
    out = Path(args.out)
    if args.check:
        if not out.exists() or out.read_text() != rendered:
            print(f"STALE: {out} differs from cases.py; "
                  f"run python3 scripts/export_cases.py")
            return 1
        print(f"OK: {out} is in sync with cases.py")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered)
    print(f"wrote {out} ({len(CASES)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
