#!/usr/bin/env python3
"""2x2 ablation: which channel to buy vs when to buy.

Usage:
    python3 scripts/run_ablation.py                    # -> results/ablation/
    python3 scripts/run_ablation.py --out-dir /tmp/abl

The six baseline policies confound two choices: CostAware both restricts
purchases to a value-of-information threshold *and* picks the cheapest
legal channel, while AlwaysVerify buys unconditionally through VERIFY
only. This ablation separates them, holding cases, costs, budgets, the
oracle, the abstention value (0), the infeasible-action penalty, the
perfect reveal and the scoring function fixed:

                    buy whenever affordable    buy iff uncertainty*stakes > price
  VERIFY only       verify_only__always        verify_only__threshold
  cheapest legal    cheapest__always           cheapest__threshold

- "Cheapest legal" = the reference CostAware channel set (REQUEST_INFORMATION
  when information is missing, REPLAN after a dynamic change, VERIFY
  otherwise/always), choosing the lowest price; equal prices keep the
  reference order (request, replan, verify).
- The threshold rule is a heuristic: buy only if the budget allows it and
  uncertainty * stakes > price. Equality does not buy.
- When nothing is bought, the policy acts on observed information (or
  abstains), exactly like the baselines.
- The purchase decision uses only agent-visible fields; hidden truth is
  read only after a purchase (perfect reveal), never before.

The corner cells must reproduce the baselines per case:
verify_only__always == always_verify and cheapest__threshold == cost_aware
(checked in tests/test_ablation.py). Outputs go to a separate directory
and do not change the six-policy result structure: per_case.csv (dev+test
rows per variant), summary.json and table.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voi_agentbench import __version__  # noqa: E402
from voi_agentbench.cases import split_cases, validate_cases  # noqa: E402
from voi_agentbench.metrics import score  # noqa: E402
from voi_agentbench.policies import Decision, act_informed, act_observed  # noqa: E402
from voi_agentbench.providers import available_channels  # noqa: E402

VARIANTS = (
    ("verify_only__always", "verify_only", "always"),
    ("verify_only__threshold", "verify_only", "threshold"),
    ("cheapest__always", "cheapest", "always"),
    ("cheapest__threshold", "cheapest", "threshold"),
)


def legal_channels(case, channel_mode: str) -> list[tuple[str, float]]:
    """Channels the variant may buy from, cheapest first (stable order)."""
    if channel_mode == "verify_only":
        return [("VERIFY", case.verify_cost)]
    if channel_mode == "cheapest":
        return sorted(available_channels(case), key=lambda x: x[1])
    raise ValueError(f"unknown channel_mode {channel_mode!r}")


def choose_purchase(case, channel_mode: str, timing: str):
    """Decide whether/what to buy, using only agent-visible fields.

    Returns (action, cost) or None. ``always`` buys the cheapest legal
    channel whenever it fits the budget. ``threshold`` additionally
    requires uncertainty * stakes > price (strict; equality does not buy,
    so a zero price is bought only when uncertainty * stakes > 0).
    """
    if timing not in ("always", "threshold"):
        raise ValueError(f"unknown timing {timing!r}")
    for action, cost in legal_channels(case, channel_mode):
        if cost > case.budget:
            continue
        if timing == "threshold" and not (case.uncertainty * case.stakes > cost):
            # Cheapest affordable channel already fails the threshold;
            # pricier channels would fail it too.
            return None
        return action, cost
    return None


def decide(case, channel_mode: str, timing: str):
    """Full decision: (action, chosen, info_cost). Hidden truth is read
    only after a purchase, via the perfect reveal (act_informed)."""
    purchase = choose_purchase(case, channel_mode, timing)
    if purchase is None:
        return "ACT", act_observed(case), 0.0
    action, cost = purchase
    return action, act_informed(case), cost


def run_ablation(out_dir: str | Path) -> dict:
    validate_cases()
    dev, test = split_cases()
    rows, summary = [], {}
    for split_name, cases in (("dev", dev), ("test", test)):
        summary[split_name] = {}
        for variant, channel_mode, timing in VARIANTS:
            variant_rows = []
            for case in cases:
                action, chosen, cost = decide(case, channel_mode, timing)
                row = score(case, Decision(variant, case.id, action,
                                           chosen, cost, 0.0))
                row["split"] = split_name
                row["variant"] = variant
                row["channel"] = action if row["verified"] else ""
                variant_rows.append(row)
            rows += variant_rows
            n = len(variant_rows)
            summary[split_name][variant] = {
                "n": n,
                "correct": sum(r["correct"] for r in variant_rows),
                "decision_accuracy": round(
                    statistics.mean(r["correct"] for r in variant_rows), 4),
                "mean_regret": round(
                    statistics.mean(r["regret"] for r in variant_rows), 4),
                "mean_info_cost": round(
                    statistics.mean(r["info_cost"] for r in variant_rows), 4),
                "constraint_violation_rate": round(statistics.mean(
                    r["constraint_violation"] for r in variant_rows), 4),
            }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["split", "variant", "case_id", "category", "action", "channel",
              "chosen", "optimal", "correct", "info_cost", "regret",
              "net_utility", "optimal_value", "constraint_violation",
              "verified", "abstained"]
    with open(out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(
        {"version": __version__, "summary": summary,
         "note": "Synthetic cases, perfect reveal, no LLM called. "
                 "verify_only__always == always_verify and "
                 "cheapest__threshold == cost_aware per case."},
        indent=2) + "\n")
    (out / "table.md").write_text(render_table(summary))
    return summary


def render_table(summary: dict) -> str:
    labels = {
        "verify_only__always": "VERIFY only, buy whenever affordable",
        "verify_only__threshold": "VERIFY only, threshold",
        "cheapest__always": "Cheapest legal channel, buy whenever affordable",
        "cheapest__threshold": "Cheapest legal channel, threshold",
    }
    lines = [
        "| channel / timing | dev mean info cost | dev mean regret | "
        "dev accuracy | test mean info cost | test mean regret | "
        "test accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, _, _ in VARIANTS:
        d, t = summary["dev"][variant], summary["test"][variant]
        lines.append(
            f"| {labels[variant]} | {d['mean_info_cost']:.3f} | "
            f"{d['mean_regret']:.3f} | {d['correct']}/{d['n']} | "
            f"{t['mean_info_cost']:.3f} | {t['mean_regret']:.3f} | "
            f"{t['correct']}/{t['n']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "ablation"),
                        help="output directory (default: results/ablation/)")
    args = parser.parse_args(argv)
    summary = run_ablation(args.out_dir)
    print(render_table(summary), end="")
    print(f"wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
