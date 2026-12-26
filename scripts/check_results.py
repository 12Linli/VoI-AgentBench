#!/usr/bin/env python3
"""Independently verify a results directory against its per-case rows.

Usage:
    python3 scripts/check_results.py --results-dir results
    python3 scripts/check_results.py --results-dir /tmp/out

This checker does NOT re-run any policy. It parses the exported files and
recomputes every deterministic summary number from the per-case rows:

- ``per_case.csv`` must contain exactly the split=all run;
  ``per_case_by_split.csv`` must contain the actual dev and test runs.
  (Each split resets the RNG, so dev/test rows cannot be recovered by
  filtering the all rows -- that mismatch is what these files fix.)
- (split, policy, case_id) is unique, complete (every policy x every case
  in the split), and case ids belong to the split recorded in
  ``datasets/cases.jsonl`` (no dev/test cross-labelling).
- Per (split, policy): n, decision accuracy, mean regret, mean information
  cost, constraint-violation rate, completion / abstention rates,
  unnecessary-verification rate, mean verification efficiency, mean
  optimality gap, token_consumption (null) and the bootstrap 95% CIs are
  recomputed and compared with summary.json.
- failures.json / failures_by_split.json must equal the failure rows
  (incorrect or constraint-violating) of the matching CSV.
- Row-internal consistency: correct == (chosen == optimal),
  regret == optimal_value - net_utility, verified matches the action,
  abstained matches an empty choice, costs are non-negative.

Tolerances: summary values are rounded to 4 decimals and per-row regret /
net utility / efficiency / gap are rounded to 4 decimals, so recomputed
means can differ by up to ~1e-4; TOL = 2e-4 covers that rounding only.
Latency is wall-clock timing: it is checked to be a non-negative number,
never compared across runs. Decision differences are never ignored.

Exit code 0 = consistent, 1 = inconsistencies found (listed), 2 = usage /
unreadable input.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = 2e-4
INFO_ACTIONS = ("VERIFY", "REQUEST_INFORMATION", "REPLAN")
BOOL_FIELDS = ("correct", "constraint_violation", "verified",
               "unnecessary_verification", "completed", "abstained")
FLOAT_FIELDS = ("net_utility", "optimal_value", "regret", "info_cost",
                "latency_s")
NULLABLE_FLOAT_FIELDS = ("verification_efficiency", "optimality_gap")


def parse_bool(value, where, errors):
    if value == "True":
        return True
    if value == "False":
        return False
    errors.append(f"{where}: expected True/False, got {value!r}")
    return False


def parse_float(value, where, errors, nullable=False):
    if value == "" or value is None:
        if nullable:
            return None
        errors.append(f"{where}: missing numeric value")
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        errors.append(f"{where}: not a number: {value!r}")
        return 0.0


def load_csv_rows(path, errors):
    if not path.exists():
        errors.append(f"missing file: {path}")
        return []
    rows = []
    with open(path, newline="") as f:
        for i, raw in enumerate(csv.DictReader(f), start=2):
            where = f"{path.name}:{i}"
            row = dict(raw)
            for field in BOOL_FIELDS:
                row[field] = parse_bool(raw.get(field), f"{where} {field}", errors)
            for field in FLOAT_FIELDS:
                row[field] = parse_float(raw.get(field), f"{where} {field}", errors)
            for field in NULLABLE_FLOAT_FIELDS:
                row[field] = parse_float(raw.get(field), f"{where} {field}",
                                         errors, nullable=True)
            row["chosen"] = raw.get("chosen") or None
            row["optimal"] = raw.get("optimal") or None
            if raw.get("token_consumption") not in ("", None):
                errors.append(f"{where}: token_consumption must be empty/null "
                              f"(no LLM called), got {raw.get('token_consumption')!r}")
            rows.append(row)
    return rows


def load_json(path, errors):
    if not path.exists():
        errors.append(f"missing file: {path}")
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        errors.append(f"{path}: invalid JSON: {exc}")
        return None


def bootstrap_ci(values, rng, n_boot=2000):
    """Same convention as metrics.aggregate: percentile bootstrap of the
    mean, 2,000 resamples, indices int(0.025*n) / int(0.975*n), rounded to
    4 decimals. Reimplemented here so the check stays independent."""
    if len(values) < 2:
        return (values[0], values[0]) if values else (None, None)
    means = sorted(statistics.mean(rng.choices(values, k=len(values)))
                   for _ in range(n_boot))
    return (round(means[int(0.025 * n_boot)], 4),
            round(means[int(0.975 * n_boot)], 4))


def check_group(split, policy, rows, expected, seed, errors):
    where = f"summary[{split}][{policy}]"
    if expected is None:
        errors.append(f"{where}: missing from summary.json")
        return
    n = len(rows)
    if n == 0:
        errors.append(f"{where}: no per-case rows to recompute from")
        return
    eff = [r["verification_efficiency"] for r in rows
           if r["verification_efficiency"] is not None]
    gaps = [r["optimality_gap"] for r in rows if r["optimality_gap"] is not None]
    n_verified = sum(r["verified"] for r in rows)
    recomputed = {
        "n": n,
        "decision_accuracy": statistics.mean(r["correct"] for r in rows),
        "mean_regret": statistics.mean(r["regret"] for r in rows),
        "constraint_violation_rate": statistics.mean(
            r["constraint_violation"] for r in rows),
        "mean_verification_cost": statistics.mean(r["info_cost"] for r in rows),
        "verification_efficiency": statistics.mean(eff) if eff else None,
        "task_completion_rate": statistics.mean(r["completed"] for r in rows),
        "unnecessary_verification_rate":
            sum(r["unnecessary_verification"] for r in rows) / max(1, n_verified),
        "abstention_rate": statistics.mean(r["abstained"] for r in rows),
        "mean_optimality_gap": statistics.mean(gaps) if gaps else None,
    }
    for key, value in recomputed.items():
        want = expected.get(key, "<missing>")
        if value is None or want is None:
            if value is not want:
                errors.append(f"{where}.{key}: summary={want!r} recomputed={value!r}")
        elif key == "n":
            if want != value:
                errors.append(f"{where}.n: summary={want} recomputed={value}")
        elif abs(want - value) > TOL:
            errors.append(f"{where}.{key}: summary={want} recomputed={value:.6f} "
                          f"(diff {abs(want - value):.6f} > tol {TOL})")
    if expected.get("token_consumption") is not None:
        errors.append(f"{where}.token_consumption: must be null, "
                      f"got {expected.get('token_consumption')!r}")
    # Bootstrap CIs: aggregate() uses a fresh Random(seed) per group and
    # draws accuracy first, then regret.
    rng = random.Random(seed)
    acc_ci = bootstrap_ci([1.0 if r["correct"] else 0.0 for r in rows], rng)
    regret_ci = bootstrap_ci([r["regret"] for r in rows], rng)
    for key, ci in (("accuracy_ci95", acc_ci), ("regret_ci95", regret_ci)):
        want = expected.get(key)
        if want is None or len(want) != 2 or any(
                abs(w - c) > TOL for w, c in zip(want, ci)):
            errors.append(f"{where}.{key}: summary={want} recomputed={list(ci)}")


def check_rows(rows, label, split_ids, policies, errors):
    """Uniqueness, completeness, split membership, row consistency."""
    seen = set()
    for r in rows:
        key = (r["split"], r["policy"], r["case_id"])
        if key in seen:
            errors.append(f"{label}: duplicate row {key}")
        seen.add(key)
        if r["split"] not in split_ids:
            errors.append(f"{label}: unexpected split {r['split']!r} in {key}")
        elif r["case_id"] not in split_ids[r["split"]]:
            errors.append(f"{label}: case {r['case_id']} does not belong to "
                          f"split {r['split']} (mislabelled row {key})")
        if r["policy"] not in policies:
            errors.append(f"{label}: unknown policy {r['policy']!r}")
        # Row-internal consistency (decision fields are never ignored).
        if r["correct"] != (r["chosen"] == r["optimal"]):
            errors.append(f"{label} {key}: correct={r['correct']} but "
                          f"chosen={r['chosen']!r} optimal={r['optimal']!r}")
        if abs(r["regret"] - (r["optimal_value"] - r["net_utility"])) > TOL:
            errors.append(f"{label} {key}: regret {r['regret']} != "
                          f"optimal_value - net_utility "
                          f"({r['optimal_value']} - {r['net_utility']})")
        if r["verified"] != (r["action"] in INFO_ACTIONS):
            errors.append(f"{label} {key}: verified={r['verified']} but "
                          f"action={r['action']!r}")
        if r["abstained"] != (r["chosen"] is None):
            errors.append(f"{label} {key}: abstained={r['abstained']} but "
                          f"chosen={r['chosen']!r}")
        if r["info_cost"] < 0 or r["latency_s"] < 0:
            errors.append(f"{label} {key}: negative info_cost/latency_s")
        if not r["verified"] and r["info_cost"] != 0:
            errors.append(f"{label} {key}: info_cost {r['info_cost']} "
                          f"without an information action")
    for split, ids in split_ids.items():
        for policy in policies:
            have = {cid for (s, p, cid) in seen if s == split and p == policy}
            if have != ids:
                errors.append(
                    f"{label}: split={split} policy={policy}: "
                    f"missing {sorted(ids - have)}, extra {sorted(have - ids)}")


def failure_keys(rows):
    return {(r["split"], r["policy"], r["case_id"]) for r in rows
            if not r["correct"] or r["constraint_violation"]}


def check_failures(path, rows, errors):
    data = load_json(path, errors)
    if data is None:
        return
    if not isinstance(data, list):
        errors.append(f"{path.name}: expected a JSON list")
        return
    got = {(r.get("split"), r.get("policy"), r.get("case_id")) for r in data}
    if len(got) != len(data):
        errors.append(f"{path.name}: duplicate failure entries")
    want = failure_keys(rows)
    if got != want:
        errors.append(f"{path.name}: failure set mismatch; "
                      f"missing {sorted(want - got)}, extra {sorted(got - want)}")
    by_key = {(r["split"], r["policy"], r["case_id"]): r for r in rows}
    for entry in data:
        key = (entry.get("split"), entry.get("policy"), entry.get("case_id"))
        row = by_key.get(key)
        if row is None:
            continue
        for field in ("action", "chosen", "optimal", "correct",
                      "constraint_violation"):
            if entry.get(field) != row[field]:
                errors.append(f"{path.name} {key}: {field}="
                              f"{entry.get(field)!r} != CSV {row[field]!r}")
        for field in ("regret", "info_cost", "net_utility"):
            if abs(float(entry.get(field, 0)) - row[field]) > TOL:
                errors.append(f"{path.name} {key}: {field}="
                              f"{entry.get(field)} != CSV {row[field]}")


def check_results(results_dir: Path, cases_path: Path) -> list[str]:
    errors: list[str] = []
    # Split membership from the dataset file (independent of the runner).
    split_ids: dict[str, set[str]] = {"dev": set(), "test": set(), "all": set()}
    if not cases_path.exists():
        return [f"missing cases file: {cases_path}"]
    for line in cases_path.read_text().splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        split_ids[case["split"]].add(case["id"])
        split_ids["all"].add(case["id"])
    if split_ids["dev"] & split_ids["test"]:
        errors.append("datasets: dev/test id overlap")

    summary_doc = load_json(results_dir / "summary.json", errors)
    if summary_doc is None:
        return errors
    summary = summary_doc.get("summary", {})
    seed = summary_doc.get("seed")
    if not isinstance(seed, int):
        errors.append(f"summary.json: seed must be an int, got {seed!r}")
        seed = 0
    policies = sorted({p for split in summary.values() for p in split})
    if not policies:
        errors.append("summary.json: no policies found")

    all_rows = load_csv_rows(results_dir / "per_case.csv", errors)
    by_split_rows = load_csv_rows(results_dir / "per_case_by_split.csv", errors)

    check_rows(all_rows, "per_case.csv", {"all": split_ids["all"]},
               policies, errors)
    check_rows(by_split_rows, "per_case_by_split.csv",
               {"dev": split_ids["dev"], "test": split_ids["test"]},
               policies, errors)

    grouped: dict[tuple[str, str], list[dict]] = {}
    for r in by_split_rows + all_rows:
        grouped.setdefault((r["split"], r["policy"]), []).append(r)
    for split in ("dev", "test", "all"):
        for policy in policies:
            check_group(split, policy, grouped.get((split, policy), []),
                        summary.get(split, {}).get(policy), seed, errors)

    check_failures(results_dir / "failures.json", all_rows, errors)
    check_failures(results_dir / "failures_by_split.json", by_split_rows, errors)
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(ROOT / "results"),
                        help="directory written by run_experiment.py "
                             "(default: results/)")
    parser.add_argument("--cases", default=str(ROOT / "datasets" / "cases.jsonl"),
                        help="cases.jsonl with split assignments")
    args = parser.parse_args(argv)
    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        print(f"error: results dir not found: {results_dir}", file=sys.stderr)
        return 2
    errors = check_results(results_dir, Path(args.cases))
    if errors:
        print(f"FAILED: {len(errors)} inconsistency(ies) in {results_dir}")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"OK: {results_dir} summary recomputes exactly from per-case rows "
          f"(dev/test from per_case_by_split.csv, all from per_case.csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
