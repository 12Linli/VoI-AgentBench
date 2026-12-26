from __future__ import annotations
import csv, json, random
from pathlib import Path
from . import __version__
from .cases import CASES, validate_cases, split_cases
from .policies import POLICIES
from .metrics import score, aggregate
from .providers import PROMPT_VERSION

SPLIT_RULE = ("deterministic stratified dev/test split: alternating cases "
              "within each category (dev = even positions, test = odd), "
              "25/25, disjoint ids; 'all' is the full 50-case set")


def run(seed: int = 42, out_dir: str | Path = "results") -> dict:
    """Run all baselines and write per-case rows + summary to ``out_dir``.

    Each split (dev, test, all) is an independent run: the RNG is reset to
    ``seed`` for every (split, policy) pair, preserving the historical
    random streams and summary numbers. Because of that, rows for one split
    cannot be recovered by filtering another split's rows (the random
    policy draws differ). Two row files are therefore written from the
    same computation, without any resampling at export time:

    - ``per_case.csv``: the ``all`` run only (300 rows, split=all),
      unchanged field order and semantics.
    - ``per_case_by_split.csv``: the actual dev and test runs
      (150 + 150 rows, split=dev/test). Use this file to recompute the
      dev/test summary numbers row by row.

    ``failures.json`` keeps its historical all-run semantics;
    ``failures_by_split.json`` is the matching dev+test failure list.
    """
    validate_cases()
    dev, test = split_cases()
    splits = {"dev": dev, "test": test, "all": CASES}
    rows_by_split: dict[str, list[dict]] = {}
    summary = {}
    for split_name, cases in splits.items():
        summary[split_name] = {}
        rows_by_split[split_name] = []
        for policy in POLICIES:
            rng = random.Random(seed)  # same seed per policy: fair + reproducible
            rows = [score(c, policy.run(c, rng)) for c in cases]
            for r in rows:
                r["split"] = split_name
            rows_by_split[split_name] += rows
            summary[split_name][policy.name] = aggregate(rows, seed=seed)
    all_rows = rows_by_split["all"]
    by_split_rows = rows_by_split["dev"] + rows_by_split["test"]

    def failures(rows):
        return [r for r in rows if not r["correct"] or r["constraint_violation"]]

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(
        {"seed": seed, "n_cases": len(CASES), "summary": summary,
         "version": __version__, "prompt_version": PROMPT_VERSION,
         "split_rule": SPLIT_RULE,
         "generated_by": f"python scripts/run_experiment.py {seed}",
         "per_case_files": {
             "all": "per_case.csv (split=all rows only)",
             "dev_test": "per_case_by_split.csv (actual dev and test runs; "
                         "use this to recompute dev/test summaries)"},
         "note": "token_consumption is null (N/A): no LLM was called."},
        indent=2) + "\n")

    def write_csv(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    write_csv(out / "per_case.csv", all_rows)
    write_csv(out / "per_case_by_split.csv", by_split_rows)
    (out / "failures.json").write_text(
        json.dumps(failures(all_rows), indent=2) + "\n")
    (out / "failures_by_split.json").write_text(
        json.dumps(failures(by_split_rows), indent=2) + "\n")
    _chart(out / "accuracy.svg", summary["test"], "decision_accuracy",
           "Decision accuracy (test split, n=25)", ymax=1.0)
    _chart(out / "regret.svg", summary["test"], "mean_regret",
           "Mean regret vs oracle (test split, n=25)")
    _chart(out / "cost.svg", summary["test"], "mean_verification_cost",
           "Mean information cost (test split, n=25)")
    return summary

def _chart(path, data, key, title, ymax=None):
    items = [(k, v[key]) for k, v in data.items()]
    ymax = ymax or max(v for _, v in items) * 1.15 or 1.0
    W, H, base = 720, 380, 320
    bw = W / (len(items) * 1.6)
    bars = []
    for i, (k, v) in enumerate(items):
        x = 60 + i * (W - 90) / len(items); h = (base - 60) * v / ymax
        bars.append(f'<rect x="{x:.0f}" y="{base-h:.0f}" width="{bw:.0f}" height="{h:.0f}" fill="#3b6ea5"/>'
                    f'<text x="{x+bw/2:.0f}" y="{base-h-6:.0f}" text-anchor="middle" font-size="13">{v}</text>'
                    f'<text x="{x+bw/2:.0f}" y="{base+18:.0f}" text-anchor="middle" font-size="12">{k}</text>')
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<text x="{W/2}" y="30" text-anchor="middle" font-size="16" font-family="sans-serif">{title}</text>'
        f'<line x1="50" y1="{base}" x2="{W-20}" y2="{base}" stroke="black"/>'
        + "".join(bars) + "</svg>")

if __name__ == "__main__":
    import sys
    s = run(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 42,
            out_dir=sys.argv[2] if len(sys.argv) > 2 else "results")
    for name, m in s["test"].items():
        print(name, m)
