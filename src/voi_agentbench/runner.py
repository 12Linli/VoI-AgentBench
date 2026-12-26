from __future__ import annotations
import csv, json, random
from pathlib import Path
from .cases import CASES, validate_cases, split_cases
from .policies import POLICIES
from .metrics import score, aggregate

def run(seed: int = 42, out_dir: str | Path = "results") -> dict:
    validate_cases()
    dev, test = split_cases()
    splits = {"dev": dev, "test": test, "all": CASES}
    all_rows, summary = [], {}
    for split_name, cases in splits.items():
        summary[split_name] = {}
        for policy in POLICIES:
            rng = random.Random(seed)  # same seed per policy: fair + reproducible
            rows = [score(c, policy.run(c, rng)) for c in cases]
            for r in rows:
                r["split"] = split_name
            if split_name == "all":
                all_rows += rows
            summary[split_name][policy.name] = aggregate(rows, seed=seed)
    failures = [r for r in all_rows if not r["correct"] or r["constraint_violation"]]
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(
        {"seed": seed, "n_cases": len(CASES), "summary": summary,
         "note": "token_consumption is null (N/A): no LLM was called."}, indent=2))
    with open(out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    (out / "failures.json").write_text(json.dumps(failures, indent=2))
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
