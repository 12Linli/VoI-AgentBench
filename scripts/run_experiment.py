import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from voi_agentbench.runner import run

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
    summary = run(seed=seed, out_dir=ROOT / "results")
    for split in ("dev", "test"):
        print(f"== {split} ==")
        for name, m in summary[split].items():
            print(name, "acc", m["decision_accuracy"], m["accuracy_ci95"],
                  "regret", m["mean_regret"], m["regret_ci95"],
                  "viol", m["constraint_violation_rate"],
                  "cost", m["mean_verification_cost"])
