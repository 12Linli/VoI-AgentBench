#!/usr/bin/env python3
"""Minimal third-party policy example.

A custom policy receives only the agent-visible observation dict
(voi_agentbench.providers.observation) -- never the Case object with its
hidden true utilities/feasibility or internal annotations. It returns
(action, display_name_or_None):

- ("ACT", "<display name>")  commit to an option as observed
- ("VERIFY" | "REQUEST_INFORMATION" | "REPLAN", None)
                             buy that information channel (must be offered
                             for the case and fit the budget); the harness
                             then reveals the truth and acts optimally,
                             deducting the channel cost
- ("ABSTAIN", None)          abstain (yields 0)

Run:  python3 examples/custom_policy.py
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voi_agentbench.cases import split_cases          # noqa: E402
from voi_agentbench.metrics import score              # noqa: E402
from voi_agentbench.policies import Decision, act_informed  # noqa: E402
from voi_agentbench.providers import display_name_map, observation  # noqa: E402

INFO_ACTIONS = ("VERIFY", "REQUEST_INFORMATION", "REPLAN")


def my_policy(obs: dict) -> tuple[str, str | None]:
    """Buy the cheapest affordable channel when uncertainty is high;
    otherwise act on the best observed utility (abstain if none positive).
    Replace this body with your own rule -- ``obs`` is all you may use."""
    channels = [c for c in obs["information_channels"] if c["affordable"]]
    if channels and obs["uncertainty"] > 0.6:
        cheapest = min(channels, key=lambda c: c["cost"])
        return cheapest["action"], None
    candidates = [o for o in obs["options"] if o["feasible_observed"]]
    best = max(candidates,
               key=lambda o: o["observed_utility"]
               if o["observed_utility"] is not None else 0.0,
               default=None)
    if best is None or (best["observed_utility"] is not None
                        and best["observed_utility"] <= 0):
        return "ABSTAIN", None
    return "ACT", best["name"]


def evaluate(policy=my_policy, name="my_policy") -> dict:
    """Harness: the policy sees observations only; scoring/reveal stay here."""
    dev, test = split_cases()
    out = {}
    for split_name, cases in (("dev", dev), ("test", test)):
        rows = []
        for case in cases:
            obs = observation(case)
            action, display_name = policy(obs)
            if action in INFO_ACTIONS:
                offered = {c["action"]: c for c in obs["information_channels"]}
                if action not in offered or not offered[action]["affordable"]:
                    raise ValueError(
                        f"{case.id}: channel {action} not offered/affordable")
                cost = offered[action]["cost"]
                chosen = act_informed(case)  # perfect reveal, harness-side
            elif action == "ACT":
                cost = 0.0
                chosen = display_name_map(case)[display_name]
            elif action == "ABSTAIN":
                cost, chosen = 0.0, None
            else:
                raise ValueError(f"{case.id}: unknown action {action!r}")
            rows.append(score(case, Decision(name, case.id, action,
                                             chosen, cost, 0.0)))
        out[split_name] = {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "mean_regret": round(statistics.mean(r["regret"] for r in rows), 4),
            "mean_info_cost": round(
                statistics.mean(r["info_cost"] for r in rows), 4),
            "constraint_violation_rate": round(statistics.mean(
                r["constraint_violation"] for r in rows), 4),
        }
    return out


if __name__ == "__main__":
    for split, m in evaluate().items():
        print(split, f"accuracy {m['correct']}/{m['n']}",
              "mean_regret", m["mean_regret"],
              "mean_info_cost", m["mean_info_cost"],
              "violation_rate", m["constraint_violation_rate"])
