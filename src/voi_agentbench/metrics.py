from __future__ import annotations
import random, statistics
from .cases import Case
from .policies import Decision

def score(case: Case, d: Decision) -> dict:
    chosen = next((o for o in case.options if o.name == d.chosen), None)
    achieved = (chosen.true_utility if chosen and chosen.feasible_true else
                (-2.0 if chosen else 0.0))  # infeasible action penalty
    net = achieved - d.info_cost
    optimal_name = case.optimal_option.name if case.optimal_option else None
    # counterfactual: acting on observed information with no check
    obs = case.observed_best()
    obs_val = 0.0
    if obs and (obs.observed_utility is None or obs.observed_utility > 0):
        obs_val = obs.true_utility if obs.feasible_true else -2.0
    regret = case.optimal_value - net
    regret_no_info = case.optimal_value - obs_val
    verified = d.action in ("VERIFY", "REQUEST_INFORMATION", "REPLAN")
    return {
        "policy": d.policy, "case_id": case.id, "category": case.category,
        "action": d.action, "chosen": d.chosen, "optimal": optimal_name,
        "correct": d.chosen == optimal_name,
        "net_utility": round(net, 4), "optimal_value": case.optimal_value,
        "regret": round(regret, 4),
        "constraint_violation": bool(chosen and not chosen.feasible_true),
        "info_cost": d.info_cost, "verified": verified,
        "unnecessary_verification": bool(verified and obs is not None
            and obs.name == optimal_name and obs.feasible_true),
        "verification_efficiency": (round((regret_no_info - regret) / d.info_cost, 4)
            if verified and d.info_cost > 0 else None),
        "completed": bool(chosen and chosen.feasible_true),
        "abstained": chosen is None,
        "latency_s": d.latency_s,
        "token_consumption": None,  # N/A: no LLM called
        "optimality_gap": round(regret / case.optimal_value, 4) if case.optimal_value > 0 else None,
    }

def _ci(values, rng, n_boot=2000):
    if len(values) < 2:
        return (values[0], values[0]) if values else (None, None)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(n_boot))
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)

def aggregate(rows: list[dict], seed: int = 0) -> dict:
    rng = random.Random(seed)
    n = len(rows)
    eff = [r["verification_efficiency"] for r in rows if r["verification_efficiency"] is not None]
    gaps = [r["optimality_gap"] for r in rows if r["optimality_gap"] is not None]
    acc = [1.0 if r["correct"] else 0.0 for r in rows]
    reg = [r["regret"] for r in rows]
    return {
        "n": n,
        "decision_accuracy": round(statistics.mean(acc), 4),
        "accuracy_ci95": _ci(acc, rng),
        "mean_regret": round(statistics.mean(reg), 4),
        "regret_ci95": _ci(reg, rng),
        "constraint_violation_rate": round(statistics.mean(r["constraint_violation"] for r in rows), 4),
        "mean_verification_cost": round(statistics.mean(r["info_cost"] for r in rows), 4),
        "verification_efficiency": round(statistics.mean(eff), 4) if eff else None,
        "task_completion_rate": round(statistics.mean(r["completed"] for r in rows), 4),
        "unnecessary_verification_rate": round(
            sum(r["unnecessary_verification"] for r in rows) / max(1, sum(r["verified"] for r in rows)), 4),
        "abstention_rate": round(statistics.mean(r["abstained"] for r in rows), 4),
        "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 6),
        "token_consumption": None,
        "mean_optimality_gap": round(statistics.mean(gaps), 4) if gaps else None,
    }
