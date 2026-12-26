"""Baseline policies. Actions: ACT, VERIFY, REQUEST_INFORMATION, ABSTAIN, REPLAN.

VERIFY / REQUEST_INFORMATION / REPLAN reveal true utilities+feasibility
(perfect information) at their respective costs, after which the policy acts
optimally or abstains. This isolates the *decision to acquire information*
from perception quality; it is not a model of any real LLM.
"""
from __future__ import annotations
import random, time
from dataclasses import dataclass
from .cases import Case
from .providers import available_channels

ACTIONS = ("ACT", "VERIFY", "REQUEST_INFORMATION", "ABSTAIN", "REPLAN")

@dataclass
class Decision:
    policy: str
    case_id: str
    action: str            # information action taken (or ACT/ABSTAIN)
    chosen: str | None     # option name, None = abstain
    info_cost: float
    latency_s: float

def _act_observed(case: Case) -> str | None:
    best = case.observed_best()
    if best is None or (best.observed_utility is not None and best.observed_utility <= 0):
        return None
    return best.name

def _act_informed(case: Case) -> str | None:
    o = case.optimal_option
    return o.name if o else None

# Public names for scripts/examples that must reuse exactly these semantics
# (act on observed information / act after a perfect reveal) instead of
# copying them. _act_informed reads hidden truth and may only be called
# after information has been bought (or by the oracle).
act_observed = _act_observed
act_informed = _act_informed

class Policy:
    name = "base"
    def decide(self, case: Case, rng: random.Random) -> tuple[str, str | None, float]:
        raise NotImplementedError
    def run(self, case: Case, rng: random.Random) -> Decision:
        t0 = time.perf_counter()
        action, chosen, cost = self.decide(case, rng)
        return Decision(self.name, case.id, action, chosen, cost, time.perf_counter() - t0)

class RandomPolicy(Policy):
    name = "random"
    def decide(self, case, rng):
        r = rng.random()
        if r < 0.4:
            return "ACT", _act_observed(case), 0.0
        if r < 0.7 and case.verify_cost <= case.budget:
            return "VERIFY", _act_informed(case), case.verify_cost
        if r < 0.85:
            return "ABSTAIN", None, 0.0
        return "ACT", rng.choice(case.options).name, 0.0

class AlwaysAct(Policy):
    name = "always_act"
    def decide(self, case, rng):
        return "ACT", _act_observed(case), 0.0

class AlwaysVerify(Policy):
    name = "always_verify"
    def decide(self, case, rng):
        if case.verify_cost <= case.budget:
            return "VERIFY", _act_informed(case), case.verify_cost
        return "ACT", _act_observed(case), 0.0

class RuleBased(Policy):
    name = "rule_based"
    def decide(self, case, rng):
        if case.dynamic_change and case.verify_cost <= case.budget:
            return "REPLAN", _act_informed(case), case.verify_cost
        if case.missing_info and case.request_cost <= case.budget:
            return "REQUEST_INFORMATION", _act_informed(case), case.request_cost
        if (case.conflict or case.uncertainty > 0.6) and case.verify_cost <= case.budget:
            return "VERIFY", _act_informed(case), case.verify_cost
        return "ACT", _act_observed(case), 0.0

class CostAware(Policy):
    """Verify/request only when expected loss (uncertainty x stakes) exceeds cost."""
    name = "cost_aware"
    def decide(self, case, rng):
        expected_loss = case.uncertainty * case.stakes
        # cheapest resolving channel first; sorted() is stable, so equal
        # costs keep the reference channel order (request, replan, verify)
        for action, cost in sorted(available_channels(case), key=lambda x: x[1]):
            if cost <= case.budget and expected_loss > cost:
                return action, _act_informed(case), cost
        return "ACT", _act_observed(case), 0.0

class Oracle(Policy):
    """Theoretical upper bound: knows truth, pays no information cost."""
    name = "oracle"
    def decide(self, case, rng):
        chosen = _act_informed(case)
        return ("ACT" if chosen else "ABSTAIN"), chosen, 0.0

POLICIES = [RandomPolicy(), AlwaysAct(), AlwaysVerify(), RuleBased(), CostAware(), Oracle()]
