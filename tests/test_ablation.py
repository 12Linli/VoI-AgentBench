import dataclasses
import importlib.util
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from voi_agentbench.cases import Case, Option, split_cases  # noqa: E402
from voi_agentbench.policies import POLICIES  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "run_ablation", ROOT / "scripts" / "run_ablation.py")
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def synthetic(**overrides):
    base = dict(
        id="syn-01", category="budgeted", title="internal", description="x",
        options=(Option("option-A", 2.0, 8.0), Option("option-B", 6.0, 6.0)),
        uncertainty=0.8, verify_cost=1.0, request_cost=0.5, budget=3.0,
        stakes=5.0, visible_title="visible", visible_description="visible")
    base.update(overrides)
    return Case(**base)


class TestAblationEndpoints(unittest.TestCase):
    def test_corner_cells_match_baselines_per_case(self):
        dev, test = split_cases()
        by_name = {p.name: p for p in POLICIES}
        for cases in (dev, test):
            for case in cases:
                for variant, baseline in (
                        (("verify_only", "always"), "always_verify"),
                        (("cheapest", "threshold"), "cost_aware")):
                    expected = by_name[baseline].decide(
                        case, random.Random(0))
                    got = ablation.decide(case, *variant)
                    self.assertEqual(got, expected, f"{case.id} {variant}")


class TestAblationRules(unittest.TestCase):
    def test_budget_insufficient_buys_nothing(self):
        case = synthetic(budget=0.4)  # verify 1.0, request 0.5: neither fits
        for channel_mode in ("verify_only", "cheapest"):
            for timing in ("always", "threshold"):
                self.assertIsNone(
                    ablation.choose_purchase(case, channel_mode, timing))

    def test_zero_price(self):
        case = synthetic(verify_cost=0.0)
        self.assertEqual(
            ablation.choose_purchase(case, "verify_only", "always"),
            ("VERIFY", 0.0))
        # uncertainty*stakes = 4 > 0: threshold also buys the free check.
        self.assertEqual(
            ablation.choose_purchase(case, "verify_only", "threshold"),
            ("VERIFY", 0.0))
        # ... but with zero expected loss, 0 > 0 is false: no purchase.
        flat = synthetic(verify_cost=0.0, uncertainty=0.0)
        self.assertIsNone(
            ablation.choose_purchase(flat, "verify_only", "threshold"))
        self.assertEqual(
            ablation.choose_purchase(flat, "verify_only", "always"),
            ("VERIFY", 0.0))

    def test_threshold_equality_does_not_buy(self):
        # uncertainty*stakes = 0.5*2 = 1.0 == verify_cost
        case = synthetic(uncertainty=0.5, stakes=2.0, verify_cost=1.0)
        self.assertIsNone(
            ablation.choose_purchase(case, "verify_only", "threshold"))
        self.assertEqual(
            ablation.choose_purchase(case, "verify_only", "always"),
            ("VERIFY", 1.0))

    def test_cheapest_channel_and_tie_order(self):
        # Missing info: request (0.5) is cheaper than verify (1.0).
        case = synthetic(missing_info=True)
        self.assertEqual(
            ablation.choose_purchase(case, "cheapest", "always"),
            ("REQUEST_INFORMATION", 0.5))
        # Verify-only ignores the cheaper request channel.
        self.assertEqual(
            ablation.choose_purchase(case, "verify_only", "always"),
            ("VERIFY", 1.0))
        # Equal prices keep reference order: request before verify...
        tied = synthetic(missing_info=True, request_cost=1.0)
        self.assertEqual(
            ablation.choose_purchase(tied, "cheapest", "always"),
            ("REQUEST_INFORMATION", 1.0))
        # ... and replan before verify (both priced at verify_cost).
        dynamic = synthetic(dynamic_change=True)
        self.assertEqual(
            ablation.choose_purchase(dynamic, "cheapest", "always"),
            ("REPLAN", 1.0))

    def test_purchase_decision_ignores_hidden_truth(self):
        dev, test = split_cases()
        for case in dev + test:
            mutated = dataclasses.replace(case, options=tuple(
                dataclasses.replace(o, true_utility=-o.true_utility,
                                    feasible_true=not o.feasible_true)
                for o in case.options))
            for _, channel_mode, timing in ablation.VARIANTS:
                self.assertEqual(
                    ablation.choose_purchase(case, channel_mode, timing),
                    ablation.choose_purchase(mutated, channel_mode, timing),
                    case.id)


if __name__ == "__main__":
    unittest.main()
