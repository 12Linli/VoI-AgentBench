import random, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voi_agentbench.cases import CASES, validate_cases, split_cases, CATEGORIES
from voi_agentbench.policies import POLICIES, ACTIONS
from voi_agentbench.metrics import score, aggregate
from voi_agentbench.providers import build_prompt, UnconfiguredProvider
from voi_agentbench.runner import run
import tempfile, json

class TestCases(unittest.TestCase):
    def test_counts(self):
        counts = validate_cases()
        self.assertEqual(sum(counts.values()), 50)
        for cat in CATEGORIES:
            self.assertGreaterEqual(counts[cat], 10)
    def test_split_isolated_and_stratified(self):
        dev, test = split_cases()
        self.assertEqual(len(dev), 25); self.assertEqual(len(test), 25)
        self.assertFalse({c.id for c in dev} & {c.id for c in test})
    def test_optimum_exact(self):
        for c in CASES:
            feas = [o.true_utility for o in c.options if o.feasible_true]
            self.assertEqual(c.optimal_value, max([0.0] + [v for v in feas if v > 0]))
    def test_abstain_optimal_cases_exist(self):
        self.assertGreaterEqual(sum(1 for c in CASES if c.optimal_option is None), 3)
    def test_prompt_hides_truth(self):
        for c in CASES:
            p = build_prompt(c)
            self.assertNotIn("true_utility", p)

class TestPolicies(unittest.TestCase):
    def test_all_policies_valid_actions_and_budget(self):
        for policy in POLICIES:
            rng = random.Random(42)
            for c in CASES:
                d = policy.run(c, rng)
                self.assertIn(d.action, ACTIONS)
                self.assertLessEqual(d.info_cost, c.budget + 1e-9)
    def test_oracle_zero_regret(self):
        oracle = [p for p in POLICIES if p.name == "oracle"][0]
        for c in CASES:
            r = score(c, oracle.run(c, random.Random(0)))
            self.assertEqual(r["regret"], 0.0); self.assertTrue(r["correct"])
    def test_always_verify_never_violates(self):
        av = [p for p in POLICIES if p.name == "always_verify"][0]
        rows = [score(c, av.run(c, random.Random(0))) for c in CASES
                if c.verify_cost <= c.budget]
        self.assertTrue(all(not r["constraint_violation"] for r in rows))
    def test_reproducible(self):
        def trial():
            rng = random.Random(7)
            p = POLICIES[0]
            return [(d.action, d.chosen) for d in (p.run(c, rng) for c in CASES)]
        self.assertEqual(trial(), trial())
    def test_unconfigured_provider_raises(self):
        with self.assertRaises(RuntimeError):
            UnconfiguredProvider().decide("x")

class TestRunner(unittest.TestCase):
    def test_end_to_end_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            summary = run(seed=42, out_dir=td)
            for f in ("summary.json", "per_case.csv", "failures.json",
                      "accuracy.svg", "regret.svg", "cost.svg"):
                self.assertTrue((Path(td) / f).exists(), f)
            data = json.loads((Path(td) / "summary.json").read_text())
            self.assertEqual(data["n_cases"], 50)
            self.assertIsNone(summary["test"]["cost_aware"]["token_consumption"])
            self.assertIn("accuracy_ci95", summary["test"]["cost_aware"])

if __name__ == "__main__":
    unittest.main()
