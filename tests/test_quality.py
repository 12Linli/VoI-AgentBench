import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voi_agentbench.cases import CASES, Case, Option, split_cases
from voi_agentbench.quality import audit_cases

ROOT = Path(__file__).resolve().parents[1]


def make_case(cid, category="incomplete", title=None, description=None,
              options=None, **kw):
    defaults = dict(uncertainty=0.8, verify_cost=1.0, request_cost=0.5,
                    budget=3.0, stakes=7.0)
    defaults.update(kw)
    return Case(
        id=cid, category=category,
        title=title or f"Title {cid}",
        description=description or f"Description {cid} unique words {cid}",
        options=tuple(options or [Option("a", 2.0, 9.0),
                                  Option("b", 6.0, 6.0)]),
        **defaults,
    )


class TestDuplicateDetection(unittest.TestCase):
    def test_exact_id_title_description_duplicates_are_errors(self):
        cases = [make_case("x-1"), make_case("x-1", title="Other title")]
        report = audit_cases(cases)
        self.assertFalse(report["ok"])
        self.assertIn("duplicate_id", {e["code"] for e in report["errors"]})

        cases = [make_case("x-1", title="Same Title!"),
                 make_case("x-2", title="same title")]
        report = audit_cases(cases)
        self.assertIn("duplicate_title", {e["code"] for e in report["errors"]})

    def test_structural_clone_under_new_names_is_error(self):
        # Same decision problem, renamed options/titles: still a clone.
        a = make_case("x-1", title="Supplier choice",
                      description="Pick a supplier for parts",
                      options=[Option("sup-A", 2.0, 9.0),
                               Option("sup-B", 6.0, 6.0)])
        b = make_case("x-2", title="Vendor selection",
                      description="Choose a vendor for components",
                      options=[Option("ven-X", 6.0, 6.0),
                               Option("ven-Y", 2.0, 9.0)])
        report = audit_cases([a, b])
        self.assertIn("structural_duplicate",
                      {e["code"] for e in report["errors"]})

    def test_near_duplicate_text_is_warning_not_error(self):
        a = make_case("x-1", title="Supplier quote missing freight cost",
                      description="Freight for supplier B unknown may erase "
                                  "its price edge over supplier A today")
        b = make_case("x-2", title="Supplier quote missing freight charge",
                      description="Freight for supplier B unknown may erase "
                                  "its price edge over supplier A tomorrow",
                      options=[Option("a", 3.0, 8.0), Option("b", 5.0, 5.0)],
                      uncertainty=0.7)
        report = audit_cases([a, b])
        self.assertTrue(report["ok"])
        near = report["duplicates"]["near_duplicate_text"]
        self.assertEqual(len(near), 1)
        self.assertGreaterEqual(near[0]["jaccard"], 0.6)
        self.assertIn("near_duplicate_text",
                      {w["code"] for w in report["warnings"]})

    def test_unknown_category_is_error(self):
        report = audit_cases([make_case("x-1", category="mystery")])
        self.assertFalse(report["ok"])
        self.assertIn("unknown_category", {e["code"] for e in report["errors"]})


class TestBalanceAndDifficulty(unittest.TestCase):
    def test_uniform_balance_statistics(self):
        cats = ["incomplete", "conflicting", "dynamic", "constrained",
                "budgeted"]
        cases = [make_case(f"x-{i}", category=cat,
                           options=[Option("a", float(i), 9.0),
                                    Option("b", 6.0, 6.0)],
                           uncertainty=0.1 * i)
                 for i, cat in enumerate(cats)]
        bal = audit_cases(cases)["category_balance"]
        self.assertEqual(bal["chi_square_vs_uniform"], 0.0)
        self.assertEqual(bal["normalised_entropy"], 1.0)
        self.assertEqual(bal["max_min_ratio"], 1.0)
        self.assertEqual(bal["missing_categories"], [])

    def test_imbalance_and_missing_category_warn(self):
        cases = [make_case(f"x-{i}", category="incomplete",
                           options=[Option("a", float(i), 9.0),
                                    Option("b", 6.0, 6.0)],
                           uncertainty=0.1 * i)
                 for i in range(4)]
        report = audit_cases(cases)
        codes = {w["code"] for w in report["warnings"]}
        self.assertIn("missing_categories", codes)
        self.assertEqual(len(report["category_balance"]
                               ["missing_categories"]), 4)

    def test_difficulty_buckets(self):
        trivial = make_case("t-1", options=[Option("a", 8.0, 8.0),
                                            Option("b", 4.0, 4.0)])
        mild = make_case("t-2", options=[Option("a", 5.0, 7.0),
                                         Option("b", 6.0, 6.0)])
        severe = make_case("t-3", options=[Option("a", -4.0, 7.0),
                                           Option("b", 4.0, 4.0)])
        abstain = make_case("t-4", options=[Option("a", -2.0, 6.0),
                                            Option("b", -1.0, 5.0)])
        diff = audit_cases([trivial, mild, severe, abstain])["difficulty"]
        # abstain case: regret = 0 - (-2) = 2, the mild/severe boundary
        # (mild is <= 2 by definition), so it lands in mild_trap.
        self.assertEqual(diff["buckets"], {"trivial_act": 1, "mild_trap": 2,
                                           "severe_trap": 1})
        self.assertEqual(diff["abstain_optimal"], 1)
        # severe (regret 8) and abstain (regret 2) beat the 1.0 verify cost;
        # mild (regret 1) does not strictly beat it, trivial cannot.
        self.assertEqual(diff["verify_pays"], 2)
        self.assertEqual(diff["verify_affordable"], 4)

    def test_split_overlap_is_error(self):
        a, b = make_case("x-1"), make_case("x-2", uncertainty=0.5)
        report = audit_cases([a, b], splits={"dev": [a], "test": [a, b]})
        self.assertFalse(report["ok"])
        self.assertEqual(report["splits"]["id_overlap"], ["x-1"])


class TestRealCaseSet(unittest.TestCase):
    def test_current_synthetic_set_passes_audit(self):
        dev, test = split_cases()
        report = audit_cases(CASES, splits={"dev": dev, "test": test})
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["n_cases"], 50)
        self.assertEqual(report["duplicates"]["structural"], [])
        self.assertEqual(report["category_balance"]["counts"],
                         {cat: 10 for cat in
                          ("incomplete", "conflicting", "dynamic",
                           "constrained", "budgeted")})
        buckets = report["difficulty"]["buckets"]
        self.assertEqual(sum(buckets.values()), 50)
        # Documented by construction: the set stresses verification, so
        # severe traps dominate. If this flips, the README must change too.
        self.assertGreater(buckets["severe_trap"], buckets["trivial_act"])
        self.assertEqual(report["splits"]["id_overlap"], [])
        json.dumps(report)  # report must stay JSON-serialisable

    def test_cli_runs_clean_on_current_set(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "audit_cases.py")],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("cases: 50", proc.stdout)


if __name__ == "__main__":
    unittest.main()
