import contextlib
import csv
import io
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from voi_agentbench.runner import run  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_results = _load("check_results")


class TestPerSplitExport(unittest.TestCase):
    def test_two_seeds_recompute_from_by_split_rows(self):
        for seed in (42, 7):
            with tempfile.TemporaryDirectory() as td:
                run(seed=seed, out_dir=td)
                errors = check_results.check_results(
                    Path(td), ROOT / "datasets" / "cases.jsonl")
                self.assertEqual(errors, [], f"seed {seed}")
                with open(Path(td) / "per_case.csv") as f:
                    all_rows = list(csv.DictReader(f))
                with open(Path(td) / "per_case_by_split.csv") as f:
                    by_split = list(csv.DictReader(f))
                self.assertEqual(len(all_rows), 300)
                self.assertTrue(all(r["split"] == "all" for r in all_rows))
                self.assertEqual(
                    sum(r["split"] == "dev" for r in by_split), 150)
                self.assertEqual(
                    sum(r["split"] == "test" for r in by_split), 150)
                # The historical mismatch: filtering all-rows by test ids
                # does NOT reproduce the test summary (separate RNG stream);
                # the by-split rows do.
                summary = json.loads(
                    (Path(td) / "summary.json").read_text())["summary"]
                test_random = [r for r in by_split
                               if r["split"] == "test"
                               and r["policy"] == "random"]
                correct = sum(r["correct"] == "True" for r in test_random)
                self.assertEqual(
                    correct / len(test_random),
                    summary["test"]["random"]["decision_accuracy"])
                self.assertAlmostEqual(
                    sum(float(r["regret"]) for r in test_random)
                    / len(test_random),
                    summary["test"]["random"]["mean_regret"], places=3)

    def test_committed_results_pass_checker(self):
        errors = check_results.check_results(
            ROOT / "results", ROOT / "datasets" / "cases.jsonl")
        self.assertEqual(errors, [])


class TestCheckerRejectsTampering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._td.name) / "results"
        run(seed=42, out_dir=cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _copy(self):
        dst = Path(self._td.name) / "tampered"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.dir, dst)
        return dst

    def _assert_fails(self, dst):
        errors = check_results.check_results(
            dst, ROOT / "datasets" / "cases.jsonl")
        self.assertTrue(errors, "checker accepted tampered results")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                check_results.main(["--results-dir", str(dst)]), 1)

    def _rewrite_csv(self, dst, name, mutate):
        path = dst / name
        with open(path) as f:
            rows = list(csv.DictReader(f))
            fields = list(rows[0].keys())
        rows = mutate(rows)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    def test_tampered_regret_value_fails(self):
        dst = self._copy()
        def mutate(rows):
            rows[0]["regret"] = str(float(rows[0]["regret"]) + 1.0)
            return rows
        self._rewrite_csv(dst, "per_case_by_split.csv", mutate)
        self._assert_fails(dst)

    def test_deleted_row_fails(self):
        dst = self._copy()
        self._rewrite_csv(dst, "per_case_by_split.csv", lambda rows: rows[1:])
        self._assert_fails(dst)

    def test_duplicated_row_fails(self):
        dst = self._copy()
        self._rewrite_csv(dst, "per_case.csv", lambda rows: rows + [rows[0]])
        self._assert_fails(dst)

    def test_wrong_split_label_fails(self):
        dst = self._copy()
        def mutate(rows):
            for r in rows:
                if r["split"] == "dev":
                    r["split"] = "test"
                    break
            return rows
        self._rewrite_csv(dst, "per_case_by_split.csv", mutate)
        self._assert_fails(dst)

    def test_flipped_correct_flag_fails(self):
        dst = self._copy()
        def mutate(rows):
            rows[0]["correct"] = "False" if rows[0]["correct"] == "True" else "True"
            return rows
        self._rewrite_csv(dst, "per_case_by_split.csv", mutate)
        self._assert_fails(dst)

    def test_tampered_summary_fails(self):
        dst = self._copy()
        path = dst / "summary.json"
        doc = json.loads(path.read_text())
        doc["summary"]["test"]["random"]["mean_regret"] += 0.5
        path.write_text(json.dumps(doc, indent=2))
        self._assert_fails(dst)

    def test_tampered_failures_fails(self):
        dst = self._copy()
        path = dst / "failures_by_split.json"
        data = json.loads(path.read_text())
        path.write_text(json.dumps(data[1:], indent=2))
        self._assert_fails(dst)


if __name__ == "__main__":
    unittest.main()
