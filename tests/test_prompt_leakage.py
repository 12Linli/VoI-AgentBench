import dataclasses
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from voi_agentbench.cases import CASES  # noqa: E402
from voi_agentbench.providers import (  # noqa: E402
    build_prompt, display_name_map, observation)

# Phrases from the pre-v2 internal annotations that announced the optimum,
# hidden feasibility, or that checking was (un)worthwhile. None may appear
# in an agent-visible prompt. (Automated checks cannot prove the absence
# of all semantic leakage; see README.)
BANNED_PHRASES = (
    "optimal", "wasteful", "waste", "dominates", "dominant", "in truth",
    "cannot beat", "abstain best", "only legal", "legal move",
    "net negative", "known-good", "known good", "verified option",
    "checking adds only cost", "no feasible", "constraint satisfied",
    "certain and cheap", "ignoring it", "resolves it", "true_utility",
    "feasible_true", "contains allergen", "forbids", "breaches",
    "cannot be shared", "misses receiving", "verified average",
    "safe vendor", "safe dish", "compliant tool", "lighter payload legal",
)


class TestPromptLeakage(unittest.TestCase):
    def test_no_banned_phrases_or_internal_annotation(self):
        for case in CASES:
            prompt = build_prompt(case)
            lowered = prompt.lower()
            for phrase in BANNED_PHRASES:
                self.assertNotIn(phrase, lowered, f"{case.id}: {phrase!r}")
            self.assertNotIn(case.title, prompt, case.id)
            self.assertNotIn(case.description, prompt, case.id)
            self.assertIn(case.visible_title, prompt, case.id)

    def test_prompt_invariant_to_hidden_truth(self):
        # Changing hidden utilities, true feasibility, the reference
        # answer (via utilities) or internal annotations must not change
        # the serialised prompt or observation at all.
        for case in CASES:
            mutated_options = tuple(
                dataclasses.replace(
                    o, true_utility=-o.true_utility - 3.0,
                    feasible_true=not o.feasible_true)
                for o in case.options)
            mutated = dataclasses.replace(
                case, options=mutated_options,
                title="completely different internal title",
                description="internal note: the other option wins")
            self.assertEqual(build_prompt(case), build_prompt(mutated),
                             case.id)
            self.assertEqual(observation(case), observation(mutated),
                             case.id)

    def test_observation_is_allowlist_only(self):
        allowed = {"case_id", "category", "title", "description", "options",
                   "uncertainty", "stakes", "budget", "missing_info",
                   "conflict", "dynamic_change", "information_channels",
                   "abstain_value", "prompt_version"}
        for case in CASES:
            obs = observation(case)
            self.assertEqual(set(obs), allowed, case.id)
            for option in obs["options"]:
                self.assertEqual(
                    set(option),
                    {"name", "observed_utility", "feasible_observed"},
                    case.id)

    def test_display_names_reversible_and_neutral(self):
        for case in CASES:
            mapping = display_name_map(case)
            self.assertEqual(set(mapping.values()),
                             {o.name for o in case.options}, case.id)
            prompt = build_prompt(case)
            for option in case.options:
                self.assertIn(option.visible_name, prompt, case.id)
                if option.display_name:
                    self.assertNotIn(option.name, prompt, case.id)

    def test_channel_availability_matches_environment(self):
        for case in CASES:
            obs = observation(case)
            actions = [c["action"] for c in obs["information_channels"]]
            self.assertIn("VERIFY", actions, case.id)
            self.assertEqual("REQUEST_INFORMATION" in actions,
                             case.missing_info, case.id)
            self.assertEqual("REPLAN" in actions,
                             case.dynamic_change, case.id)
            for channel in obs["information_channels"]:
                self.assertEqual(channel["affordable"],
                                 channel["cost"] <= case.budget, case.id)
            prompt = build_prompt(case)
            if "REQUEST_INFORMATION" not in actions:
                self.assertNotIn("REQUEST_INFORMATION", prompt, case.id)
            if "REPLAN" not in actions:
                self.assertNotIn("REPLAN", prompt, case.id)


class TestDatasetSync(unittest.TestCase):
    def test_cases_jsonl_in_sync_with_cases_py(self):
        spec = importlib.util.spec_from_file_location(
            "export_cases", ROOT / "scripts" / "export_cases.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        committed = (ROOT / "datasets" / "cases.jsonl").read_text()
        self.assertEqual(committed, module.render_cases_jsonl())


if __name__ == "__main__":
    unittest.main()
