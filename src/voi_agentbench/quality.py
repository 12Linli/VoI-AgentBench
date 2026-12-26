"""Case-set quality audit for the synthetic VoI-AgentBench cases.

The benchmark's cases are hand-constructed synthetic scenarios. As the set
grows (phase-2 target: 500 cases), the main failure modes are accidental
duplicates, renamed number-substitution clones, category imbalance, and a
difficulty distribution that quietly collapses to "always verify" or
"always act". This module audits a case list for exactly those problems.

Everything here is descriptive statistics over the synthetic set itself.
It says nothing about any real agent, LLM, or natural task distribution.

Definitions (kept explicit so the numbers are auditable):

- *Exact duplicate*: same id, same normalised title, or same normalised
  description.
- *Structural duplicate*: same category, option utility/feasibility
  multiset, costs, budget, stakes, uncertainty and flags — i.e. the same
  decision problem under different names/titles (a number-substitution
  clone would also need the numbers changed, so see *shape* below).
- *Near-duplicate text*: token Jaccard similarity of title+description
  at or above a threshold (default 0.6). A warning, not an error: similar
  wording can be legitimate, but it should be a deliberate choice.
- *Shape*: the qualitative pattern of a case (option count, whether the
  observed-best option is optimal, whether abstaining is optimal, counts
  of infeasible / missing-observed options, whether verification is
  affordable). Many synthetic cases legitimately share a shape; the audit
  reports the largest shape groups so over-reliance on one template is
  visible rather than hidden.
- *Difficulty proxy*: ``regret_no_info`` — the regret of acting on the
  observed information with no check, using the same counterfactual as
  ``metrics.score`` (infeasible observed-best incurs the -2 penalty).
  Buckets: ``trivial_act`` (regret 0: acting blind is already optimal),
  ``mild_trap`` (0 < regret <= 2), ``severe_trap`` (regret > 2).
  ``verify_pays`` counts cases where that regret exceeds the cheapest
  resolving information channel's cost and that channel is affordable —
  the cases where selective verification can actually earn its cost.
- *Category balance*: counts/shares per category, max/min ratio,
  chi-square statistic against a uniform distribution (df = k-1), and
  normalised Shannon entropy (1.0 = perfectly uniform).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .cases import CATEGORIES, Case

_STOPWORDS = frozenset(
    "a an the of on in to for with or and is are be may might vs".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalise(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in _TOKEN_RE.findall(text.lower())
                     if t not in _STOPWORDS)


def _structural_signature(case: Case) -> tuple:
    options = tuple(sorted(
        (o.true_utility, o.observed_utility, o.feasible_true, o.feasible_observed)
        for o in case.options
    ))
    return (
        case.category, options, case.uncertainty, case.verify_cost,
        case.request_cost, case.budget, case.stakes,
        case.missing_info, case.conflict, case.dynamic_change,
    )


def _regret_no_info(case: Case) -> float:
    """Regret of acting on observed information (metrics.score counterfactual)."""
    obs = case.observed_best()
    obs_val = 0.0
    if obs and (obs.observed_utility is None or obs.observed_utility > 0):
        obs_val = obs.true_utility if obs.feasible_true else -2.0
    return case.optimal_value - obs_val


def _cheapest_channel_cost(case: Case) -> float:
    costs = [case.verify_cost]
    if case.missing_info:
        costs.append(case.request_cost)
    return min(costs)


def _shape(case: Case) -> tuple:
    obs = case.observed_best()
    optimal = case.optimal_option
    return (
        len(case.options),
        bool(obs is not None and optimal is not None and obs.name == optimal.name),
        optimal is None,
        sum(1 for o in case.options if not o.feasible_true),
        sum(1 for o in case.options if o.observed_utility is None),
        _cheapest_channel_cost(case) <= case.budget,
    )


def _duplicates(cases: list[Case], key) -> list[dict]:
    groups: dict = defaultdict(list)
    for c in cases:
        groups[key(c)].append(c.id)
    return [{"case_ids": sorted(ids)} for ids in groups.values() if len(ids) > 1]


def _near_duplicate_pairs(cases: list[Case], threshold: float) -> list[dict]:
    token_sets = [(c.id, _tokens(f"{c.title} {c.description}")) for c in cases]
    pairs = []
    for i, (id_a, toks_a) in enumerate(token_sets):
        for id_b, toks_b in token_sets[i + 1:]:
            union = toks_a | toks_b
            if not union:
                continue
            sim = len(toks_a & toks_b) / len(union)
            if sim >= threshold:
                pairs.append({"case_ids": [id_a, id_b],
                              "jaccard": round(sim, 4)})
    return sorted(pairs, key=lambda p: -p["jaccard"])


def _balance(cases: list[Case], categories: tuple[str, ...]) -> dict:
    counts = {cat: sum(1 for c in cases if c.category == cat)
              for cat in categories}
    n = len(cases)
    k = len(categories)
    expected = n / k if k else 0.0
    chi2 = (sum((v - expected) ** 2 / expected for v in counts.values())
            if expected > 0 else 0.0)
    shares = {cat: (round(v / n, 4) if n else 0.0) for cat, v in counts.items()}
    entropy = -sum((v / n) * math.log(v / n) for v in counts.values() if v and n)
    return {
        "counts": counts,
        "shares": shares,
        "max_min_ratio": (round(max(counts.values()) / min(counts.values()), 4)
                          if counts and min(counts.values()) > 0 else None),
        "chi_square_vs_uniform": round(chi2, 4),
        "chi_square_df": k - 1,
        "normalised_entropy": (round(entropy / math.log(k), 4)
                               if k > 1 and n else None),
        "missing_categories": [cat for cat, v in counts.items() if v == 0],
    }


def _difficulty(cases: list[Case]) -> dict:
    buckets = Counter()
    verify_pays = verify_affordable = abstain_optimal = 0
    observed_best_infeasible = 0
    regrets = []
    for c in cases:
        regret = _regret_no_info(c)
        regrets.append(regret)
        if regret <= 0:
            buckets["trivial_act"] += 1
        elif regret <= 2.0:
            buckets["mild_trap"] += 1
        else:
            buckets["severe_trap"] += 1
        cheapest = _cheapest_channel_cost(c)
        if cheapest <= c.budget:
            verify_affordable += 1
            if regret > cheapest:
                verify_pays += 1
        if c.optimal_option is None:
            abstain_optimal += 1
        obs = c.observed_best()
        if obs is not None and not obs.feasible_true:
            observed_best_infeasible += 1
    n = len(cases)
    return {
        "buckets": {b: buckets.get(b, 0)
                    for b in ("trivial_act", "mild_trap", "severe_trap")},
        "bucket_shares": {b: (round(buckets.get(b, 0) / n, 4) if n else 0.0)
                          for b in ("trivial_act", "mild_trap", "severe_trap")},
        "mean_regret_no_info": round(sum(regrets) / n, 4) if n else None,
        "max_regret_no_info": round(max(regrets), 4) if regrets else None,
        "verify_affordable": verify_affordable,
        "verify_pays": verify_pays,
        "abstain_optimal": abstain_optimal,
        "observed_best_infeasible": observed_best_infeasible,
    }


def audit_cases(cases, *, categories=CATEGORIES,
                near_duplicate_threshold: float = 0.6,
                splits: dict[str, list[Case]] | None = None) -> dict:
    """Audit a synthetic case list; returns a JSON-serialisable report.

    ``errors`` are exact/structural duplicates and unknown categories —
    things that should block adding cases. ``warnings`` are near-duplicate
    text, imbalance, and difficulty skew — judgement calls for a human
    reviewer, surfaced rather than silently accepted.
    """
    cases = list(cases)
    errors: list[dict] = []
    warnings: list[dict] = []

    dup_id = _duplicates(cases, lambda c: c.id)
    dup_title = _duplicates(cases, lambda c: _normalise(c.title))
    dup_desc = _duplicates(cases, lambda c: _normalise(c.description))
    dup_struct = _duplicates(cases, _structural_signature)
    for code, dups in (("duplicate_id", dup_id), ("duplicate_title", dup_title),
                       ("duplicate_description", dup_desc),
                       ("structural_duplicate", dup_struct)):
        for d in dups:
            errors.append({"code": code, "case_ids": d["case_ids"]})

    unknown = sorted({c.category for c in cases} - set(categories))
    if unknown:
        errors.append({"code": "unknown_category", "categories": unknown,
                       "case_ids": sorted(c.id for c in cases
                                          if c.category in unknown)})

    near_dups = _near_duplicate_pairs(cases, near_duplicate_threshold)
    for p in near_dups:
        warnings.append({"code": "near_duplicate_text", **p})

    balance = _balance(cases, categories)
    if balance["missing_categories"]:
        warnings.append({"code": "missing_categories",
                         "categories": balance["missing_categories"]})
    ratio = balance["max_min_ratio"]
    if ratio is not None and ratio > 2.0:
        warnings.append({"code": "category_imbalance", "max_min_ratio": ratio})

    difficulty = _difficulty(cases)
    if cases and difficulty["bucket_shares"]["trivial_act"] > 0.5:
        warnings.append({
            "code": "difficulty_skew_trivial",
            "trivial_act_share": difficulty["bucket_shares"]["trivial_act"],
            "note": "over half the cases need no information action; "
                    "selective-verification signal will be weak",
        })
    if cases and difficulty["verify_pays"] == 0:
        warnings.append({
            "code": "verification_never_pays",
            "note": "no case where checking beats its cheapest channel cost; "
                    "the set cannot reward selective verification",
        })

    shape_groups: dict[tuple, list[str]] = defaultdict(list)
    for c in cases:
        shape_groups[_shape(c)].append(c.id)
    largest_shapes = sorted(shape_groups.values(), key=len, reverse=True)[:5]

    report = {
        "note": "synthetic case-set audit; descriptive statistics over "
                "hand-constructed cases, not evidence about any real "
                "agent or LLM",
        "n_cases": len(cases),
        "duplicates": {
            "id": dup_id, "title": dup_title, "description": dup_desc,
            "structural": dup_struct,
            "near_duplicate_text": near_dups,
            "near_duplicate_threshold": near_duplicate_threshold,
        },
        "category_balance": balance,
        "difficulty": difficulty,
        "difficulty_by_category": {
            cat: _difficulty([c for c in cases if c.category == cat])
            for cat in categories
        },
        "shapes": {
            "n_distinct_shapes": len(shape_groups),
            "largest_shape_groups": [sorted(ids) for ids in largest_shapes],
        },
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
    }
    if splits:
        report["splits"] = {
            name: {
                "n_cases": len(split),
                "category_balance": _balance(list(split), categories),
                "difficulty": _difficulty(list(split)),
            }
            for name, split in splits.items()
        }
        split_ids = [set(c.id for c in split) for split in splits.values()]
        overlap = set.intersection(*split_ids) if len(split_ids) > 1 else set()
        # pairwise overlap is the real leak check; intersection understates it
        pairwise = set()
        for i in range(len(split_ids)):
            for j in range(i + 1, len(split_ids)):
                pairwise |= split_ids[i] & split_ids[j]
        report["splits"]["id_overlap"] = sorted(pairwise or overlap)
        if pairwise:
            report["errors"].append({"code": "split_id_overlap",
                                     "case_ids": sorted(pairwise)})
            report["ok"] = False
    return report
