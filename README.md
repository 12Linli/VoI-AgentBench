# VoI-AgentBench

**Evaluating the Value of Information in Autonomous AI Agents under Uncertainty**

> **Phase 1 — synthetic stress set, offline baselines only.** All cases are
> hand-constructed synthetic scenarios; the headline numbers below are the
> **test split (n=25, seed 42)**. **No LLM was called and no model results are
> reported** — these numbers are **not evidence about any real agent or LLM**.
> Token consumption is N/A (`null`) throughout.

## Research question

How can autonomous agents determine when to **act**, when to **verify**, when
to **request information**, when to **abstain**, and when to **replan** under
uncertainty and limited computational/information budgets?

## Design

- **50 validated synthetic cases**, 10 each in five categories: incomplete
  information, conflicting information, dynamic environmental changes,
  constrained decision-making, budgeted information verification. Cases span
  distinct domains/structures (procurement, clinical dosing, routing, hiring,
  energy, scheduling, safety, privacy, …), not number substitutions. This is
  a deliberately verification-stressing synthetic set, not a sample from any
  natural task distribution.
- Each case hides true utilities/feasibility; agents see observed utilities
  (possibly missing/stale/conflicting), uncertainty, stakes, information
  costs, and a budget. Reference answers are computed exactly by enumeration
  over the small option sets (abstaining yields 0 and is sometimes optimal).
- Information actions (`VERIFY`, `REQUEST_INFORMATION`, `REPLAN`) trigger a
  **perfect reveal**: the truth is disclosed exactly, at the action's cost.
  This isolates the *acquisition decision* from perception quality, but it is
  **not** a model of real verification, which is noisy, partial, and can
  itself be wrong (see Limitations).
- Deterministic stratified dev/test split (25/25, disjoint ids); prompts
  are built from an explicit allowlist observation (neutral visible
  title/description and option display names, observed utilities,
  conditions, channel costs, budget, abstention value). Internal authoring
  annotations and hidden truth are never shown; invariance tests verify
  the prompt does not change when hidden utilities/feasibility/annotations
  change. Automated tests cannot prove the absence of all semantic
  leakage, so visible text is also reviewed by hand.
- Baselines: Random (seeded), Always Act, Always Verify (budget permitting),
  Rule-Based, Cost-Aware heuristic (verify iff uncertainty × stakes > cost,
  cheapest resolving channel first), Oracle (upper bound, pays no cost).
- Metrics: decision accuracy, regret vs oracle, constraint-violation rate,
  information cost, verification efficiency (regret reduction per unit cost vs
  acting on observed information), completion, unnecessary-verification,
  abstention, latency (measured), token consumption (N/A), optimality gap.
  Bootstrap 95% CIs (2,000 resamples, seeded).

## Install / run

Pure Python ≥3.10 standard library; no dependencies, no API keys.

```bash
python3 scripts/run_experiment.py 42                    # writes results/ (seed 42)
python3 scripts/run_experiment.py 42 --out-dir /tmp/out # or a temp directory
python3 scripts/check_results.py --results-dir results  # recompute summary from rows
python3 scripts/run_ablation.py                         # 2x2 ablation -> results/ablation/
python3 scripts/audit_cases.py --strict                 # case-set quality audit (below)
python3 scripts/export_cases.py --check                 # cases.jsonl in sync with cases.py
python3 -m unittest discover -s tests -v
python3 examples/quickstart.py           # shows an agent-visible prompt
python3 examples/custom_policy.py        # minimal third-party policy example
```

Or install the package (`voi-agentbench`, import name `voi_agentbench`):

```bash
pip install .
python3 -c "from voi_agentbench.cases import CASES; print(len(CASES))"
```

## Results (seed 42, synthetic baselines — not LLM evidence)

Test split (n=25), from `results/summary.json`:

| policy | accuracy [95% CI] | mean regret [95% CI] | violation | mean info cost |
|---|---|---|---|---|
| random | 0.56 [0.36, 0.76] | 2.436 [1.476, 3.516] | 0.04 | 0.276 |
| always_act | 0.20 [0.04, 0.36] | 3.480 [2.500, 4.540] | 0.16 | 0.000 |
| always_verify | 1.00 [1.00, 1.00] | 1.096 [0.916, 1.300] | 0.00 | 1.096 |
| rule_based | 1.00 [1.00, 1.00] | 0.732 [0.570, 0.906] | 0.00 | 0.732 |
| cost_aware | 1.00 [1.00, 1.00] | 0.654 [0.474, 0.844] | 0.00 | 0.654 |
| oracle | 1.00 | 0.000 | 0.00 | 0.000 |

Dev split (n=25): cost_aware accuracy 0.96, regret 0.744; always_verify
0.96 / 0.896; rule_based 0.88 / 1.084; always_act 0.12 / 3.940; random
0.36 / 3.004. Full per-case rows, failures, and charts:
`results/per_case.csv`, `results/per_case_by_split.csv`,
`results/failures.json`, `results/failures_by_split.json`,
`results/summary.json`, `results/{accuracy,regret,cost}.svg`.
Dataset: `datasets/cases.jsonl` (generated from `cases.py` by
`scripts/export_cases.py`; it includes hidden truth for scoring and is not
an agent-visible prompt).

**Which per-case file recomputes which summary?** Each split (dev, test,
all) is an independent run with the RNG reset per (split, policy), so the
random policy's dev/test decisions cannot be recovered by filtering the
all-split rows. Use `results/per_case_by_split.csv` (the actual dev and
test runs, 150 + 150 rows) to recompute the dev/test summaries row by
row, and `results/per_case.csv` (300 rows, split=all) for the all summary.
`results/failures_by_split.json` / `results/failures.json` are the matching
failure lists. `python3 scripts/check_results.py --results-dir results`
verifies all of this without re-running any policy: uniqueness and split
membership of (split, policy, case_id), every deterministic summary metric
and bootstrap CI recomputed from the rows, and the failure sets. It fails
on tampered, missing, duplicated or mislabelled rows; only wall-clock
latency is exempt from comparison.

Re-running `python3 scripts/run_experiment.py 42` reproduces every number
above exactly (seeded policies and bootstrap); only the measured
`mean_latency_s` fields vary between runs, as they are wall-clock timings.
`summary.json` records the seed, package version, prompt version, split
rule and generation command.

**Reading these numbers honestly:** the case set is deliberately
verification-stressing (the observed-best option is often wrong/infeasible),
so Always-Act accuracy is far below any natural prevalence, and selective
policies look strong partly by construction — especially under the
perfect-reveal assumption, where verification can never mislead. With n=25
per split, CIs are wide. These are sanity/baseline results for the
framework, not evidence about real agents or LLMs.

## Ablation: which channel vs when to buy

CostAware differs from AlwaysVerify in two ways at once: it only buys when
a heuristic threshold passes (`uncertainty * stakes > price`; equality
does not buy) and it buys through the cheapest legal channel
(REQUEST_INFORMATION when information is missing, REPLAN after a dynamic
change, VERIFY otherwise). `python3 scripts/run_ablation.py` separates the
two factors in a 2x2 design (output: `results/ablation/`), holding cases,
costs, budgets, oracle, abstention value, infeasible penalty, perfect
reveal and scoring fixed. The corner cells reproduce always_verify and
cost_aware per case (tested).

| channel / timing | dev mean info cost | dev mean regret | dev accuracy | test mean info cost | test mean regret | test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| VERIFY only, buy whenever affordable | 0.796 | 0.896 | 24/25 | 1.096 | 1.096 | 25/25 |
| VERIFY only, threshold | 0.756 | 0.856 | 24/25 | 0.800 | 0.800 | 25/25 |
| Cheapest legal channel, buy whenever affordable | 0.684 | 0.784 | 24/25 | 0.920 | 0.920 | 25/25 |
| Cheapest legal channel, threshold | 0.644 | 0.744 | 24/25 | 0.654 | 0.654 | 25/25 |

On the test split both paths from the top-left to the bottom-right cell
save the same total mean regret (1.096 - 0.654 = 0.442), but the
decomposition depends on order: adding the threshold first saves
0.296, then opening the cheaper channels saves a further 0.146; opening
the channels first saves 0.176, then the threshold saves 0.266. On dev
the split differs again (threshold-first: 0.040 then 0.112;
channels-first: 0.112 then 0.040). Accuracy is unchanged across cells
(dev 24/25, test 25/25) and constraint violations are zero throughout, so
here the two factors trade purely in information cost. These are 25-case
synthetic splits under a perfect-reveal assumption: they do not support
claims about real model behaviour, statistical significance, or general
optimality of either factor.

## Submitting a custom policy

A custom policy receives only the agent-visible observation dict
(`voi_agentbench.providers.observation`) — never the `Case` object with
hidden truth — and returns `(action, display_name_or_None)`: `ACT` with a
display name, an offered/affordable information channel
(`VERIFY` / `REQUEST_INFORMATION` / `REPLAN`, after which the harness
reveals the truth and acts optimally, deducting the cost), or `ABSTAIN`.
Minimal runnable example (`examples/custom_policy.py`):

```python
def my_policy(obs):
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
```

`python3 examples/custom_policy.py` evaluates it on both splits
(dev 21/25, mean regret 1.084; test 25/25, mean regret 0.654).
To contribute a case instead, include the case id, split, policy, seed and
a minimal reproduction in your report.

## Real-model evaluation (not yet run)

`src/voi_agentbench/providers.py` defines the provider interface, the
allowlist observation and the prompt builder (prompt version 2: neutral
visible text and display names replaced internal annotations that could
hint at the answer; do not mix model evaluations across prompt versions —
offline baseline numbers are unaffected because policies do not read
prompts). No provider is configured; `UnconfiguredProvider` raises rather
than fabricating responses, token consumption stays `null`, and no model
leaderboard is generated without model results. To evaluate a real model,
inject an authorised provider and record its returned token counts; until
then token metrics stay N/A. No paid API was called in phase 1.

## Case-set quality audit

`src/voi_agentbench/quality.py` (CLI: `scripts/audit_cases.py`, `--json`
for the full report, `--strict` to fail on warnings) audits the synthetic
case set itself — descriptive statistics over hand-constructed cases, not
evidence about any real agent:

- **Duplicates:** exact id/title/description duplicates and *structural*
  duplicates (same decision problem under renamed options/titles) are
  errors; near-duplicate text (token Jaccard ≥ 0.6) is a warning.
- **Category balance:** counts/shares, max/min ratio, chi-square vs
  uniform, normalised entropy — overall and per dev/test split, with a
  split id-overlap (leak) check.
- **Difficulty distribution:** regret of acting on observed information
  unchecked, bucketed as trivial-act (0) / mild trap (≤2) / severe trap
  (>2), plus how often verification is affordable and actually pays.

Current set: no duplicates or warnings; categories exactly balanced
(10 each, χ²=0, entropy 1.0); difficulty 8 trivial / 7 mild / 35 severe
(70% severe-trap — verification-stressing by construction, as noted
above), verification pays in 40/50 cases, abstaining is optimal in 3/50,
and the largest qualitative "shape" group covers 16/50 cases, which is
the main template-diversity limit to watch as the set grows.

## Limitations / next steps

- **Perfect-reveal limitation:** verification/request/replan disclose the
  exact truth. Real verification is noisy and partial; add noisy/partial
  reveals before drawing conclusions about verification value in practice.
- **Synthetic, small, single-step:** 50 hand-built cases (n=25 test),
  single-step episodes. Extend to multi-step budgeted sequences (phase 2,
  target 500 substantively distinct cases after quality review) and validate
  against naturally occurring tasks. The multi-step design — episode
  schema, partial/noisy reveals replacing the perfect reveal, stopping
  metrics, roadmap and acceptance criteria — is specified in
  [`docs/MULTI_STEP.md`](docs/MULTI_STEP.md); it is **design only, not
  implemented**, and no multi-step results exist.
- No real-model results yet; the provider interface is unexercised.

## Name

Renamed from the working title "VerifyBench" to **VoI-AgentBench**
(Value-of-Information Agent Benchmark) after a name check found an existing
benchmark with the former name; see `docs/NAME_CHECK.md`. This project is
not affiliated with that benchmark.

## License

MIT — see [LICENSE](LICENSE).
