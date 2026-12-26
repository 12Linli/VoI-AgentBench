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
  expose only agent-visible fields (tested: no true utilities leak).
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
python3 scripts/run_experiment.py 42     # writes results/ (seed 42)
python3 scripts/audit_cases.py           # case-set quality audit (below)
python3 -m unittest discover -s tests -v
python3 examples/quickstart.py           # shows an agent-visible prompt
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
`results/per_case.csv`, `results/failures.json`, `results/summary.json`,
`results/{accuracy,regret,cost}.svg`. Dataset: `datasets/cases.jsonl`.

Re-running `python3 scripts/run_experiment.py 42` reproduces every number
above exactly (seeded policies and bootstrap); only the measured
`mean_latency_s` fields vary between runs, as they are wall-clock timings.

**Reading these numbers honestly:** the case set is deliberately
verification-stressing (the observed-best option is often wrong/infeasible),
so Always-Act accuracy is far below any natural prevalence, and selective
policies look strong partly by construction — especially under the
perfect-reveal assumption, where verification can never mislead. With n=25
per split, CIs are wide. These are sanity/baseline results for the
framework, not evidence about real agents or LLMs.

## Real-model evaluation (not yet run)

`src/voi_agentbench/providers.py` defines the provider interface and prompt
builder. No provider is configured; `UnconfiguredProvider` raises rather than
fabricating responses. To evaluate a real model, inject an authorised
provider and record its returned token counts; until then token metrics stay
N/A. No paid API was called in phase 1.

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
