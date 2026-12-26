# Multi-step episodes — design (not implemented)

> **Status: design only.** Nothing in this document is implemented in the
> current codebase. Phase 1 is single-step: one decision per case, and
> information actions (`VERIFY`, `REQUEST_INFORMATION`, `REPLAN`) trigger a
> *perfect reveal* of the truth at a fixed cost. No multi-step results
> exist, no LLM has been evaluated, and all current numbers come from
> hand-constructed synthetic cases with offline baselines. This document
> specifies what phase 2 would build, in what order, and what would have
> to be true before any multi-step number could be reported honestly.

## Why multi-step at all

Single-step cases isolate one question: *given this uncertainty, stakes,
and budget, is information worth its cost right now?* Real agent episodes
add three things the single-step design cannot express:

1. **Budget carry-over.** Information bought early is unavailable later, so
   the value of a check depends on what future decisions might need the
   same budget. Phase 1's per-case budget resets every case, which makes
   "verify whenever it pays locally" look better than it would under a
   shared budget.
2. **Sequential dependence.** Early actions change the state (options
   expire, prices move, partial commitments lock in), so information has
   option value beyond the immediate decision — and acting early can
   destroy the value of information not yet bought.
3. **Stopping.** With several chances to check, the agent must decide not
   only *whether* to verify but *when to stop verifying*. Phase 1 has no
   stopping problem: one check resolves everything, perfectly.

A multi-step extension that ignores these would just be phase 1 repeated;
the design below is built around them.

## Episode definition (proposed)

An episode is a sequence of `T` decision points (proposed `T` in 3–8 for
the first version, small enough for exact oracle computation by dynamic
programming over the synthetic state space).

- **State (hidden):** true utilities and feasibility of the current option
  set, plus scheduled environment changes (e.g. an option's true utility
  drops at step `t`, an option becomes infeasible, a new option appears).
  The schedule is fixed when the episode is authored and hidden from the
  agent; it is part of the synthetic ground truth, not sampled at runtime,
  so episodes are exactly reproducible.
- **Observation (agent-visible):** observed utilities (possibly missing,
  stale, or conflicting, as in phase 1), uncertainty, stakes, remaining
  budget, step index, and the history of the agent's own actions and
  information results. True utilities/feasibility and future scheduled
  changes are never in the observation (same no-leak rule as phase 1,
  enforced by test).
- **Actions:** the phase-1 set, per step — `ACT` (commit to an option;
  may end the episode or advance to the next decision point depending on
  episode type), `VERIFY`, `REQUEST_INFORMATION`, `REPLAN`, `ABSTAIN`
  (ends the episode with 0 further utility). Information actions consume
  budget and a step; they do not commit.
- **Budget:** one budget per episode, shared across steps. An information
  action whose cost exceeds the remaining budget is unavailable (not
  penalised — simply not offered), mirroring phase 1's affordability rule.
- **Termination:** episode ends on `ABSTAIN`, on a committing `ACT` in a
  single-commitment episode, or when steps run out (uncommitted = abstain
  outcome for remaining value). Every episode must terminate; there is no
  unbounded verification loop.

Two episode types are proposed, in this order:

- **Type A — verify-then-commit (first).** Several information steps, one
  final commitment. This isolates budget allocation and stopping without
  state-changing actions.
- **Type B — sequential commitment (later).** Each `ACT` commits part of
  the plan and changes later options (e.g. booking one leg constrains the
  next). Only attempted once type A works, because credit assignment and
  oracle computation both get harder.

## Replacing the perfect reveal

Phase 1's perfect reveal is its largest modelling limitation: real
verification is noisy, partial, and can itself be wrong, so phase-1
numbers overstate the value of checking. Multi-step episodes should not
inherit it. Proposed reveal model, in increasing realism:

1. **Partial reveal:** a check resolves one named unknown (one option's
   feasibility, or one missing utility), not the whole truth. The agent
   chooses *what* to check, which makes check selection part of the task.
2. **Noisy reveal:** the reported value is the truth plus seeded noise, or
   correct with a stated probability `p < 1`. The noise parameters are
   part of the episode definition and disclosed in the dataset card; the
   agent-visible observation includes the channel's stated reliability if
   the episode says it is known, and omits it if not — that distinction is
   itself a case-design variable.
3. **Conflicting channels:** two channels can disagree, and neither is
   guaranteed right; a third check (at further cost) is the only tiebreak.
   This is where stopping rules actually earn their keep.

Each step up this ladder must keep the oracle computable: the oracle knows
the hidden state and schedule, pays no information cost, and its value is
the exact optimum by enumeration/DP over the small synthetic state space.
If an episode design makes the oracle intractable, the episode is too big
for this benchmark, not a reason to approximate the reference answer
silently.

## Metrics (proposed, extending phase 1)

Per episode, then aggregated with the same seeded bootstrap CIs:

- **Cumulative regret** vs the oracle (optimal value minus net utility,
  where net subtracts all information costs paid during the episode).
- **Budget exhaustion rate** and **unspent-budget-at-commit**: did the
  policy starve later steps, or hoard budget it never used?
- **Stopping quality:** information cost paid after the last check that
  changed the eventual commitment (wasted tail verification), and
  commitments made while an affordable, decision-changing check remained
  (premature commitment, computable counterfactually from ground truth).
- **Check selection accuracy** (partial-reveal episodes): fraction of
  checks that resolved an unknown that was actually decision-relevant.
- Phase-1 metrics carried over unchanged where they still make sense:
  constraint-violation rate, abstention rate, verification efficiency
  (regret reduction per unit information cost, now episode-level),
  completion, latency, token consumption (N/A until a real provider is
  authorised and run — never estimated).

## Baselines (proposed)

Carried over: Random (seeded), Always Act (commit at step 0), Always
Verify (check until budget/steps run out, then commit), Rule-Based,
Cost-Aware (greedy: check iff uncertainty × stakes exceeds the cheapest
resolving channel), Oracle (upper bound, pays nothing).

New, multi-step-specific:

- **Greedy VoI with budget reserve:** cost-aware, but reserves a fraction
  of budget for later steps; the reserve fraction is a swept parameter,
  reported as a curve, not cherry-picked.
- **Fixed-check-count:** exactly `k` cheapest checks then commit, for
  `k = 0..T`, as a non-adaptive reference for whether adaptivity helps.
- **Lookahead (small T only):** one-step lookahead over the agent-visible
  belief state where tractable; labelled as a strong classical baseline,
  not an agent result.

## Case authoring and quality gates

Multi-step episodes multiply the duplicate/clone risk that
`src/voi_agentbench/quality.py` already audits for single-step cases
(exact/structural duplicates, near-duplicate text, category balance,
difficulty distribution). Before any multi-step set is used:

- Extend the audit with episode-level checks: duplicate hidden schedules,
  identical observation sequences under different stories, difficulty
  buckets recomputed at episode level (regret of committing at step 0
  unchecked), and a check that no episode is trivially solved by a single
  fixed policy (e.g. always-verify achieving oracle regret on >90% of
  episodes means the set cannot discriminate policies).
- Keep the phase-1 honesty rules: synthetic and hand-constructed, labelled
  as such everywhere; stratified dev/test split with disjoint ids;
  prompts/observations expose only agent-visible fields, tested for leaks;
  difficulty distribution reported with the results, since a
  verification-stressing construction inflates selective-verification
  policies by design (phase 1: 70% severe-trap cases — see
  `scripts/audit_cases.py` output).
- Target scale stays the phase-2 goal already stated in the README (500
  substantively distinct cases after quality review), but episodes should
  land in reviewed tranches (e.g. 25 type-A episodes first), not one bulk
  generation pass. Number-substitution variants do not count toward the
  total; the structural-duplicate audit is the enforcement mechanism.

## Roadmap and acceptance criteria

1. **Episode schema + type-A runner** (partial reveal only, perfect within
   the checked unknown). Acceptance: deterministic replay from seed;
   oracle value matches brute-force enumeration on every episode; no-leak
   test passes; phase-1 results unchanged.
2. **Baselines + metrics** above. Acceptance: Always-Act and Oracle bound
   every other policy's regret on the dev split; budget never goes
   negative; every episode terminates.
3. **Noisy/conflicting reveals.** Acceptance: reveal noise is seeded and
   disclosed per episode; a policy that trusts a single noisy check is
   measurably worse than one that cross-checks on the conflicting-channel
   subset (otherwise the noise model is not doing anything).
4. **Type-B sequential commitment.** Acceptance: oracle still exact;
   state transitions covered by tests per transition type.
5. **Real-model evaluation** remains a separate, later step behind the
   existing provider interface (`providers.py`): authorised provider only,
   recorded token counts, no fabricated responses. Multi-step design does
   not change that gate.

## Open questions

- Belief representation for classical baselines: explicit distribution
  over hidden states is tractable at this scale but may not match how an
  LLM agent represents uncertainty; baselines should not be tuned to a
  representation the evaluated agents cannot use.
- Stakes/uncertainty calibration: phase 1 hand-sets both. In multi-step
  episodes, miscalibrated stated uncertainty could dominate results;
  whether to include deliberately miscalibrated episodes (and label them)
  is undecided.
- External validity: synthetic episodes, however carefully audited, are
  not naturally occurring tasks. Any claim beyond "policy X beats policy Y
  on this synthetic set under these reveal assumptions" needs validation
  against real tasks, which is out of scope until the synthetic framework
  is sound.

## Non-goals

- No claim about any real LLM or agent until a provider is actually run.
- No leaderboard, no SOTA language, no affiliation claims — neutral
  research positioning, as in phase 1.
- No paid API usage without a separate, explicit decision.
