# Name check (2026-12-22, web search; rename applied 2026-12-26)

**Conflict found.** "VerifyBench" already names an ICLR 2026 benchmark,
*VerifyBench: Benchmarking Reference-based Reward Systems for Large Language
Models* (Yan et al.), evaluating reference-based reward/verifier systems on
math/logic/general reasoning completions, plus VerifyBench-Hard.

This project differs substantively — it evaluates an agent's *decision to
acquire information* (act / verify / request / abstain / replan) under
uncertainty, information cost, and budget, in sequential decision tasks rather
than answer-correctness verification — but the name collision would cause
confusion and imply affiliation.

**Resolution:** the project was renamed to **VoI-AgentBench**
(Value-of-Information Agent Benchmark) on 2026-12-26 — distribution name
`voi-agentbench`, import package `voi_agentbench`. "VerifyBench" above refers
only to the pre-existing external benchmark (and this project's former
working title); VoI-AgentBench is not affiliated with it.
