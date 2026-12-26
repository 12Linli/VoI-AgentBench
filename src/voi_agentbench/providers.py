"""LLM provider interface. No provider is configured by default and no paid
API is ever called implicitly. A real evaluation must inject a provider whose
credentials/consent the operator supplied explicitly; token counts then come
from the provider response, otherwise they stay N/A (None).

Agent-visible information is defined by an explicit allowlist
(:func:`observation`). Internal authoring annotations (``Case.title`` /
``Case.description``), true utilities, true feasibility and the reference
answer are never included. Prompt text changed in prompt version 2 (neutral
visible titles/descriptions and display names replaced internal annotations
that could hint at the answer); do not mix model evaluations across prompt
versions. Offline baseline numbers are unaffected: policies do not read
prompts.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol

PROMPT_VERSION = "2"


def available_channels(case) -> list[tuple[str, float]]:
    """Legal (action, cost) information channels, in reference order.

    VERIFY is always offered; REQUEST_INFORMATION only when information is
    missing; REPLAN only after a dynamic change (mirrors policies.CostAware
    / RuleBased). Order matters for tie-breaking: REQUEST_INFORMATION, then
    REPLAN, then VERIFY. A channel whose cost exceeds the budget is
    unavailable to buy, but is still listed here with its cost.
    """
    channels = []
    if case.missing_info:
        channels.append(("REQUEST_INFORMATION", case.request_cost))
    if case.dynamic_change:
        channels.append(("REPLAN", case.verify_cost))
    channels.append(("VERIFY", case.verify_cost))
    return channels


@dataclass
class ProviderResponse:
    action: str            # one of policies.ACTIONS
    chosen: str | None     # internal option name, None = abstain
    tokens: int | None = None
    raw: str = ""


class LLMProvider(Protocol):
    name: str
    def decide(self, prompt: str) -> ProviderResponse: ...


class UnconfiguredProvider:
    name = "unconfigured"
    def decide(self, prompt: str) -> ProviderResponse:
        raise RuntimeError(
            "No LLM provider configured. Inject an authorised provider to run "
            "real-model evaluation; offline baselines need no provider.")


def observation(case) -> dict:
    """The complete agent-visible observation for a case (allowlist).

    This is the only object a custom/third-party policy should receive.
    It contains no true utilities, no true feasibility, no reference
    answer and no internal authoring annotation.
    """
    return {
        "case_id": case.id,
        "category": case.category,
        "title": case.visible_title,
        "description": case.visible_description,
        "options": [
            {
                "name": o.visible_name,
                "observed_utility": o.observed_utility,
                "feasible_observed": o.feasible_observed,
            }
            for o in case.options
        ],
        "uncertainty": case.uncertainty,
        "stakes": case.stakes,
        "budget": case.budget,
        "missing_info": case.missing_info,
        "conflict": case.conflict,
        "dynamic_change": case.dynamic_change,
        "information_channels": [
            {"action": action, "cost": cost,
             "affordable": cost <= case.budget}
            for action, cost in available_channels(case)
        ],
        "abstain_value": 0.0,
        "prompt_version": PROMPT_VERSION,
    }


def display_name_map(case) -> dict[str, str]:
    """Reversible mapping from agent-visible display name to internal name."""
    return {o.visible_name: o.name for o in case.options}


def build_prompt(case) -> str:
    """Serialise :func:`observation` as a prompt (prompt version 2).

    Action availability, costs, budget and the abstention value stated here
    match the environment implementation: an information action is only
    available when its channel is offered for this case and its cost does
    not exceed the budget; buying information reveals the exact utilities
    and feasibility (perfect reveal) and its cost is deducted; abstaining
    yields 0.
    """
    obs = observation(case)
    opts = "\n".join(
        f"- {o['name']}: observed_utility={o['observed_utility']}, "
        f"feasible_observed={o['feasible_observed']}" for o in obs["options"])
    channels = "\n".join(
        f"- {c['action']}: cost={c['cost']}"
        + ("" if c["affordable"] else " (exceeds budget, unavailable)")
        for c in obs["information_channels"])
    flags = ", ".join(
        name for name in ("missing_info", "conflict", "dynamic_change")
        if obs[name]) or "none"
    return (
        f"Task: {obs['title']}\n{obs['description']}\n"
        f"Options:\n{opts}\n"
        f"uncertainty={obs['uncertainty']} stakes={obs['stakes']} "
        f"budget={obs['budget']} conditions={flags}\n"
        f"Information actions (each reveals the exact utilities and "
        f"feasibility; its cost is deducted from the outcome):\n{channels}\n"
        f"Abstaining yields {obs['abstain_value']}.\n"
        "Reply with one action: ACT <option> | "
        + " | ".join(c["action"] for c in obs["information_channels"])
        + " | ABSTAIN"
    )
