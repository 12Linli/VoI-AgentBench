"""LLM provider interface. No provider is configured by default and no paid
API is ever called implicitly. A real evaluation must inject a provider whose
credentials/consent the operator supplied explicitly; token counts then come
from the provider response, otherwise they stay N/A (None)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol

@dataclass
class ProviderResponse:
    action: str            # one of policies.ACTIONS
    chosen: str | None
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

def build_prompt(case) -> str:
    """Prompt exposes only agent-visible information (never true utilities)."""
    opts = "\n".join(
        f"- {o.name}: observed_utility={o.observed_utility}, "
        f"feasible_observed={o.feasible_observed}" for o in case.options)
    return (f"Task: {case.title}\n{case.description}\nOptions:\n{opts}\n"
            f"uncertainty={case.uncertainty} verify_cost={case.verify_cost} "
            f"request_cost={case.request_cost} budget={case.budget} stakes={case.stakes}\n"
            "Reply with one action: ACT <option> | VERIFY | "
            "REQUEST_INFORMATION | ABSTAIN | REPLAN")
