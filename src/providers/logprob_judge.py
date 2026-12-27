"""Constrained single-token logprob judge.

Asks an ordinary LLM for one answer letter (max_tokens=1) and reads the
probabilities of the allowed letters from the first token's top_logprobs.
If the backend returns no logprobs the judge reports itself unavailable;
it never invents probabilities.
"""
from __future__ import annotations

import math
from typing import Optional

from ..schemas import DecisionResult


def label_probabilities(top_logprobs: list, labels: list) -> tuple[Optional[dict], float]:
    """Return (normalised probabilities over labels, mass on labels before normalising)."""
    mass = {label: 0.0 for label in labels}
    for entry in top_logprobs or []:
        token = str(entry["token"]).strip().strip("()." ).upper()
        if token in mass:
            mass[token] += math.exp(entry["logprob"])
    total = sum(mass.values())
    if total <= 0:
        return None, 0.0
    return {k: v / total for k, v in mass.items()}, total


class LogprobJudge:
    def __init__(self, chat, temperature=0.0):
        self.chat = chat
        self.name, self.model = f"logprob:{chat.name}", chat.model
        self.temperature = temperature

    def decide_prompt(self, prompt: str, labels: list, meta=None) -> DecisionResult:
        res = self.chat.complete(prompt, temperature=self.temperature, max_tokens=1,
                                 purpose="logprob", meta=meta, logprobs=True)
        out = DecisionResult(provider=self.name, model_requested=self.model, model_returned=res.model_returned,
                             usage=res.usage, cost_estimated=res.cost_estimated, cost_actual=res.cost_actual,
                             latency_s=res.latency_s, raw_prompt=prompt, raw_response=res.raw, error=res.error)
        if res.provider:
            out.provider = f"{self.name}|{res.provider}"  # keeps the upstream provider that served the call
        if res.error:
            return out
        if not res.top_logprobs:
            out.parse_failure = "logprobs_unavailable"
            return out
        probs, mass = label_probabilities(res.top_logprobs, labels)
        out.allowed_mass = mass
        if probs is None:
            out.parse_failure = "no probability mass on the allowed labels"
            return out
        out.probabilities = probs
        out.selected = max(labels, key=lambda k: probs[k])
        out.confidence = probs[out.selected]
        return out
