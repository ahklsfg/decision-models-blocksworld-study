"""OpenRouter Decisions API backend (Jev and other decision models).

Schema verified against https://openrouter.ai/blog/insights/what-is-jev/ on 2026-11-12:

POST https://openrouter.ai/api/alpha/decisions
{"model": "typesafe/jev-1.14",
 "state": "<text>",
 "questions": {"<id>": {"type": "choice", "instructions": "<question>",
                        "criteria": {"<option name>": "<description>", ...}}}}

Response:
{"model": "typesafe/jev-1.14-20261014",
 "answers": {"<id>": {"type": "choice", "choice": "<option name>",
                      "probabilities": {...}, "confidence": 1}},
 "usage": {"input_tokens": 357, "output_tokens": 38, "cost": 1.4994e-05},
 "id": "...", "provider": "TypeSafe"}

This is NOT the chat completions API. No routing or fallback fields are sent
because none are documented for this endpoint; instead the returned model and
provider are recorded, and a mismatch with the requested model is flagged.
"""
from __future__ import annotations

from typing import Optional

from ..schemas import DecisionResult
from ..utils.budget import BudgetGuard, estimate_cost
from .base import post_with_retries

QUESTION_ID = "q"


class OpenRouterDecisions:
    def __init__(self, *, api_key, url, model, price_per_mtok, budget: BudgetGuard,
                 timeout=90, max_retries=1, http_post=None):
        self.name, self.model = "openrouter-decisions", model
        self.url, self._api_key = url, api_key
        self.price, self.budget = price_per_mtok, budget
        self.timeout, self.max_retries, self.http_post = timeout, max_retries, http_post

    def fingerprint(self) -> dict:
        return {"provider": self.name, "url": self.url, "model": self.model}

    def decide(self, state: str, question: str, options: dict, context: Optional[dict] = None) -> DecisionResult:
        payload = {"model": self.model, "state": state,
                   "questions": {QUESTION_ID: {"type": "choice", "instructions": question, "criteria": dict(options)}}}
        result = DecisionResult(provider=self.name, model_requested=self.model, raw_prompt=payload)
        if not self._api_key:
            result.error = "missing API key"
            return result
        billed_text = state + question + "".join(f"{k}{v}" for k, v in options.items())
        est = estimate_cost(billed_text, self.price)
        result.cost_estimated = est
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        body, error, _attempts, latency = post_with_retries(
            url=self.url, headers=headers, payload=payload, timeout=self.timeout, max_retries=self.max_retries,
            http_post=self.http_post, budget=self.budget, estimated_usd=est, model=self.model,
            purpose=(context or {}).get("purpose", "decide"),
            cost_from_body=lambda b: (b.get("usage") or {}).get("cost"))
        result.latency_s = round(latency, 3)
        if body is None:
            result.error = error
            return result
        return parse_decision_response(body, result, list(options))


def parse_decision_response(body: dict, result: DecisionResult, allowed: list) -> DecisionResult:
    result.raw_response = body
    result.model_returned = str(body.get("model", ""))
    if body.get("provider"):
        result.provider = f"openrouter-decisions/{body['provider']}"
    result.usage = body.get("usage") or {}
    result.cost_actual = result.usage.get("cost")
    answer = (body.get("answers") or {}).get(QUESTION_ID)
    if not isinstance(answer, dict) or "choice" not in answer:
        result.parse_failure = "no choice answer in response"
        return result
    if answer["choice"] not in allowed:
        result.parse_failure = f"choice {answer['choice']!r} is not one of the options"
        return result
    result.selected = answer["choice"]
    probs = answer.get("probabilities")
    if isinstance(probs, dict):
        result.probabilities = {k: float(v) for k, v in probs.items() if k in allowed}
    if answer.get("confidence") is not None:
        result.confidence = float(answer["confidence"])
    return result


def model_mismatch(requested: str, returned: str) -> bool:
    """True if the served snapshot is not a version of the requested model
    (e.g. a silent fallback). 'typesafe/jev-1.14-20261014' matches 'typesafe/jev-1.14'."""
    return bool(returned) and not returned.startswith(requested.lstrip("~"))
