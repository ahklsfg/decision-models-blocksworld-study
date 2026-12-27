"""Provider abstractions.

ChatBackend      -> anything that turns a prompt into text (generators, LLM judges)
DecisionModel    -> anything that picks one of several labelled options

Experiment code only uses these two interfaces, never a provider's request format.
"""
from __future__ import annotations

import time
from typing import Optional, Protocol

from ..schemas import ChatResult, DecisionResult, ProviderUnavailable
from ..utils.budget import BudgetGuard, estimate_cost

RETRY_STATUS = {429, 500, 502, 503, 504}
# Failures that happen while connecting (TLS handshake, DNS, refused connection): the request
# was never transmitted. They get their own small bounded retry allowance, separate from
# max_retries, because on some machines a local HTTPS scanner breaks a share of handshakes.
CONNECT_ERRORS = ("SSLError", "ConnectionError", "ConnectTimeout", "ProxyError")
MAX_CONNECT_RETRIES = 3


def is_transport_error(error) -> bool:
    """True for a network-level failure (no HTTP answer), False for an HTTP status or no error."""
    return bool(error) and not str(error).startswith("HTTP ")


class ChatBackend(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, *, temperature: float, max_tokens: int, purpose: str,
                 meta: Optional[dict] = None, logprobs: bool = False) -> ChatResult: ...


class DecisionModel(Protocol):
    name: str
    model: str

    def decide(self, state: str, question: str, options: dict, context: Optional[dict] = None) -> DecisionResult: ...


def _default_post(url, headers, json, timeout):
    import requests  # imported lazily so offline tests do not need it

    return requests.post(url, headers=headers, json=json, timeout=timeout)


def post_with_retries(*, url, headers, payload, timeout, max_retries, http_post=None,
                      budget: Optional[BudgetGuard] = None, estimated_usd: float = 0.0,
                      model: str = "", purpose: str = "", cost_from_body=None):
    """POST with a bounded number of retries. Every attempt is budget-checked and
    written to the ledger. Returns (body_or_None, error_or_None, attempts, latency_s)."""
    http_post = http_post or _default_post
    error, attempts, started = None, 0, time.time()
    attempt, connect_retries = 0, 0
    while attempt < 1 + max(0, max_retries):
        attempts += 1
        connect_failure = False
        if budget is not None:
            budget.check(estimated_usd)  # raises BudgetExceeded before anything is sent
        try:
            resp = http_post(url, headers=headers, json=payload, timeout=timeout)
            status = resp.status_code
            if status == 200:
                body = resp.json()
                if budget is not None:
                    actual = cost_from_body(body) if cost_from_body else None
                    budget.record(model=model, purpose=purpose, estimated_usd=estimated_usd, actual_usd=actual, ok=True)
                return body, None, attempts, time.time() - started
            error = f"HTTP {status}: {str(getattr(resp, 'text', ''))[:500]}"
            retryable = status in RETRY_STATUS
        except Exception as exc:  # network error, timeout, bad JSON
            error = f"{type(exc).__name__}: {exc}"
            retryable = True
            connect_failure = type(exc).__name__ in CONNECT_ERRORS
        if budget is not None:  # a failed attempt may still be billed: charge the estimate
            budget.record(model=model, purpose=purpose, estimated_usd=estimated_usd, actual_usd=None, ok=False, note=error[:200])
        if not retryable:
            break
        if connect_failure and connect_retries < MAX_CONNECT_RETRIES:
            connect_retries += 1          # nothing was sent: retry without using up max_retries
            time.sleep(1)
            continue
        if attempt < max_retries:
            time.sleep(2 * (attempt + 1))
        attempt += 1
    return None, error, attempts, time.time() - started


class OpenAIChatBackend:
    """Minimal OpenAI-compatible /chat/completions client."""

    def __init__(self, *, name, base_url, api_key, model, timeout=90, max_retries=1,
                 extra_headers=None, price_in=0.0, price_out=0.0, budget: Optional[BudgetGuard] = None,
                 http_post=None, extra_payload=None):
        self.name, self.model = name, model
        # extra request fields for one backend only (e.g. OpenRouter provider routing, reasoning off)
        self.extra_payload = dict(extra_payload or {})
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self.timeout, self.max_retries = timeout, max_retries
        self.extra_headers = dict(extra_headers or {})
        self.price_in, self.price_out = price_in, price_out
        self.budget, self.http_post = budget, http_post

    def fingerprint(self) -> dict:
        """Everything about this backend that can change an answer; part of every cache key."""
        return {"provider": self.name, "url": self.url, "model": self.model, "extra_payload": self.extra_payload}

    def complete(self, prompt, *, temperature, max_tokens, purpose, meta=None, logprobs=False) -> ChatResult:
        """max_tokens=None sends no limit: the provider's own maximum applies."""
        result = ChatResult(provider=self.name, model_requested=self.model)
        if not self._api_key:
            result.error = "missing API key"
            return result
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": temperature}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if logprobs:
            payload.update({"logprobs": True, "top_logprobs": 20})
        payload.update(self.extra_payload)
        est = 0.0
        if self.budget is not None:
            if self.price_in <= 0:
                raise ProviderUnavailable(f"{self.name}: a paid endpoint needs LOGPROB_PRICE_IN_PER_MTOK set so cost can be capped")
            if max_tokens is None:
                raise ProviderUnavailable(f"{self.name}: a paid endpoint needs an explicit max_tokens so cost can be capped")
            est = estimate_cost(prompt, self.price_in, max_tokens, self.price_out)
            result.cost_estimated = est
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json", **self.extra_headers}
        body, error, attempts, latency = post_with_retries(
            url=self.url, headers=headers, payload=payload, timeout=self.timeout, max_retries=self.max_retries,
            http_post=self.http_post, budget=self.budget, estimated_usd=est, model=self.model, purpose=purpose,
            cost_from_body=lambda b: (b.get("usage") or {}).get("cost"))
        result.attempts, result.latency_s = attempts, round(latency, 3)
        if body is None:
            result.error = error
            return result
        result.raw = body
        result.model_returned = body.get("model", "")
        if body.get("provider"):  # OpenRouter names the upstream provider that served the call
            result.provider = f"{self.name}/{body['provider']}"
        result.usage = body.get("usage") or {}
        result.cost_actual = result.usage.get("cost")
        try:
            choice = body["choices"][0]
            result.text = choice["message"].get("content") or ""
            result.finish_reason = choice.get("finish_reason")
            if logprobs:
                content = (choice.get("logprobs") or {}).get("content") or []
                if content:
                    result.top_logprobs = [{"token": t["token"], "logprob": t["logprob"]} for t in content[0].get("top_logprobs", [])]
        except (KeyError, IndexError, TypeError) as exc:
            result.error = f"unexpected response shape: {type(exc).__name__}: {exc}"
        return result
