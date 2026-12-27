import json
import math

import pytest

from src.providers.base import OpenAIChatBackend
from src.providers.logprob_judge import LogprobJudge, label_probabilities
from src.providers.openrouter_decisions import OpenRouterDecisions, model_mismatch
from src.schemas import ProviderUnavailable
from src.utils.budget import BudgetGuard

SECRET = "sk-test-SECRET-123"


class FakeResponse:
    def __init__(self, status, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text

    def json(self):
        return self._body


# the example response published in OpenRouter's Jev article, with our question id
DOC_RESPONSE = {
    "model": "typesafe/jev-1.14-20261014",
    "answers": {"q": {"type": "choice", "choice": "B", "probabilities": {"A": 0.2, "B": 0.7, "C": 0.1}, "confidence": 0.7}},
    "usage": {"input_tokens": 357, "output_tokens": 38, "cost": 1.4994e-05},
    "id": "gen-dec-1", "provider": "TypeSafe",
}


# real response shape from the live Gemini Decision 1 smoke test on 2026-11-13 (generation id removed).
# Differences from Jev: unrounded probabilities, output_tokens 0, and "confidence" is the top
# probability (Jev reports the margin between the top two), so confidence is not comparable across models.
GEMINI_RESPONSE = {
    "model": "google/gemini-decision-1-20261111",
    "answers": {"q": {"type": "choice", "choice": "A",
                      "probabilities": {"A": 0.7109909641810179, "B": 0.2890090358189821},
                      "confidence": 0.7109909641810179}},
    "usage": {"input_tokens": 125, "output_tokens": 0, "cost": 1.25e-05, "is_byok": False,
              "cost_details": {"upstream_inference_cost": 1.25e-05, "upstream_inference_prompt_cost": 1.25e-05,
                               "upstream_inference_completions_cost": 0}},
    "id": "gen-dec-REMOVED", "provider": "Google AI Studio",
}


def make_dm(tmp_path, body=DOC_RESPONSE, status=200, capture=None):
    def post(url, headers, json, timeout):
        if capture is not None:
            capture.update(url=url, headers=headers, payload=json)
        return FakeResponse(status, body, text="err")
    return OpenRouterDecisions(api_key=SECRET, url="https://openrouter.ai/api/alpha/decisions", model="typesafe/jev-1.14",
                               price_per_mtok=0.042, budget=BudgetGuard(tmp_path / "l.jsonl", 1.0, 0.1), max_retries=0, http_post=post)


def test_decisions_request_matches_documented_schema(tmp_path):
    seen = {}
    make_dm(tmp_path, capture=seen).decide("STATE", "QUESTION", {"A": "one", "B": "two", "C": "three"})
    assert seen["url"].endswith("/api/alpha/decisions")
    assert seen["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert seen["payload"] == {"model": "typesafe/jev-1.14", "state": "STATE",
                               "questions": {"q": {"type": "choice", "instructions": "QUESTION",
                                                   "criteria": {"A": "one", "B": "two", "C": "three"}}}}
    assert "messages" not in seen["payload"]          # not the chat completions API


def test_decisions_response_parsing(tmp_path):
    res = make_dm(tmp_path).decide("s", "q", {"A": "1", "B": "2", "C": "3"})
    assert res.selected == "B" and res.confidence == 0.7
    assert res.probabilities == {"A": 0.2, "B": 0.7, "C": 0.1}
    assert res.model_returned == "typesafe/jev-1.14-20261014"
    assert res.cost_actual == pytest.approx(1.4994e-05) and res.cost_estimated > res.cost_actual
    assert res.usage["input_tokens"] == 357 and "TypeSafe" in res.provider
    assert res.error is None and res.parse_failure is None


def test_secret_never_appears_in_stored_fields(tmp_path):
    res = make_dm(tmp_path).decide("s", "q", {"A": "1", "B": "2", "C": "3"})
    assert SECRET not in json.dumps(res.to_dict(), default=str)
    assert SECRET not in (tmp_path / "l.jsonl").read_text()


def test_unknown_choice_is_a_parse_failure_not_a_guess(tmp_path):
    body = json.loads(json.dumps(DOC_RESPONSE))
    body["answers"]["q"]["choice"] = "Z"
    res = make_dm(tmp_path, body=body).decide("s", "q", {"A": "1", "B": "2"})
    assert res.selected is None and res.parse_failure


def test_http_error_is_reported_as_error(tmp_path):
    res = make_dm(tmp_path, body=None, status=401).decide("s", "q", {"A": "1", "B": "2"})
    assert res.selected is None and "401" in res.error


def test_missing_key_makes_no_request(tmp_path):
    dm = OpenRouterDecisions(api_key="", url="u", model="m", price_per_mtok=0.042, budget=BudgetGuard(tmp_path / "l.jsonl", 1, 0.1),
                             http_post=lambda *a, **k: pytest.fail("no request expected"))
    assert dm.decide("s", "q", {"A": "1", "B": "2"}).error == "missing API key"


def test_model_mismatch_detection():
    assert not model_mismatch("typesafe/jev-1.14", "typesafe/jev-1.14-20261014")
    assert not model_mismatch("~typesafe/jev-latest", "")
    assert model_mismatch("typesafe/jev-1.14", "typesafe/jev-1.13-20260915")
    assert model_mismatch("typesafe/jev-1.14", "perplexity/pplx-decider-v1.1-27b")


# ---- chat backend ----

def chat_body(text="hello", top=None):
    choice = {"message": {"role": "assistant", "content": text}}
    if top is not None:
        choice["logprobs"] = {"content": [{"token": text, "logprob": -0.1, "top_logprobs": top}]}
    return {"model": "deepseek-v4.1-flash", "choices": [choice], "usage": {"prompt_tokens": 12, "completion_tokens": 3}}


def make_chat(body, capture=None, **kw):
    def post(url, headers, json, timeout):
        if capture is not None:
            capture.update(url=url, headers=headers, payload=json)
        return FakeResponse(200, body)
    return OpenAIChatBackend(name="opencode-go", base_url="https://opencode.ai/inference/go/openai/v1", api_key=SECRET,
                             model="deepseek-v4.1-flash", http_post=post, **kw)


def test_chat_request_and_response():
    seen = {}
    res = make_chat(chat_body("hi"), capture=seen, extra_headers={"User-Agent": "ua", "x-opencode-session": "sid"}).complete(
        "PROMPT", temperature=0.0, max_tokens=5, purpose="t")
    assert seen["url"] == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert seen["payload"]["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert seen["headers"]["x-opencode-session"] == "sid" and "logprobs" not in seen["payload"]
    assert res.text == "hi" and res.usage["prompt_tokens"] == 12 and res.error is None
    assert SECRET not in json.dumps(res.to_dict(), default=str)


def test_label_probabilities_normalise_and_report_mass():
    top = [{"token": "A", "logprob": math.log(0.6)}, {"token": " b", "logprob": math.log(0.2)}, {"token": "The", "logprob": math.log(0.2)}]
    probs, mass = label_probabilities(top, ["A", "B"])
    assert mass == pytest.approx(0.8)
    assert probs["A"] == pytest.approx(0.75) and probs["B"] == pytest.approx(0.25)
    assert label_probabilities([{"token": "The", "logprob": -1}], ["A", "B"]) == (None, 0.0)


def test_logprob_judge_uses_token_probabilities():
    top = [{"token": "B", "logprob": math.log(0.7)}, {"token": "A", "logprob": math.log(0.2)}]
    seen = {}
    res = LogprobJudge(make_chat(chat_body("B", top), capture=seen)).decide_prompt("p", ["A", "B"])
    assert seen["payload"]["logprobs"] is True and seen["payload"]["max_tokens"] == 1
    assert res.selected == "B" and res.allowed_mass == pytest.approx(0.9)
    assert res.probabilities["B"] == pytest.approx(0.7 / 0.9)


def test_logprob_judge_reports_unavailable_instead_of_inventing():
    res = LogprobJudge(make_chat(chat_body("I am 90% confident it is B"))).decide_prompt("p", ["A", "B"])
    assert res.parse_failure == "logprobs_unavailable"
    assert res.selected is None and res.probabilities is None


def test_paid_chat_endpoint_requires_a_price(tmp_path):
    chat = make_chat(chat_body(), budget=BudgetGuard(tmp_path / "l.jsonl", 1, 0.1))
    with pytest.raises(ProviderUnavailable):
        chat.complete("p", temperature=0, max_tokens=1, purpose="t")


# ---- second decision model and OpenRouter logprob routing (added 2026-11-13) ----

def test_extra_payload_is_sent_and_upstream_provider_recorded():
    body = chat_body("A", [{"token": "A", "logprob": math.log(0.9)}])
    body["provider"] = "SomeHost"
    seen = {}
    extra = {"provider": {"require_parameters": True}, "reasoning": {"effort": "none"}}
    res = LogprobJudge(make_chat(body, capture=seen, extra_payload=extra)).decide_prompt("p", ["A", "B"])
    assert seen["payload"]["provider"] == {"require_parameters": True}
    assert seen["payload"]["reasoning"] == {"effort": "none"}
    assert seen["payload"]["logprobs"] is True and seen["payload"]["top_logprobs"] == 20
    assert "SomeHost" in res.provider and res.selected == "A"


def test_no_extra_payload_by_default():
    seen = {}
    make_chat(chat_body("hi"), capture=seen).complete("P", temperature=0.0, max_tokens=5, purpose="t")
    assert "provider" not in seen["payload"] and "reasoning" not in seen["payload"]


def test_openrouter_logprob_payload_pins_provider_without_fallback():
    from types import SimpleNamespace
    from src.experiments.factory import openrouter_logprob_payload
    free = openrouter_logprob_payload(SimpleNamespace(logprob_provider="", logprob_reasoning_effort="none"))
    assert free == {"provider": {"require_parameters": True}, "reasoning": {"effort": "none"}}
    pinned = openrouter_logprob_payload(SimpleNamespace(logprob_provider="somehost/fp8", logprob_reasoning_effort=""))
    assert pinned == {"provider": {"require_parameters": True, "only": ["somehost/fp8"], "allow_fallbacks": False}}


def test_gemini_uses_same_adapter_with_its_own_model_id(tmp_path):
    seen = {}

    def post(url, headers, json, timeout):
        seen.update(url=url, payload=json)
        return FakeResponse(200, GEMINI_RESPONSE)
    dm = OpenRouterDecisions(api_key=SECRET, url="https://openrouter.ai/api/alpha/decisions", model="google/gemini-decision-1",
                             price_per_mtok=0.10, budget=BudgetGuard(tmp_path / "l.jsonl", 1.0, 0.1), max_retries=0, http_post=post)
    res = dm.decide("STATE", "QUESTION", {"A": "one", "B": "two"})
    assert seen["payload"]["model"] == "google/gemini-decision-1" and seen["url"].endswith("/api/alpha/decisions")
    assert res.selected in ("A", "B") and res.error is None and res.parse_failure is None
    assert sum(res.probabilities.values()) == pytest.approx(1.0, abs=0.02)
    assert not model_mismatch("google/gemini-decision-1", res.model_returned)
    assert model_mismatch("google/gemini-decision-1", "google/gemini-3.5-flash")   # a generative Gemini is a mismatch
    assert res.raw_response == GEMINI_RESPONSE                                     # model-specific fields are kept


def test_mock_backends_include_an_independent_gemini_mock():
    from src.config import load_config
    from src.experiments.factory import build_backends
    b = build_backends(load_config(), live_flag=False)
    assert b.live is False and b.gemini is not None and b.gemini.model != b.decision.model


# ---- no token limit, cache fingerprint, transport errors (added 2026-11-13) ----

def test_max_tokens_none_is_not_sent():
    seen = {}
    make_chat(chat_body("hi"), capture=seen).complete("P", temperature=0.0, max_tokens=None, purpose="t")
    assert "max_tokens" not in seen["payload"]


def test_paid_endpoint_refuses_a_call_without_a_token_limit(tmp_path):
    chat = make_chat(chat_body(), budget=BudgetGuard(tmp_path / "l.jsonl", 1, 0.1), price_in=0.2, price_out=0.7)
    with pytest.raises(ProviderUnavailable):
        chat.complete("p", temperature=0, max_tokens=None, purpose="t")


def test_cache_key_changes_with_every_inference_setting():
    from src.experiments.common import chat_inference
    from src.utils.caching import make_key
    base = make_chat(chat_body())
    k = lambda chat, **kw: make_key("t", "PROMPT", chat_inference(chat, **{"temperature": 0.0, "max_tokens": None, **kw}))
    keys = {
        k(base), k(base, max_tokens=800), k(base, temperature=0.7), k(base, logprobs=True),
        k(make_chat(chat_body(), extra_payload={"reasoning": {"effort": "none"}})),
        k(make_chat(chat_body(), extra_payload={"provider": {"only": ["x"]}})),
        k(OpenAIChatBackend(name="other-host", base_url="https://example.invalid/v1", api_key="k", model="deepseek-v4.1-flash")),
        k(OpenAIChatBackend(name="opencode-go", base_url="https://opencode.ai/inference/go/openai/v1", api_key="k", model="other-model")),
    }
    assert len(keys) == 8                      # every variation gives a different key
    assert k(base) == k(make_chat(chat_body()))  # and identical settings give the same key
    assert SECRET not in json.dumps(chat_inference(base, temperature=0.0, max_tokens=None))


class SSLError(Exception):
    """Stands in for requests.exceptions.SSLError (matched by class name)."""


def test_connection_failures_get_bounded_extra_retries(tmp_path, monkeypatch):
    import src.providers.base as base
    monkeypatch.setattr(base.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(url, headers, json, timeout):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise SSLError("certificate verify failed")
        return FakeResponse(200, {"ok": True})
    guard = BudgetGuard(tmp_path / "l.jsonl", 1, 0.1)
    body, error, attempts, _ = base.post_with_retries(url="u", headers={}, payload={}, timeout=1, max_retries=0,
                                                      http_post=flaky, budget=guard, estimated_usd=0.001)
    assert body == {"ok": True} and error is None and attempts == 3   # succeeded although max_retries is 0
    assert len(guard.entries()) == 3                                   # every attempt is still in the ledger

    def always(url, headers, json, timeout):
        calls["n"] += 1
        raise SSLError("certificate verify failed")
    calls["n"] = 0
    body, error, attempts, _ = base.post_with_retries(url="u", headers={}, payload={}, timeout=1, max_retries=1, http_post=always)
    assert body is None and "SSLError" in error
    assert attempts == 1 + base.MAX_CONNECT_RETRIES + 1                # bounded: never loops forever


class _ProbeChat:
    name, model = "openrouter-chat", "deepseek/deepseek-v4.1-flash"

    def __init__(self, results):
        self.results, self.calls = list(results), 0

    def complete(self, prompt, **kw):
        from src.schemas import ChatResult
        self.calls += 1
        r = self.results[min(self.calls, len(self.results)) - 1]
        return ChatResult(provider=self.name, model_requested=self.model, model_returned=self.model, **r)


def test_transport_failure_is_not_reported_as_unsupported(tmp_path):
    from src.experiments.smoke_test import logprob_capability
    tls = {"error": "SSLError: certificate verify failed"}
    good = {"text": "A", "top_logprobs": [{"token": "A", "logprob": math.log(0.8)}, {"token": "B", "logprob": math.log(0.19)}]}
    chat = _ProbeChat([tls])
    assert logprob_capability(chat, tmp_path / "a")[0] == "undetermined" and chat.calls == 3
    chat = _ProbeChat([tls, good])
    assert logprob_capability(chat, tmp_path / "b")[0] == "available" and chat.calls == 2
    again = _ProbeChat([tls])                                  # confirmation is persisted: no new probe needed
    assert logprob_capability(again, tmp_path / "b")[0] == "available" and again.calls == 0
    chat = _ProbeChat([{"error": "HTTP 400: logprobs are not supported"}])
    assert logprob_capability(chat, tmp_path / "c")[0] == "unsupported" and chat.calls == 1
    chat = _ProbeChat([{"text": "A"}])                         # answered, but without logprobs
    assert logprob_capability(chat, tmp_path / "d")[0] == "unsupported" and chat.calls == 1
