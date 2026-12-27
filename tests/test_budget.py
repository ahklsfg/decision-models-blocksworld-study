import pytest

from src.providers.base import post_with_retries
from src.providers.openrouter_decisions import OpenRouterDecisions
from src.utils.budget import BudgetExceeded, BudgetGuard, estimate_cost, estimate_tokens


class FakeResponse:
    def __init__(self, status, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text

    def json(self):
        return self._body


def test_estimate_is_conservative():
    text = "x" * 4000                      # roughly 1000 real tokens
    assert estimate_tokens(text) >= 2000
    assert estimate_cost(text, 0.042) > 1000 * 0.042 / 1e6


def test_guard_blocks_before_limit(tmp_path):
    g = BudgetGuard(tmp_path / "ledger.jsonl", max_usd=1.0, reserve_usd=0.10)
    assert g.limit == pytest.approx(0.90)
    g.check(0.89)
    with pytest.raises(BudgetExceeded):
        g.check(0.91)


def test_ledger_is_persistent_and_prefers_actual_cost(tmp_path):
    path = tmp_path / "ledger.jsonl"
    g = BudgetGuard(path, 1.0, 0.1)
    g.record(model="m", purpose="p", estimated_usd=0.50, actual_usd=0.10, ok=True)   # actual wins
    g.record(model="m", purpose="p", estimated_usd=0.30, actual_usd=None, ok=False)  # failure: charged at estimate
    again = BudgetGuard(path, 1.0, 0.1)                                               # new process, same ledger
    assert again.spent() == pytest.approx(0.40)
    with pytest.raises(BudgetExceeded):
        again.check(0.51)


def test_no_request_is_sent_when_over_budget(tmp_path):
    g = BudgetGuard(tmp_path / "l.jsonl", 1.0, 0.1)
    g.record(model="m", purpose="p", estimated_usd=0.9, actual_usd=None, ok=True)
    sent = []
    with pytest.raises(BudgetExceeded):
        post_with_retries(url="u", headers={}, payload={}, timeout=1, max_retries=0, budget=g, estimated_usd=0.01,
                          http_post=lambda *a, **k: sent.append(1))
    assert sent == []


def test_retries_are_bounded_and_each_attempt_is_charged(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    g = BudgetGuard(tmp_path / "l.jsonl", 1.0, 0.1)
    calls = []

    def always_500(url, headers, json, timeout):
        calls.append(1)
        return FakeResponse(500, text="boom")

    body, error, attempts, _ = post_with_retries(url="u", headers={}, payload={}, timeout=1, max_retries=2,
                                                 budget=g, estimated_usd=0.01, http_post=always_500)
    assert body is None and "500" in error
    assert attempts == len(calls) == 3                     # 1 try + 2 retries, then stop
    assert g.spent() == pytest.approx(0.03)                # every failed attempt counted
    assert all(not e["ok"] for e in g.entries())


def test_client_errors_are_not_retried(tmp_path):
    calls = []

    def bad_request(url, headers, json, timeout):
        calls.append(1)
        return FakeResponse(400, text="bad model")

    body, error, attempts, _ = post_with_retries(url="u", headers={}, payload={}, timeout=1, max_retries=3, http_post=bad_request)
    assert body is None and attempts == 1 and len(calls) == 1


def test_decision_client_stops_at_budget(tmp_path):
    g = BudgetGuard(tmp_path / "l.jsonl", max_usd=0.0001, reserve_usd=0.0)
    ok_body = {"model": "typesafe/jev-1.14-x", "answers": {"q": {"type": "choice", "choice": "A", "probabilities": {"A": 1, "B": 0}, "confidence": 1}},
               "usage": {"input_tokens": 400, "output_tokens": 0, "cost": 0.00004}}
    dm = OpenRouterDecisions(api_key="k", url="u", model="typesafe/jev-1.14", price_per_mtok=0.042, budget=g,
                             http_post=lambda *a, **k: FakeResponse(200, ok_body))
    n_ok = 0
    with pytest.raises(BudgetExceeded):
        for _ in range(20):
            assert dm.decide("state", "question", {"A": "x", "B": "y"}).selected == "A"
            n_ok += 1
    assert 1 <= n_ok < 20
    assert g.spent() <= 0.0001 + 1e-9
