"""Build backends for a run. Live backends are created only when BOTH the
--live flag and ENABLE_LIVE_API_CALLS=true are present; otherwise mocks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ..config import ROOT, Config
from ..providers.base import OpenAIChatBackend
from ..providers.mock import MockChat, MockDecision
from ..providers.opencode_go import make_opencode_backend
from ..providers.openrouter_decisions import OpenRouterDecisions
from ..utils.budget import BudgetGuard
from .common import REASONING_OFF


@dataclass
class Backends:
    live: bool
    generator: Any
    judge: Any
    decision: Any
    logprob_chat: Optional[Any]
    budget: Optional[BudgetGuard]
    notes: list
    gemini: Any = None  # second decision model (same Decisions API, different model id)
    full_generator: Any = None  # generator with reasoning on, whatever the run's reasoning mode


def results_dir(live: bool, split: str) -> Path:
    return ROOT / "results" / ("live" if live else "dryrun") / split


def live_allowed(cfg: Config, live_flag: bool) -> bool:
    return bool(live_flag and cfg.enable_live_api_calls)


def build_backends(cfg: Config, live_flag: bool, reasoning: str = "on") -> Backends:
    """reasoning="off" sends REASONING_OFF on generator and LLM-judge calls (same provider, same model).
    `full_generator` always reasons; it is used only for the full-reasoning lookahead reference."""
    notes = []
    off = reasoning == "off"
    if not live_allowed(cfg, live_flag):
        if live_flag and not cfg.enable_live_api_calls:
            notes.append("--live was given but ENABLE_LIVE_API_CALLS is not true in .env: running OFFLINE with mocks.")
        suffix = "-reasoning-off" if off else ""
        return Backends(False, MockChat("mock-generator" + suffix), MockChat("mock-judge" + suffix), MockDecision(),
                        MockChat("mock-logprob"), None, notes, gemini=MockDecision("mock-gemini"),
                        full_generator=MockChat("mock-generator"))

    shared = ROOT / "results" / "live"
    budget = BudgetGuard(shared / "openrouter_ledger.jsonl", cfg.max_budget_usd, cfg.budget_reserve_usd)
    generator = make_opencode_backend(cfg, cfg.generator_model, shared)
    judge = make_opencode_backend(cfg, cfg.judge_model, shared)
    full_generator = make_opencode_backend(cfg, cfg.generator_model, shared)
    if off:
        generator.extra_payload = dict(REASONING_OFF)
        judge.extra_payload = dict(REASONING_OFF)
    decision = OpenRouterDecisions(api_key=cfg.openrouter_api_key, url=cfg.decisions_url, model=cfg.decision_model,
                                   price_per_mtok=cfg.decision_price_per_mtok, budget=budget,
                                   timeout=cfg.timeout_s, max_retries=cfg.max_retries)
    # Same adapter, different model id and price. No fallback: if this id fails, the error is reported.
    gemini = OpenRouterDecisions(api_key=cfg.openrouter_api_key, url=cfg.decisions_url, model=cfg.gemini_decision_model,
                                 price_per_mtok=cfg.gemini_decision_price_per_mtok, budget=budget,
                                 timeout=cfg.timeout_s, max_retries=cfg.max_retries)
    logprob_chat = None
    if cfg.enable_logprob_judge:
        if not cfg.logprob_model or not cfg.logprob_api_key:
            notes.append("logprob judge enabled but its model or key is missing: baseline marked unavailable.")
        elif cfg.logprob_uses_openrouter_budget:
            logprob_chat = OpenAIChatBackend(name="openrouter-chat", base_url=cfg.logprob_base_url, api_key=cfg.logprob_api_key,
                                             model=cfg.logprob_model, timeout=cfg.timeout_s, max_retries=cfg.max_retries,
                                             price_in=cfg.logprob_price_in, price_out=cfg.logprob_price_out, budget=budget,
                                             extra_payload=openrouter_logprob_payload(cfg))
        else:
            logprob_chat = make_opencode_backend(cfg, cfg.logprob_model, shared)
    if not cfg.opencode_api_key:
        notes.append("OPENCODE_API_KEY is empty: generator and LLM judge calls will fail.")
    if not cfg.openrouter_api_key:
        notes.append("OPENROUTER_API_KEY is empty: decision-model calls will fail.")
    return Backends(True, generator, judge, decision, logprob_chat, budget, notes, gemini=gemini, full_generator=full_generator)


def openrouter_logprob_payload(cfg: Config) -> dict:
    """Extra chat-completions fields for the OpenRouter logprob judge.

    - require_parameters: route only to providers that honour logprobs/top_logprobs
      (the model page lists support per provider, not per model);
    - optional provider pin with fallbacks off, so every call is served by the same host;
    - reasoning off, because the judge reads the FIRST output token, which must be the answer.
    """
    provider = {"require_parameters": True}
    if cfg.logprob_provider:
        provider.update({"only": [cfg.logprob_provider], "allow_fallbacks": False})
    payload = {"provider": provider}
    if cfg.logprob_reasoning_effort:
        payload["reasoning"] = {"effort": cfg.logprob_reasoning_effort}
    return payload
