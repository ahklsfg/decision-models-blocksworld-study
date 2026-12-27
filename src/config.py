"""Configuration from .env. Secrets are read here and never logged."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # python-dotenv missing: fall back to real environment variables
    pass


def _s(name, default=""):
    return os.environ.get(name, default).strip()


def _f(name, default):
    v = _s(name)
    return float(v) if v else float(default)


def _i(name, default):
    v = _s(name)
    return int(v) if v else int(default)


def _b(name, default=False):
    v = _s(name).lower()
    return default if not v else v in ("1", "true", "yes", "on")


@dataclass
class Config:
    # OpenCode Go (generative models)
    opencode_api_key: str
    opencode_base_url: str
    generator_model: str
    judge_model: str
    # OpenRouter (decision models)
    openrouter_api_key: str
    decisions_url: str
    decision_model: str
    decision_price_per_mtok: float
    secondary_decision_model: str
    # optional logprob judge on an OpenAI-compatible endpoint
    logprob_base_url: str
    logprob_api_key: str
    logprob_model: str
    logprob_price_in: float
    logprob_price_out: float
    logprob_uses_openrouter_budget: bool
    # experiment
    seed: int
    development_cases: int
    evaluation_cases: int
    max_candidates: int
    generator_temperature: float
    judge_temperature: float
    max_budget_usd: float
    budget_reserve_usd: float
    timeout_s: int
    max_retries: int
    enable_logprob_judge: bool
    enable_closed_loop: bool
    enable_live_api_calls: bool
    # second decision model on the same Decisions API (evaluator kind "gemini")
    gemini_decision_model: str = "google/gemini-decision-1"
    gemini_decision_price_per_mtok: float = 0.10
    # OpenRouter logprob judge: optional provider pin and reasoning switch
    logprob_provider: str = ""
    logprob_reasoning_effort: str = "none"
    # OpenCode Go chat calls (generator, direct, lookahead, LLM evaluator): None = send no
    # max_tokens at all, so the model reasons and answers within the provider's own limits
    opencode_max_tokens: Optional[int] = None
    opencode_timeout_s: int = 600


def load_config() -> Config:
    lp_source = _s("LOGPROB_BACKEND", "opencode").lower()  # "opencode" or "openrouter"
    if lp_source == "openrouter":
        lp_url, lp_key, lp_model = _s("OPENROUTER_CHAT_BASE_URL", "https://openrouter.ai/api/v1"), _s("OPENROUTER_API_KEY"), _s("OPENROUTER_LOGPROB_MODEL")
    else:
        lp_url, lp_key, lp_model = _s("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/openai/v1"), _s("OPENCODE_API_KEY"), _s("OPENCODE_JUDGE_MODEL", "deepseek-v4.1-flash")
    return Config(
        opencode_api_key=_s("OPENCODE_API_KEY"),
        opencode_base_url=_s("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/openai/v1"),
        generator_model=_s("OPENCODE_GENERATOR_MODEL", "deepseek-v4.1-flash"),
        judge_model=_s("OPENCODE_JUDGE_MODEL", "deepseek-v4.1-flash"),
        openrouter_api_key=_s("OPENROUTER_API_KEY"),
        decisions_url=_s("OPENROUTER_DECISIONS_URL", "https://openrouter.ai/api/alpha/decisions"),
        decision_model=_s("OPENROUTER_DECISION_MODEL", "typesafe/jev-1.14"),
        decision_price_per_mtok=_f("OPENROUTER_DECISION_PRICE_PER_MTOK", 0.042),
        secondary_decision_model=_s("OPENROUTER_SECONDARY_DECISION_MODEL"),
        logprob_base_url=lp_url,
        logprob_api_key=lp_key,
        logprob_model=lp_model,
        logprob_price_in=_f("LOGPROB_PRICE_IN_PER_MTOK", 0),
        logprob_price_out=_f("LOGPROB_PRICE_OUT_PER_MTOK", 0),
        logprob_uses_openrouter_budget=(lp_source == "openrouter"),
        seed=_i("EXPERIMENT_SEED", 42),
        development_cases=_i("DEVELOPMENT_CASES", 20),
        evaluation_cases=_i("EVALUATION_CASES", 100),
        max_candidates=_i("MAX_CANDIDATES", 4),
        generator_temperature=_f("GENERATOR_TEMPERATURE", 0.7),
        judge_temperature=_f("JUDGE_TEMPERATURE", 0.0),
        max_budget_usd=_f("MAX_OPENROUTER_BUDGET_USD", 1.0),
        budget_reserve_usd=_f("OPENROUTER_BUDGET_RESERVE_USD", 0.10),
        timeout_s=_i("REQUEST_TIMEOUT_SECONDS", 90),
        max_retries=_i("MAX_RETRIES", 1),
        enable_logprob_judge=_b("ENABLE_LOGPROB_JUDGE"),
        enable_closed_loop=_b("ENABLE_CLOSED_LOOP"),
        enable_live_api_calls=_b("ENABLE_LIVE_API_CALLS"),
        gemini_decision_model=_s("OPENROUTER_GEMINI_DECISION_MODEL", "google/gemini-decision-1"),
        gemini_decision_price_per_mtok=_f("OPENROUTER_GEMINI_DECISION_PRICE_PER_MTOK", 0.10),
        logprob_provider=_s("OPENROUTER_LOGPROB_PROVIDER"),
        logprob_reasoning_effort=_s("OPENROUTER_LOGPROB_REASONING_EFFORT", "none"),
        opencode_max_tokens=(_i("OPENCODE_MAX_TOKENS", 0) or None),
        opencode_timeout_s=_i("OPENCODE_TIMEOUT_SECONDS", 600),
    )
