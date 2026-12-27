"""Shared prompt building. Every evaluator receives the same evidence text."""
from __future__ import annotations

from ..config import ROOT

PROMPT_VERSION = "v1"  # bump when any file in prompts/ changes; it is part of every cache key
QUESTION = "Which candidate is the best next move for reaching the goal state in the fewest total moves?"
LOOKAHEAD_PREFIX = "predicted resulting state: "


def backend_fingerprint(backend) -> dict:
    """Identity of a backend for cache keys (falls back to name/model for simple test doubles)."""
    if hasattr(backend, "fingerprint"):
        return backend.fingerprint()
    return {"provider": getattr(backend, "name", ""), "model": getattr(backend, "model", "")}


REASONING_OFF = {"thinking": {"type": "disabled"}}  # verified on OpenCode Go 2026-11-14: 0 reasoning tokens


def reasoning_setting(chat):
    """The reasoning fields this backend sends, or a fixed text when it sends none (unchanged for old records)."""
    extra = getattr(chat, "extra_payload", None) or {}
    if "reasoning" in extra:
        return extra["reasoning"]
    switch = {k: extra[k] for k in ("thinking", "reasoning_effort") if k in extra}
    return switch or "provider default (not sent)"


def chat_inference(chat, *, temperature, max_tokens, logprobs=False) -> dict:
    """Inference settings of one chat call. Stored on the record and hashed into its cache key,
    so a change to any of them (including removing the token limit) never reuses old answers."""
    return {**backend_fingerprint(chat), "temperature": temperature,
            "max_tokens": max_tokens if max_tokens is not None else "provider default (not sent)",
            "reasoning": reasoning_setting(chat),
            "logprobs": bool(logprobs), "prompt_version": PROMPT_VERSION}


def record_status(*, parse_failure=None, finish_reason=None, usable=True) -> str:
    """"ok" = a usable model output; "failed" = kept as an experimental record, not a result to build on."""
    return "ok" if (usable and not parse_failure and finish_reason != "length") else "failed"


def progress(stage: str, task_id: str, record=None, error=None, **info) -> None:
    """One timestamped line per finished request, flushed at once so a long run is visible live."""
    import time
    parts = [time.strftime("%H:%M:%S"), f"{stage:<13}", task_id] + [f"{k}={v}" for k, v in info.items()]
    if error:
        parts.append(f"API ERROR (will be retried on rerun): {str(error)[:120]}")
    elif record is not None:
        usage = record.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        parts.append(f"status={record.get('status')}")
        if record.get("latency_s") is not None:
            parts.append(f"{record['latency_s']:.1f}s")
        if reasoning:
            parts.append(f"reasoning_tokens={reasoning}")
        if record.get("finish_reason") == "length":
            parts.append("TRUNCATED")
        if record.get("parse_failure"):
            parts.append(f"parse_failure={record['parse_failure']}")
    print("  " + " ".join(str(p) for p in parts), flush=True)


def load_prompt(name: str) -> str:
    return (ROOT / "prompts" / name).read_text(encoding="utf-8").strip()


def rules_text() -> str:
    return load_prompt("rules.txt")


def option_description(option: dict, shown: dict | None) -> str:
    """Text for one option: the action, plus the displayed lookahead if any."""
    text = option["action"]
    if shown is not None:
        text += f" | {LOOKAHEAD_PREFIX}{shown[option['label']]}"
    return text


def options_block(options: list, shown: dict | None = None) -> str:
    return "\n".join(f"{o['label']}. {option_description(o, shown)}" for o in options)


def state_block(task: dict) -> str:
    """Context given to decision models as `state` (same facts as the LLM prompt)."""
    return f"{rules_text()}\n\nCurrent state: {task['state_text']}\nGoal state: {task['goal_text']}"
