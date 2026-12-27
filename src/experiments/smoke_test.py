"""Tiny API checks: one generation call, one decision call, one logprob probe."""
from __future__ import annotations

import math

from ..providers.logprob_judge import LogprobJudge
from ..providers.openrouter_decisions import model_mismatch

SMOKE_STATE = "Current state: [A B] [C]\nGoal state: [B A C]"
SMOKE_QUESTION = "Which candidate is the best next move for reaching the goal state in the fewest total moves?"
SMOKE_OPTIONS = {"A": "move B to table", "B": "move C onto B"}


def smoke_chat(chat) -> dict:
    res = chat.complete('Reply with only this JSON: {"ok": true}', temperature=0.0, max_tokens=20, purpose="smoke")
    return {"backend": chat.name, "model_requested": chat.model, "model_returned": res.model_returned,
            "text": res.text[:120], "usage": res.usage, "cost_actual": res.cost_actual,
            "latency_s": res.latency_s, "error": res.error}


def smoke_decision(dm) -> dict:
    res = dm.decide(SMOKE_STATE, SMOKE_QUESTION, SMOKE_OPTIONS, context={"purpose": "smoke"})
    return {"backend": dm.name, "model_requested": dm.model, "model_returned": res.model_returned,
            "model_mismatch": model_mismatch(dm.model, res.model_returned), "provider": res.provider,
            "selected": res.selected, "probabilities": res.probabilities, "confidence": res.confidence,
            "usage": res.usage, "cost_estimated": res.cost_estimated, "cost_actual": res.cost_actual,
            "latency_s": res.latency_s, "error": res.error, "parse_failure": res.parse_failure,
            "probability_sum": round(sum(res.probabilities.values()), 6) if res.probabilities else None,
            "raw_response": res.raw_response}  # full body, so model-specific fields are kept


def probe_logprobs(chat) -> dict:
    """Does this backend return usable first-token logprobs for single-letter labels?"""
    prompt = f"{SMOKE_STATE}\n\nCandidate next moves:\nA. move B to table\nB. move C onto B\n\nQuestion: {SMOKE_QUESTION}\n\nReply with only the letter of the best candidate."
    res = LogprobJudge(chat).decide_prompt(prompt, ["A", "B"], meta={"labels": ["A", "B"]})
    available = res.error is None and res.parse_failure is None and res.probabilities is not None
    first = {}
    try:  # what the backend actually returned for the first output token
        choice = res.raw_response["choices"][0]
        first = {"text": choice["message"].get("content"), "finish_reason": choice.get("finish_reason"),
                 "top_tokens": [{"token": t["token"], "p": round(math.exp(t["logprob"]), 4)}
                                for t in choice["logprobs"]["content"][0]["top_logprobs"][:8]]}
    except (KeyError, IndexError, TypeError):
        pass
    return {"backend": chat.name, "model": chat.model, "model_returned": res.model_returned, "provider": res.provider,
            "available": available, "selected": res.selected, "probabilities": res.probabilities,
            "allowed_mass": res.allowed_mass, "first_token": first,
            # the unparsed first choice, so a different logprob shape is visible instead of looking "unavailable"
            "raw_choice": ((res.raw_response or {}).get("choices") or [None])[0] if isinstance(res.raw_response, dict) else None,
            "usage": res.usage,
            "cost_estimated": res.cost_estimated, "cost_actual": res.cost_actual, "latency_s": res.latency_s,
            "error": res.error, "parse_failure": res.parse_failure}


def logprob_capability(chat, shared_dir, attempts=3) -> tuple:
    """Decide whether the logprob backend can be used. Returns (status, detail):

    "available"    a probe returned usable logprobs (now, or earlier for this exact backend:
                   the confirmation is saved in <shared_dir>/logprob_capability.json and reused)
    "unsupported"  the backend answered, and the answer shows logprobs are not provided
                   (an HTTP error status, or a normal reply without logprobs)
    "undetermined" only transport failures (TLS, connection, timeout) after a bounded number
                   of probes: nothing was learned, so this is NOT treated as unsupported
    """
    import json
    from pathlib import Path

    from ..providers.base import is_transport_error
    from .common import backend_fingerprint

    path = Path(shared_dir) / "logprob_capability.json"
    ident = json.dumps(backend_fingerprint(chat), sort_keys=True)
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if known.get(ident, {}).get("available"):
        return "available", f"confirmed earlier ({known[ident]['time']}, served by {known[ident]['provider']})"
    detail = ""
    for _ in range(max(1, attempts)):
        probe = probe_logprobs(chat)
        if probe["available"]:
            import time
            known[ident] = {"available": True, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "provider": probe.get("provider"),
                            "model_returned": probe.get("model_returned"), "allowed_mass": probe.get("allowed_mass")}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(known, indent=2), encoding="utf-8")
            return "available", f"probe ok, served by {probe.get('provider')}"
        detail = probe["error"] or probe["parse_failure"] or "no usable logprobs"
        if not is_transport_error(probe["error"]):
            return "unsupported", detail      # the backend answered: a confirmed capability result
    return "undetermined", detail
