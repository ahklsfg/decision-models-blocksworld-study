"""Offline stand-ins used for dry runs and tests. They cost nothing and are
deliberately imperfect so that every code path (invalid actions, wrong
lookahead, parse failures) is exercised. Their outputs mean nothing
scientifically and are stored under results/dryrun/, never mixed with live data.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

from ..environments.blocksworld import apply_action, canonical, format_state, legal_actions, format_action, parse_action
from ..schemas import ChatResult, DecisionResult


def _rng(*parts) -> random.Random:
    return random.Random(hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest())


class MockChat:
    def __init__(self, model="mock-llm"):
        self.name, self.model = "mock", model
        self.calls = 0

    def fingerprint(self) -> dict:
        return {"provider": self.name, "model": self.model}

    def complete(self, prompt, *, temperature, max_tokens, purpose, meta=None, logprobs=False) -> ChatResult:
        self.calls += 1
        meta = meta or {}
        rng = _rng(purpose, prompt)
        res = ChatResult(provider=self.name, model_requested=self.model, model_returned=self.model,
                         usage={"prompt_tokens": len(prompt) // 4, "completion_tokens": 20}, latency_s=0.0)
        task = meta.get("task")
        if purpose == "generate_candidates":
            acts = [format_action(a) for a in legal_actions(canonical(task["state"]))]
            picks = rng.sample(acts, min(len(acts), meta.get("k", 4)))
            if rng.random() < 0.15:
                picks.append("move Z onto Q")       # illegal
            if rng.random() < 0.15 and picks:
                picks.append(picks[0])               # duplicate
            res.text = "```json\n" + json.dumps({"candidates": picks}) + "\n```"
        elif purpose == "direct":
            acts = [format_action(a) for a in legal_actions(canonical(task["state"]))]
            res.text = json.dumps({"action": rng.choice(acts) if rng.random() > 0.1 else "move Z to table"})
        elif purpose == "generate_lookahead":
            state = canonical(task["state"])
            others = [format_state(apply_action(state, a)) for a in legal_actions(state)]
            pred = {}
            for opt in meta["options"]:
                true = format_state(apply_action(state, parse_action(opt["action"])))
                pred[opt["label"]] = true if rng.random() > 0.25 else rng.choice(others)
            res.text = json.dumps(pred)
        elif purpose == "evaluate":
            res.text = f"Some reasoning.\nANSWER: {rng.choice(meta['labels'])}"
        elif purpose == "logprob":
            labels = meta["labels"]
            weights = [rng.random() + 0.05 for _ in labels]
            total = sum(weights) / 0.9  # leave 10% of the mass on other tokens
            res.top_logprobs = [{"token": l, "logprob": math.log(w / total)} for l, w in zip(labels, weights)]
            res.text = max(zip(weights, labels))[1]
        else:
            res.text = "ok"
        return res


class MockDecision:
    def __init__(self, model="mock-decision"):
        self.name, self.model = "mock", model

    def decide(self, state, question, options, context=None) -> DecisionResult:
        # the default mock keeps its original seed; other mock models answer independently
        rng = _rng(state, question, sorted(options)) if self.model == "mock-decision" else _rng(self.model, state, question, sorted(options))
        labels = list(options)
        weights = [rng.random() + 0.05 for _ in labels]
        total = sum(weights)
        probs = {l: w / total for l, w in zip(labels, weights)}
        best = max(labels, key=lambda k: probs[k])
        return DecisionResult(selected=best, probabilities=probs, confidence=probs[best], provider=self.name,
                              model_requested=self.model, model_returned=self.model,
                              usage={"input_tokens": len(state) // 4, "output_tokens": 0, "cost": 0.0},
                              cost_estimated=0.0, cost_actual=0.0, raw_prompt={"state": state, "options": options})
