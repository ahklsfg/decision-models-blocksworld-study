"""Evaluators (A2-A4 and all of experiment B) and the selection runner.

Every evaluator receives the same task, the same labelled options in the same
order, and the same displayed lookahead text.
"""
from __future__ import annotations

from ..providers.logprob_judge import LogprobJudge
from ..providers.openrouter_decisions import model_mismatch
from ..schemas import DecisionResult
from ..utils.caching import make_key
from ..utils.textparse import extract_answer_label
from .common import (PROMPT_VERSION, QUESTION, backend_fingerprint, chat_inference, load_prompt, option_description,
                     options_block, progress, record_status, rules_text, state_block)


FORCED_PROVIDER = "controller (forced: single candidate, no API call)"


def _prompt(template: str, task, options, shown) -> str:
    return load_prompt(template).format(rules=rules_text(), state=task["state_text"], goal=task["goal_text"],
                                        options=options_block(options, shown), question=QUESTION)


class LLMEvaluator:
    """Conventional evaluator: an LLM that may reason, then answers 'ANSWER: X'."""
    kind = "llm"

    def __init__(self, chat, temperature=0.0, max_tokens=None):
        """max_tokens=None: no limit is sent, so the model reasons at its full provider-defined capacity."""
        self.chat, self.model = chat, chat.model
        self.temperature, self.max_tokens = temperature, max_tokens

    def inference(self, task, options, shown=None) -> dict:
        return {**chat_inference(self.chat, temperature=self.temperature, max_tokens=self.max_tokens),
                "prompt": _prompt("evaluate_actions.txt", task, options, shown)}

    def select(self, task, options, shown=None) -> DecisionResult:
        labels = [o["label"] for o in options]
        prompt = _prompt("evaluate_actions.txt", task, options, shown)
        res = self.chat.complete(prompt, temperature=self.temperature, max_tokens=self.max_tokens,
                                 purpose="evaluate", meta={"task": task, "labels": labels})
        out = DecisionResult(provider=res.provider, model_requested=self.model, model_returned=res.model_returned,
                             usage=res.usage, cost_estimated=res.cost_estimated, cost_actual=res.cost_actual,
                             latency_s=res.latency_s, raw_prompt=prompt, raw_response=res.text, error=res.error,
                             finish_reason=res.finish_reason)
        if not res.error:
            out.selected = extract_answer_label(res.text, labels)
            if out.selected is None:
                out.parse_failure = "no valid 'ANSWER: <letter>' line"
                if res.finish_reason == "length":
                    out.parse_failure += " (truncated: finish_reason=length)"
        return out


class LogprobEvaluator:
    """Constrained single-token judge; probabilities come from token logprobs."""
    kind = "logprob"

    def __init__(self, chat, temperature=0.0):
        self.judge, self.model = LogprobJudge(chat, temperature), chat.model
        self.chat, self.temperature = chat, temperature

    def inference(self, task, options, shown=None) -> dict:
        # one output token by design: this judge is the constrained, non-reasoning baseline
        return {**chat_inference(self.chat, temperature=self.temperature, max_tokens=1, logprobs=True), "top_logprobs": 20,
                "prompt": _prompt("evaluate_actions_label.txt", task, options, shown)}

    def select(self, task, options, shown=None) -> DecisionResult:
        labels = [o["label"] for o in options]
        prompt = _prompt("evaluate_actions_label.txt", task, options, shown)
        return self.judge.decide_prompt(prompt, labels, meta={"task": task, "labels": labels})


class DecisionEvaluator:
    """One-pass decision model (Jev, Decider, Snap, ...) behind DecisionModel.decide."""

    def __init__(self, decision_model, kind="jev"):
        self.dm, self.model, self.kind = decision_model, decision_model.model, kind

    def inference(self, task, options, shown=None) -> dict:
        return {**backend_fingerprint(self.dm), "prompt_version": PROMPT_VERSION, "state": state_block(task), "question": QUESTION,
                "criteria": {o["label"]: option_description(o, shown) for o in options}}

    def select(self, task, options, shown=None) -> DecisionResult:
        criteria = {o["label"]: option_description(o, shown) for o in options}
        return self.dm.decide(state_block(task), QUESTION, criteria, context={"purpose": "select"})


def selection_record(task, pool_name, lookahead_name, evaluator, options, lookahead, result: DecisionResult) -> dict:
    by_label = {o["label"]: o for o in options}
    chosen = by_label.get(result.selected)
    regrets = [o["regret"] for o in options]
    record = {
        "task_id": task["task_id"], "split": task.get("split"), "pool": pool_name, "lookahead": lookahead_name,
        "evaluator": evaluator.kind, "model": evaluator.model, "model_returned": result.model_returned,
        "provider": result.provider, "prompt_version": PROMPT_VERSION,
        "model_mismatch": model_mismatch(evaluator.model, result.model_returned) if evaluator.kind not in ("llm", "logprob") else False,
        "options": [{"label": o["label"], "action": o["action"]} for o in options],
        "selected_label": result.selected, "selected_action": chosen["action"] if chosen else None,
        "regret": chosen["regret"] if chosen else None, "correct": bool(chosen and chosen["regret"] == 0),
        "parse_failure": result.parse_failure, "finish_reason": result.finish_reason,
        "status": record_status(parse_failure=result.parse_failure, usable=chosen is not None),
        # provider fields, kept exactly as returned ("confidence" means different things per model)
        "probabilities": result.probabilities, "confidence": result.confidence, "allowed_mass": result.allowed_mass,
        # comparable across evaluators: probability on the selected option, and total on all globally optimal options
        "p_selected": (result.probabilities or {}).get(result.selected) if result.selected else None,
        "p_optimal_total": (sum(p for l, p in result.probabilities.items() if l in by_label and by_label[l]["regret"] == 0)
                            if result.probabilities else None),
        "best_in_pool": bool(chosen and chosen["regret"] == min(regrets)),
        "n_options": len(options), "pool_has_optimal": 0 in regrets, "pool_min_regret": min(regrets),
        "random_accuracy": sum(1 for r in regrets if r == 0) / len(regrets),
        "random_regret": sum(regrets) / len(regrets),
        "usage": result.usage, "cost_estimated": result.cost_estimated, "cost_actual": result.cost_actual,
        "latency_s": result.latency_s, "raw_prompt": result.raw_prompt, "raw_response": result.raw_response,
    }
    if lookahead is not None:
        record.update({
            "lookahead_all_correct": lookahead["all_correct"], "lookahead_n_correct": lookahead["n_correct"],
            "corrupted_labels": lookahead["corrupted_labels"], "apparent_best_labels": lookahead["apparent_best_labels"],
            # did the evaluator pick what the displayed evidence points to?
            "followed_lookahead": (result.selected in lookahead["apparent_best_labels"]) if result.selected else None,
            # does the displayed evidence point to a truly optimal action?
            "evidence_points_to_optimal": any(by_label[l]["regret"] == 0 for l in lookahead["apparent_best_labels"]),
        })
    return record


def run_selection(tasks, pools, lookaheads, evaluator, pool_name, lookahead_name, store, errors) -> int:
    """Run one (pool, lookahead, evaluator) condition. Returns number of new records.
    `lookaheads` is None for the no-lookahead condition, else {task_id: lookahead record}."""
    new = 0
    for task in tasks:
        pool = pools.get(task["task_id"])
        if not pool or not pool["options"]:
            continue  # empty pool: counted as a failure in the analysis, nothing to select from
        lookahead = None
        if lookaheads is not None:
            lookahead = lookaheads.get(task["task_id"])
            if lookahead is None:
                continue
        shown = lookahead["shown"] if lookahead else None
        forced = len(pool["options"]) == 1
        if forced:
            # one candidate: the controller takes it. No request is sent, for any evaluator, so this is
            # recorded as a forced selection and never counted as evidence of what an evaluator can do.
            key = make_key(task["task_id"], "select-forced", pool_name, pool["options"], lookahead_name, evaluator.kind)
            if store.has(key):
                continue
            result = DecisionResult(selected=pool["options"][0]["label"], provider=FORCED_PROVIDER,
                                    model_requested=evaluator.model)
        else:
            # the key covers the exact prompt/payload, model, provider and every inference setting
            key = make_key(task["task_id"], "select", pool_name, pool["options"], lookahead_name, shown,
                           evaluator.kind, evaluator.inference(task, pool["options"], shown))
            if store.has(key):
                continue
            result = evaluator.select(task, pool["options"], shown)
        if result.error:  # transport/API failure: logged, not cached, retried on the next run
            errors.add(stage="select", task_id=task["task_id"], pool=pool_name, lookahead=lookahead_name,
                       evaluator=evaluator.kind, error=result.error)
            progress("select", task["task_id"], error=result.error, pool=pool_name, lookahead=lookahead_name, evaluator=evaluator.kind)
            continue
        record = selection_record(task, pool_name, lookahead_name, evaluator, pool["options"], lookahead, result)
        record["forced"] = forced
        if forced:
            record["inference"] = {"forced": True, "reason": "single candidate; no API call"}
        else:
            inference = dict(evaluator.inference(task, pool["options"], shown))
            for big in ("prompt", "state", "criteria"):   # already stored as raw_prompt
                inference.pop(big, None)
            record["inference"] = inference
        store.put(key, record)
        progress("select", task["task_id"], record, pool=pool_name, lookahead=lookahead_name, evaluator=evaluator.kind,
                 selected=record["selected_label"])
        new += 1
    return new
