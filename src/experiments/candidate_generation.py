"""Experiment A, part 1: candidate pools and the direct-generation baseline (A1)."""
from __future__ import annotations

import random

from ..environments.blocksworld import InvalidAction, canonical, format_action, parse_action, validate_action
from ..schemas import LABELS
from ..utils.caching import make_key
from ..utils.textparse import extract_json_object
from .common import chat_inference, load_prompt, progress, record_status, rules_text


def build_options(task: dict, actions: list, pool_name: str) -> list:
    """Shuffle reproducibly and attach labels. The same order is used by every
    evaluator. `regret` is ground truth for analysis and never enters a prompt."""
    order = list(actions)
    random.Random(f"{task['task_id']}|{pool_name}|order").shuffle(order)
    return [{"label": LABELS[i], "action": a, "regret": task["regrets"][a]} for i, a in enumerate(order)]


def pool_stats(options: list) -> dict:
    regrets = [o["regret"] for o in options]
    n_opt = sum(1 for r in regrets if r == 0)
    return {"n_valid": len(options), "has_optimal": 0 in regrets, "min_regret": min(regrets) if regrets else None,
            # a pool only leaves something to select if it holds both an optimal and a suboptimal move
            "n_optimal_in_pool": n_opt, "mixed": 0 < n_opt < len(regrets)}


def legal_pool(task: dict) -> dict:
    """Diagnostic pool: the complete legal action set from the environment."""
    options = build_options(task, task["legal_actions"], "legal")
    return {"task_id": task["task_id"], "pool": "legal", "options": options, **pool_stats(options),
            "n_generated": len(options), "n_invalid": 0, "n_duplicate": 0, "invalid": [], "parse_failure": None}


def classify_candidates(task: dict, texts: list):
    """Validate each generated action. Nothing is repaired or replaced."""
    state = canonical(task["state"])
    valid, invalid, n_dup = [], [], 0
    for text in texts:
        try:
            action = parse_action(text)
            validate_action(state, action)
        except InvalidAction as exc:
            invalid.append({"text": str(text)[:200], "reason": str(exc)})
            continue
        name = format_action(action)
        if name in valid:
            n_dup += 1
        else:
            valid.append(name)
    return valid, invalid, n_dup


# Candidate-generation conditions. "llm" is the original prompt ("up to k moves that could be
# good first steps"), which lets the generator pre-select. "llm_diverse" is a SEPARATE condition
# that asks for exactly k moves worth exploring and tells the generator not to choose. The two
# pools are stored in different files and are never mixed or compared as if they were the same.
CANDIDATE_VARIANTS = {"llm": "generate_candidates.txt", "llm_diverse": "generate_candidates_diverse.txt"}
CANDIDATE_FILES = {"llm": "candidates.jsonl", "llm_diverse": "candidates_diverse.jsonl"}


def candidates_prompt(task: dict, cfg, pool_name: str = "llm") -> str:
    return load_prompt(CANDIDATE_VARIANTS[pool_name]).format(
        rules=rules_text(), state=task["state_text"], goal=task["goal_text"], k=cfg.max_candidates)


def generate_pool_once(task: dict, chat, cfg, pool_name: str = "llm") -> tuple[dict | None, str | None]:
    """One generation call. Returns (pool_record, api_error)."""
    prompt = candidates_prompt(task, cfg, pool_name)
    max_tokens = getattr(cfg, "opencode_max_tokens", None)
    res = chat.complete(prompt, temperature=cfg.generator_temperature, max_tokens=max_tokens,
                        purpose="generate_candidates", meta={"task": task, "k": cfg.max_candidates})
    if res.error:
        return None, res.error
    obj = extract_json_object(res.text)
    texts = obj.get("candidates") if isinstance(obj, dict) else None
    parse_failure = None
    if not isinstance(texts, list):
        texts, parse_failure = [], "no JSON object with a 'candidates' list"
    n_over = max(0, len(texts) - cfg.max_candidates)
    texts = texts[: cfg.max_candidates]  # the prompt asked for at most k; extras are counted, not used
    valid, invalid, n_dup = classify_candidates(task, texts)
    options = build_options(task, valid, pool_name)
    return {"task_id": task["task_id"], "pool": pool_name, "options": options, **pool_stats(options),
            "n_generated": len(texts), "n_over_limit": n_over, "n_invalid": len(invalid), "n_duplicate": n_dup,
            "invalid": invalid, "parse_failure": parse_failure, "model": res.model_returned or chat.model,
            "provider": res.provider, "usage": res.usage, "latency_s": res.latency_s,
            "finish_reason": res.finish_reason,
            "status": record_status(parse_failure=parse_failure, finish_reason=res.finish_reason, usable=bool(valid)),
            "inference": chat_inference(chat, temperature=cfg.generator_temperature, max_tokens=max_tokens),
            "raw_prompt": prompt, "raw_response": res.text}, None


def run_candidates(tasks, chat, cfg, store, errors, pool_name: str = "llm") -> dict:
    pools = {}
    for task in tasks:
        key = make_key(task["task_id"], "candidates", candidates_prompt(task, cfg, pool_name), cfg.max_candidates,
                       chat_inference(chat, temperature=cfg.generator_temperature, max_tokens=getattr(cfg, "opencode_max_tokens", None)))
        if not store.has(key):
            record, err = generate_pool_once(task, chat, cfg, pool_name)
            if err:
                errors.add(stage="candidates", task_id=task["task_id"], error=err)
                progress("candidates", task["task_id"], error=err, pool=pool_name)
                continue
            store.put(key, record)
            progress("candidates", task["task_id"], record, pool=pool_name, valid=record["n_valid"], invalid=record["n_invalid"])
        pools[task["task_id"]] = store.get(key)
    return pools


def direct_prompt(task: dict) -> str:
    return load_prompt("direct_selection.txt").format(
        rules=rules_text(), state=task["state_text"], goal=task["goal_text"])


def direct_once(task: dict, chat, cfg) -> tuple[dict | None, str | None]:
    prompt = direct_prompt(task)
    max_tokens = getattr(cfg, "opencode_max_tokens", None)
    res = chat.complete(prompt, temperature=cfg.judge_temperature, max_tokens=max_tokens, purpose="direct", meta={"task": task})
    if res.error:
        return None, res.error
    obj = extract_json_object(res.text)
    text = obj.get("action") if isinstance(obj, dict) else None
    record = {"task_id": task["task_id"], "action": None, "valid": False, "invalid_reason": None, "regret": None,
              "correct": False, "model": res.model_returned or chat.model, "provider": res.provider,
              "usage": res.usage, "latency_s": res.latency_s, "finish_reason": res.finish_reason, "status": "failed",
              "inference": chat_inference(chat, temperature=cfg.judge_temperature, max_tokens=max_tokens),
              "raw_prompt": prompt, "raw_response": res.text}
    try:
        action = parse_action(text)
        validate_action(canonical(task["state"]), action)
    except InvalidAction as exc:
        record["invalid_reason"] = str(exc)
        return record, None
    name = format_action(action)
    record.update(action=name, valid=True, regret=task["regrets"][name], correct=task["regrets"][name] == 0,
                  status=record_status(finish_reason=res.finish_reason))
    return record, None


def run_direct(tasks, chat, cfg, store, errors) -> dict:
    out = {}
    for task in tasks:
        key = make_key(task["task_id"], "direct", direct_prompt(task),
                       chat_inference(chat, temperature=cfg.judge_temperature, max_tokens=getattr(cfg, "opencode_max_tokens", None)))
        if not store.has(key):
            record, err = direct_once(task, chat, cfg)
            if err:
                errors.add(stage="direct", task_id=task["task_id"], error=err)
                progress("direct", task["task_id"], error=err)
                continue
            store.put(key, record)
            progress("direct", task["task_id"], record, action=record["action"])
        out[task["task_id"]] = store.get(key)
    return out
