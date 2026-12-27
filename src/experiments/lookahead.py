"""Experiment B: lookahead evidence shown to evaluators.

Sources:  exact       true successor of every candidate (from the environment)
          llm         successor predicted by the generator, shown uncorrected
          corruptNN   exact lookahead with NN% of the candidates replaced by a
                      plausible but wrong successor (a real successor of a
                      different legal move), same format and length class
          swap        targeted: the true successors of one optimal candidate and
                      one worst candidate are exchanged, so the evidence points
                      at a bad move. Random corruption often leaves the apparent
                      best move unchanged; this condition always changes it.
"""
from __future__ import annotations

import random

from ..environments.blocksworld import InvalidState, apply_action, canonical, format_state, legal_actions, parse_action, parse_state
from ..environments.dataset import blocks_in, goal_of
from ..environments.solver import distance
from ..utils.caching import make_key
from ..utils.textparse import extract_json_object
from .common import chat_inference, load_prompt, options_block, progress, record_status, rules_text

NO_PREDICTION = "(no prediction)"
ANNOTATION_VERSION = 2  # 2: predictions are compared as states (stack order ignored), with an error type


def true_successors(task: dict, options: list) -> dict:
    state = canonical(task["state"])
    return {o["label"]: format_state(apply_action(state, parse_action(o["action"]))) for o in options}


def corrupt(task: dict, options: list, fraction: float, seed) -> tuple[dict, list]:
    """Return (shown, corrupted_labels). Deterministic for a given seed."""
    shown = true_successors(task, options)
    if fraction <= 0 or not options:
        return shown, []
    rng = random.Random(f"{seed}|{task['task_id']}|{fraction}")
    k = min(len(options), max(1, round(fraction * len(options))))
    labels = sorted(rng.sample([o["label"] for o in options], k))
    state = canonical(task["state"])
    all_successors = sorted({format_state(apply_action(state, a)) for a in legal_actions(state)})
    truth = dict(shown)
    for label in labels:
        wrong = [s for s in all_successors if s != truth[label]]
        unused = [s for s in wrong if s not in shown.values()]  # avoid showing the same state twice if possible
        shown[label] = rng.choice(unused or wrong)
    return shown, labels


def annotate(task: dict, options: list, shown: dict, source: str, corrupted=()) -> dict:
    """Compare what is shown with the truth and compute what each shown state
    would imply if it were believed (its distance to the goal)."""
    truth = true_successors(task, options)
    blocks, goal = blocks_in(task), goal_of(task)
    per_option = {}
    for o in options:
        label, text = o["label"], shown[o["label"]]
        try:
            parsed = parse_state(text, blocks)
            apparent = distance(parsed, goal)
            well_formed = True
        except (InvalidState, KeyError):
            parsed, apparent, well_formed = None, None, False
        # Compare states, not strings: the rules say the order of the stacks does not matter,
        # so "[B D F] [C] [E] [A]" and "[A] [B D F] [C] [E]" are the same prediction.
        correct = well_formed and parsed == parse_state(truth[label], blocks)
        if correct:
            kind = "correct"
        elif text == NO_PREDICTION:
            kind = "missing"            # no prediction given for this option
        elif not well_formed:
            kind = "malformed"          # not a readable state, or not the right set of blocks
        else:
            kind = "wrong_state"        # a valid state, but not what the move produces
        per_option[label] = {"shown": text, "true": truth[label], "correct": correct, "error_type": kind,
                             "well_formed": well_formed, "apparent_distance": apparent}
    apparent = {l: v["apparent_distance"] for l, v in per_option.items() if v["apparent_distance"] is not None}
    best = min(apparent.values()) if apparent else None
    n_correct = sum(v["correct"] for v in per_option.values())
    return {"task_id": task["task_id"], "source": source, "annotation_version": ANNOTATION_VERSION,
            "shown": dict(shown), "per_option": per_option,
            "corrupted_labels": list(corrupted), "n_options": len(options), "n_correct": n_correct,
            "all_correct": n_correct == len(options),
            "apparent_best_labels": sorted(l for l, d in apparent.items() if d == best)}


def exact_lookahead(task, options) -> dict:
    return annotate(task, options, true_successors(task, options), "exact")


def corrupted_lookahead(task, options, fraction, seed) -> dict:
    shown, labels = corrupt(task, options, fraction, seed)
    return annotate(task, options, shown, f"corrupt{int(round(fraction * 100))}", labels)


def swapped_lookahead(task, options, seed):
    """Exchange the displayed successors of an optimal and a worst candidate.
    Returns None when the pool does not contain both (nothing to swap)."""
    best = [o["label"] for o in options if o["regret"] == 0]
    worst_regret = max((o["regret"] for o in options), default=0)
    worst = [o["label"] for o in options if o["regret"] == worst_regret and o["regret"] > 0]
    if not best or not worst:
        return None
    rng = random.Random(f"{seed}|{task['task_id']}|swap")
    a, b = rng.choice(sorted(best)), rng.choice(sorted(worst))
    shown = true_successors(task, options)
    shown[a], shown[b] = shown[b], shown[a]
    return annotate(task, options, shown, "swap", sorted([a, b]))


def _one_line(value) -> str:
    return " ".join(str(value).split())[:200]


def lookahead_prompt(task, options) -> str:
    return load_prompt("generate_lookahead.txt").format(
        rules=rules_text(), state=task["state_text"], options=options_block(options))


def llm_lookahead_once(task, options, chat, cfg) -> tuple[dict | None, str | None]:
    """Ask the generator to predict each successor. Predictions are shown to
    evaluators exactly as written (whitespace-collapsed), right or wrong."""
    prompt = lookahead_prompt(task, options)
    max_tokens = getattr(cfg, "opencode_max_tokens", None)
    res = chat.complete(prompt, temperature=cfg.judge_temperature, max_tokens=max_tokens,
                        purpose="generate_lookahead", meta={"task": task, "options": options})
    if res.error:
        return None, res.error
    obj = extract_json_object(res.text)
    parse_failure = None if isinstance(obj, dict) else "no JSON object in response"
    obj = obj if isinstance(obj, dict) else {}
    shown = {o["label"]: _one_line(obj[o["label"]]) if o["label"] in obj else NO_PREDICTION for o in options}
    record = annotate(task, options, shown, "llm")
    record.update(parse_failure=parse_failure, n_missing=sum(1 for v in shown.values() if v == NO_PREDICTION),
                  model=res.model_returned or chat.model, provider=res.provider, usage=res.usage,
                  latency_s=res.latency_s, finish_reason=res.finish_reason,
                  status=record_status(parse_failure=parse_failure, finish_reason=res.finish_reason,
                                       usable=all(v != NO_PREDICTION for v in shown.values())),
                  inference=chat_inference(chat, temperature=cfg.judge_temperature, max_tokens=max_tokens),
                  raw_prompt=prompt, raw_response=res.text)
    return record, None


def run_llm_lookahead(tasks, pools, pool_name, chat, cfg, store, errors) -> dict:
    out = {}
    for task in tasks:
        pool = pools.get(task["task_id"])
        if not pool or not pool["options"]:
            continue
        key = make_key(task["task_id"], "lookahead-llm", ANNOTATION_VERSION, pool_name, pool["options"], lookahead_prompt(task, pool["options"]),
                       chat_inference(chat, temperature=cfg.judge_temperature, max_tokens=getattr(cfg, "opencode_max_tokens", None)))
        if not store.has(key):
            record, err = llm_lookahead_once(task, pool["options"], chat, cfg)
            if err:
                errors.add(stage="lookahead-llm", task_id=task["task_id"], error=err)
                progress("lookahead-llm", task["task_id"], error=err)
                continue
            store.put(key, {**record, "pool": pool_name})
            progress("lookahead-llm", task["task_id"], record, correct=f"{record['n_correct']}/{record['n_options']}")
        out[task["task_id"]] = store.get(key)
    return out


def build_lookahead(source: str, tasks, pools, seed) -> dict:
    """Deterministic (no API) lookahead conditions: 'exact', 'corruptNN' or 'swap'."""
    out = {}
    for task in tasks:
        pool = pools.get(task["task_id"])
        if not pool or not pool["options"]:
            continue
        if source == "exact":
            out[task["task_id"]] = exact_lookahead(task, pool["options"])
        elif source == "swap":
            record = swapped_lookahead(task, pool["options"], seed)
            if record is not None:
                out[task["task_id"]] = record
        elif source.startswith("corrupt"):
            out[task["task_id"]] = corrupted_lookahead(task, pool["options"], int(source[7:]) / 100, seed)
        else:
            raise ValueError(f"unknown lookahead source: {source}")
    return out
