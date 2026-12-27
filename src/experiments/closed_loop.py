"""Experiment C: minimal closed-loop planning (disabled by default).

C1  LLM picks each action directly
C2  LLM proposes candidates, LLM evaluates them in a separate call
C3  LLM proposes candidates, decision model selects
C4  LLM proposes candidates + predicted consequences, LLM evaluates
C5  LLM proposes candidates + predicted consequences, decision model selects

All systems share the environment, start states, goals and the step budget.
A failed or invalid step consumes one step and leaves the state unchanged.
"""
from __future__ import annotations

from ..environments.blocksworld import apply_action, canonical, format_action, format_state, legal_actions, parse_action
from ..environments.solver import action_regrets, distance
from ..utils.caching import make_key
from .candidate_generation import direct_once, generate_pool_once
from .common import PROMPT_VERSION
from .lookahead import llm_lookahead_once

SYSTEMS = ("C1", "C2", "C3", "C4", "C5")


class EpisodeAborted(RuntimeError):
    pass


def step_task(task, state, step) -> dict:
    """A task-shaped view of the current state (ground truth is for logging only)."""
    goal = canonical(task["goal"])
    regrets = action_regrets(state, goal)
    return {"task_id": f"{task['task_id']}-s{step}", "state": [list(s) for s in state], "goal": task["goal"],
            "state_text": format_state(state), "goal_text": task["goal_text"],
            "legal_actions": [format_action(a) for a in legal_actions(state)],
            "regrets": {format_action(a): r for a, r in regrets.items()}}


def choose(system, st, chat, llm_eval, dm_eval, cfg) -> tuple[str | None, dict]:
    """Return (action text or None, call log) for one step."""
    log = {"calls": 0}
    if system == "C1":
        rec, err = direct_once(st, chat, cfg)
        log["calls"] += 1
        if err:
            raise EpisodeAborted(err)
        return (rec["action"] if rec["valid"] else None), log
    pool, err = generate_pool_once(st, chat, cfg)
    log["calls"] += 1
    if err:
        raise EpisodeAborted(err)
    options = pool["options"]
    log["n_candidates"] = len(options)
    if not options:
        return None, log
    shown = None
    if system in ("C4", "C5"):
        la, err = llm_lookahead_once(st, options, chat, cfg)
        log["calls"] += 1
        if err:
            raise EpisodeAborted(err)
        shown, log["lookahead_all_correct"] = la["shown"], la["all_correct"]
    evaluator = dm_eval if system in ("C3", "C5") else llm_eval
    result = evaluator.select(st, options, shown)
    log["calls"] += 1
    if result.error:
        raise EpisodeAborted(result.error)
    chosen = next((o for o in options if o["label"] == result.selected), None)
    return (chosen["action"] if chosen else None), log


def run_episode(task, system, chat, llm_eval, dm_eval, cfg) -> dict:
    state, goal = canonical(task["state"]), canonical(task["goal"])
    max_steps = 2 * task["optimal_length"] + 4
    seen, steps, invalid, repeats, calls = {state}, [], 0, 0, 0
    for step in range(max_steps):
        if state == goal:
            break
        st = step_task(task, state, step)
        action, log = choose(system, st, chat, llm_eval, dm_eval, cfg)
        calls += log["calls"]
        entry = {"step": step, "state": st["state_text"], "action": action, **log}
        if action is None:
            invalid += 1
            entry["regret"] = None
        else:
            entry["regret"] = st["regrets"][action]
            state = apply_action(state, parse_action(action))
            if state in seen:
                repeats += 1
            seen.add(state)
        steps.append(entry)
    success = state == goal
    moves = sum(1 for s in steps if s["action"] is not None)
    return {"task_id": task["task_id"], "system": system, "success": success, "steps_used": len(steps),
            "moves": moves, "optimal_length": task["optimal_length"],
            "excess_moves": (moves - task["optimal_length"]) if success else None,
            "invalid_steps": invalid, "repeated_states": repeats, "hit_step_limit": not success,
            "inference_calls": calls, "remaining_distance": distance(state, goal), "trajectory": steps}


def run_closed_loop(tasks, systems, chat, llm_eval, dm_eval, cfg, store, errors) -> int:
    new = 0
    for task in tasks:
        for system in systems:
            key = make_key(task["task_id"], "closed-loop", system, chat.model, getattr(dm_eval, "model", None), PROMPT_VERSION)
            if store.has(key):
                continue
            try:
                record = run_episode(task, system, chat, llm_eval, dm_eval, cfg)
            except EpisodeAborted as exc:
                errors.add(stage="closed-loop", task_id=task["task_id"], system=system, error=str(exc))
                continue
            store.put(key, record)
            new += 1
    return new
