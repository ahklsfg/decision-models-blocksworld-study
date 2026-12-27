"""Reproducible dataset of single decision states.

One state per planning instance, so evaluation items are independent and a
plain (non-clustered) paired bootstrap over tasks is valid.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .blocksworld import blocks_of, canonical, format_action, format_state, legal_actions, random_state
from .solver import action_regrets, distance

BLOCK_NAMES = "ABCDEFGH"
# share of tasks per difficulty bucket (by optimal solution length)
BUCKETS = {"easy": (2, 3, 0.3), "medium": (4, 5, 0.4), "hard": (6, 99, 0.3)}
MAX_LEGAL_ACTIONS = 12  # keeps the full-legal-set diagnostic within labels A..L


def bucket_of(d: int) -> str:
    for name, (lo, hi, _) in BUCKETS.items():
        if lo <= d <= hi:
            return name
    return "trivial"


def make_task(seed: str, sizes=(4, 5, 6)):
    """Return a task dict, or None if the sampled state is unsuitable."""
    rng = random.Random(seed)
    blocks = BLOCK_NAMES[: rng.choice(list(sizes))]
    state, goal = random_state(blocks, rng), random_state(blocks, rng)
    d = distance(state, goal)
    regrets = action_regrets(state, goal)
    values = set(regrets.values())
    # need a real choice: at least one optimal and one suboptimal legal action
    if d < 2 or 0 not in values or len(values) < 2 or len(regrets) > MAX_LEGAL_ACTIONS:
        return None
    n_opt = sum(1 for r in regrets.values() if r == 0)
    return {
        "seed": seed,
        "n_blocks": len(blocks),
        "state": [list(s) for s in state],
        "goal": [list(s) for s in goal],
        "state_text": format_state(state),
        "goal_text": format_state(goal),
        "legal_actions": [format_action(a) for a in legal_actions(state)],
        "optimal_length": d,
        "optimal_actions": [format_action(a) for a, r in regrets.items() if r == 0],
        "regrets": {format_action(a): r for a, r in regrets.items()},
        "difficulty": {
            "bucket": bucket_of(d),
            "n_legal": len(regrets),
            "n_optimal": n_opt,
            "random_accuracy": round(n_opt / len(regrets), 4),
        },
    }


def generate(split: str, n_cases: int, base_seed: int, exclude=frozenset(), sizes=(4, 5, 6)):
    """Generate n_cases tasks with the bucket mix above. Deterministic."""
    quota = {b: round(n_cases * share) for b, (_, _, share) in BUCKETS.items()}
    quota["medium"] += n_cases - sum(quota.values())
    tasks, seen, i = [], set(exclude), 0
    while len(tasks) < n_cases:
        i += 1
        if i > 200_000:
            raise RuntimeError("could not fill the dataset; relax the constraints")
        task = make_task(f"{base_seed}-{split}-{i}", sizes)
        if task is None:
            continue
        key = (task["state_text"], task["goal_text"])
        b = task["difficulty"]["bucket"]
        if key in seen or quota.get(b, 0) <= 0:
            continue
        seen.add(key)
        quota[b] -= 1
        task = {"task_id": f"{split}-{len(tasks) + 1:03d}", "split": split, **task}
        tasks.append(task)
    return tasks


def task_key(task) -> tuple[str, str]:
    return (task["state_text"], task["goal_text"])


def save_jsonl(tasks, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, sort_keys=True) + "\n")


def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def state_of(task):
    return canonical(task["state"])


def goal_of(task):
    return canonical(task["goal"])


def blocks_in(task):
    return blocks_of(state_of(task))
