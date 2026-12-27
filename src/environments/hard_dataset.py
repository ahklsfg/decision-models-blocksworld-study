"""Harder development states (separate from the frozen dev and held-out sets).

Why: on the original 4-6 block states, unrestricted DeepSeek proposed only optimal
moves and answered optimally itself, so there was nothing for a selector to add.
These states are chosen by properties of the exact solution, never by any model's
answers, so the set is fixed before any model sees it.

Generation rules (all checked against the exact BFS distances):

  1. 7 blocks. One BFS from the goal covers all 37,633 states (about a second), so
     ground truth stays exact. 8 blocks (394,353 states per goal) is too slow to scan.
  2. A random goal is drawn; then ONE state is drawn from the states of that goal
     which satisfy the rules below. One state per goal keeps items independent.
  3. Optimal plan length >= MIN_LENGTH (long horizon).
  4. Between MIN_LEGAL and 12 legal moves (12 keeps single-letter labels A..L).
  5. At most MAX_OPTIMAL optimal moves and chance accuracy <= MAX_CHANCE (few right answers).
  6. At least one "trap" move: a legal "move X onto Y" where the goal also has X directly
     on Y, yet the move is NOT optimal (Y is not in its final place, so the apparent
     progress has to be undone later).
  7. Two categories, half the set each:
       "constructive": no "to table" move is optimal (clearing to the table, the safe
                       default, is wrong here; the right move stacks a block)
       "mixed":        no restriction on which kind of move is optimal
  8. States already in the original development or held-out files are excluded.

Seeds are "<base_seed>-devhard-<i>", so the set is reproducible.
"""
from __future__ import annotations

import random

from .blocksworld import TABLE, apply_action, canonical, format_action, format_state, legal_actions, random_state
from .dataset import BLOCK_NAMES, MAX_LEGAL_ACTIONS, bucket_of
from .solver import distance_map

N_BLOCKS = 7
MIN_LENGTH = 8
MIN_LEGAL = 6
MAX_OPTIMAL = 2
MAX_CHANCE = 0.25
CATEGORIES = ("constructive", "mixed")


def goal_supports(goal) -> dict:
    """block -> the block directly under it in the goal (TABLE for the bottom of a stack)."""
    below = {}
    for stack in canonical(goal):
        for i, block in enumerate(stack):
            below[block] = stack[i - 1] if i else TABLE
    return below


def describe(state, goal, dist) -> dict | None:
    """Exact features of one decision state, or None if it breaks rules 3-6."""
    d = dist[state]
    if d < MIN_LENGTH:
        return None
    actions = legal_actions(state)
    if not (MIN_LEGAL <= len(actions) <= MAX_LEGAL_ACTIONS):
        return None
    regrets = {a: 1 + dist[apply_action(state, a)] - d for a in actions}
    optimal = [a for a, r in regrets.items() if r == 0]
    if not optimal or len(optimal) > MAX_OPTIMAL or len(optimal) / len(actions) > MAX_CHANCE:
        return None
    below = goal_supports(goal)
    traps = [a for a, r in regrets.items() if r > 0 and a[1] != TABLE and below.get(a[0]) == a[1]]
    if not traps:
        return None
    table_optimal = [a for a in optimal if a[1] == TABLE]
    return {"d": d, "regrets": regrets, "optimal": optimal, "traps": traps, "n_table_optimal": len(table_optimal)}


def make_hard_task(seed: str, category: str):
    """Return a task dict for this seed and category, or None if the goal offers no suitable state."""
    rng = random.Random(seed)
    blocks = BLOCK_NAMES[:N_BLOCKS]
    goal = random_state(blocks, rng)
    dist = distance_map(goal)
    try:
        suitable = []
        for state in sorted(dist):          # sorted: the choice below does not depend on dict order
            info = describe(state, goal, dist)
            if info is None:
                continue
            if category == "constructive" and info["n_table_optimal"] > 0:
                continue
            suitable.append((state, info))
        if not suitable:
            return None
        state, info = rng.choice(suitable)
    finally:
        distance_map.cache_clear()          # a 7-block map is large; do not keep hundreds of them
    regrets = info["regrets"]
    return {
        "seed": seed,
        "n_blocks": N_BLOCKS,
        "state": [list(s) for s in state],
        "goal": [list(s) for s in canonical(goal)],
        "state_text": format_state(state),
        "goal_text": format_state(goal),
        "legal_actions": [format_action(a) for a in legal_actions(state)],
        "optimal_length": info["d"],
        "optimal_actions": [format_action(a) for a in info["optimal"]],
        "regrets": {format_action(a): r for a, r in regrets.items()},
        "difficulty": {
            "bucket": bucket_of(info["d"]),
            "category": category,
            "n_legal": len(regrets),
            "n_optimal": len(info["optimal"]),
            "random_accuracy": round(len(info["optimal"]) / len(regrets), 4),
            "trap_moves": [format_action(a) for a in info["traps"]],
            "n_table_moves_optimal": info["n_table_optimal"],
            "n_suitable_states_for_goal": None,  # filled by the caller for the record
        },
    }


def generate_hard(n_cases: int, base_seed: int, exclude=frozenset()) -> list:
    """n_cases tasks, alternating categories. Deterministic for a given base_seed."""
    tasks, seen, i = [], set(exclude), 0
    while len(tasks) < n_cases:
        i += 1
        if i > 5000:
            raise RuntimeError("could not fill the hard set; relax the rules")
        category = CATEGORIES[len(tasks) % len(CATEGORIES)]
        task = make_hard_task(f"{base_seed}-devhard-{i}", category)
        if task is None:
            continue
        key = (task["state_text"], task["goal_text"])
        if key in seen:
            continue
        seen.add(key)
        task["difficulty"].pop("n_suitable_states_for_goal")
        tasks.append({"task_id": f"devhard-{len(tasks) + 1:03d}", "split": "dev_hard", **task})
    return tasks
