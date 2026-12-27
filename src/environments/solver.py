"""Exact shortest-path solver (BFS). Ground truth only: never shown to models.

Every Blocksworld move can be undone in one move, so the state graph is
undirected and one BFS from the goal gives the exact distance from every
state to that goal. tests/test_solver.py checks this against an independent
forward BFS and against hand-derived examples.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache

from .blocksworld import Action, State, apply_action, canonical, legal_actions


@lru_cache(maxsize=256)
def distance_map(goal: State) -> dict[State, int]:
    goal = canonical(goal)
    dist = {goal: 0}
    queue = deque([goal])
    while queue:
        s = queue.popleft()
        for a in legal_actions(s):
            n = apply_action(s, a)
            if n not in dist:
                dist[n] = dist[s] + 1
                queue.append(n)
    return dist


def distance(state: State, goal: State) -> int:
    return distance_map(canonical(goal))[canonical(state)]


def action_regrets(state: State, goal: State) -> dict[Action, int]:
    """regret(s, a) = 1 + d(next, goal) - d(s, goal). Zero means optimal."""
    d = distance(state, goal)
    return {a: 1 + distance(apply_action(state, a), goal) - d for a in legal_actions(state)}


def optimal_actions(state: State, goal: State) -> list[Action]:
    return [a for a, r in action_regrets(state, goal).items() if r == 0]


def shortest_path(state: State, goal: State) -> list[Action]:
    path = []
    s = canonical(state)
    while distance(s, goal) > 0:
        a = optimal_actions(s, goal)[0]
        path.append(a)
        s = apply_action(s, a)
    return path
