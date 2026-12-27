"""Solver checks that do not rely on the solver's own assumptions:
hand-derived distances, plus an independent forward BFS written here with
its own move generator (lists of lists, no shared code with the environment)."""
import random
from collections import deque

from src.environments.blocksworld import TABLE, canonical, random_state
from src.environments.solver import action_regrets, distance, optimal_actions, shortest_path
from src.environments.blocksworld import apply_action


def c(*stacks):
    return canonical([list(s) for s in stacks])


# ---- hand-derived examples (reasoning in comments) ----

def test_spec_example_distance_3():
    # [A B] [C] -> [B A C]: B must leave A (1), A must go onto B (2), C onto A (3).
    # Each of the three blocks has to move at least once, so 3 is also a lower bound.
    assert distance(c("AB", "C"), c("BAC")) == 3


def test_spec_example_regrets():
    r = action_regrets(c("AB", "C"), c("BAC"))
    assert r[("B", TABLE)] == 0   # the only optimal first move
    assert r[("B", "C")] == 1     # B must move again later: 1 + 3 - 3
    assert r[("C", "B")] == 2     # must be undone: 1 + 4 - 3
    assert optimal_actions(c("AB", "C"), c("BAC")) == [("B", TABLE)]


def test_build_tower_distance_2():
    # [A] [B] [C] -> [A B C]: B onto A, C onto B.
    assert distance(c("A", "B", "C"), c("ABC")) == 2
    assert optimal_actions(c("A", "B", "C"), c("ABC")) == [("B", "A")]


def test_swap_two_blocks_distance_2():
    assert distance(c("AB"), c("BA")) == 2


def test_reverse_three_tower_distance_4():
    # [A B C] -> [C B A]: C to table, B onto C, A onto B = 3 moves.
    # Lower bound: B and A must each move once and C must leave B = 3.
    assert distance(c("ABC"), c("CBA")) == 3


def test_multiple_equally_optimal_actions():
    # two independent sub-goals: either can go first
    assert set(optimal_actions(c("A", "B", "C", "D"), c("AB", "CD"))) == {("B", "A"), ("D", "C")}
    assert distance(c("A", "B", "C", "D"), c("AB", "CD")) == 2


def test_goal_state_distance_zero():
    assert distance(c("AB", "C"), c("C", "AB")) == 0


# ---- independent brute force ----

def _moves(stacks):
    """Independent successor generator on sorted tuples."""
    out = []
    for i, s in enumerate(stacks):
        top = s[-1]
        rest = [list(x) for j, x in enumerate(stacks) if j != i]
        base = list(s[:-1])
        if base:  # to table
            out.append(tuple(sorted(tuple(x) for x in rest + [base, [top]])))
        for j in range(len(rest)):
            new = [list(x) for x in rest]
            new[j].append(top)
            if base:
                new.append(base)
            out.append(tuple(sorted(tuple(x) for x in new)))
    return out


def _forward_bfs(start, goal):
    seen, queue = {start: 0}, deque([start])
    while queue:
        s = queue.popleft()
        if s == goal:
            return seen[s]
        for n in _moves(s):
            if n not in seen:
                seen[n] = seen[s] + 1
                queue.append(n)
    raise AssertionError("goal unreachable")


def test_matches_independent_forward_bfs():
    rng = random.Random(123)
    for _ in range(60):
        blocks = "ABCDEF"[: rng.choice([3, 4, 5])]
        s, g = random_state(blocks, rng), random_state(blocks, rng)
        assert distance(s, g) == _forward_bfs(s, g)


def test_regret_definition_and_bounds():
    rng = random.Random(5)
    for _ in range(40):
        s, g = random_state("ABCDE", rng), random_state("ABCDE", rng)
        if s == g:
            continue
        regrets = action_regrets(s, g)
        assert min(regrets.values()) == 0             # some action is always optimal
        assert all(0 <= r <= 2 for r in regrets.values())  # moves are reversible, so regret is at most 2
        for a, r in regrets.items():
            assert r == 1 + distance(apply_action(s, a), g) - distance(s, g)


def test_shortest_path_reaches_goal_in_optimal_length():
    s, g = c("ABC", "DE"), c("EDCBA")
    path = shortest_path(s, g)
    assert len(path) == distance(s, g)
    for a in path:
        s = apply_action(s, a)
    assert s == g
