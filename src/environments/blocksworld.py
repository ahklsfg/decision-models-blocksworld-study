"""Deterministic Blocksworld.

A state is a tuple of stacks; each stack is a tuple of block names written
bottom -> top. The canonical form sorts the stacks, so the order of
independent stacks on the table never changes state identity.

An action is (block, destination) where destination is another block's name
or the constant TABLE.
"""
from __future__ import annotations

import random
import re

State = tuple[tuple[str, ...], ...]
Action = tuple[str, str]
TABLE = "table"


class InvalidAction(ValueError):
    """Raised when an action is not legal in a state, or cannot be parsed."""


class InvalidState(ValueError):
    """Raised when text or data does not describe a well-formed state."""


# ---------------------------------------------------------------- states

def canonical(stacks) -> State:
    cleaned = tuple(tuple(str(b) for b in s) for s in stacks if len(s) > 0)
    blocks = [b for s in cleaned for b in s]
    if len(blocks) != len(set(blocks)):
        raise InvalidState("a block appears more than once")
    return tuple(sorted(cleaned))


def blocks_of(state: State) -> frozenset[str]:
    return frozenset(b for s in state for b in s)


def is_goal(state: State, goal: State) -> bool:
    return canonical(state) == canonical(goal)


def format_state(state: State) -> str:
    """Compact text form used in every prompt, e.g. '[A B] [C]'."""
    return " ".join("[" + " ".join(s) + "]" for s in canonical(state))


def describe_state(state: State) -> str:
    """Longer human-readable form."""
    lines = []
    for i, s in enumerate(canonical(state), start=1):
        lines.append(f"Stack {i} (bottom to top): {', '.join(s)}")
    return "\n".join(lines)


_STACK_RE = re.compile(r"\[([^\[\]]*)\]")


def parse_state(text: str, expected_blocks=None) -> State:
    """Parse '[A B] [C]'. Strict: anything outside brackets is an error."""
    if not isinstance(text, str):
        raise InvalidState("state is not text")
    leftover = _STACK_RE.sub("", text)
    if leftover.strip(" ,;\n\t"):
        raise InvalidState(f"unexpected text outside brackets: {leftover.strip()!r}")
    stacks = []
    for inner in _STACK_RE.findall(text):
        names = [t.upper() for t in re.split(r"[\s,]+", inner.strip()) if t]
        if names:
            stacks.append(tuple(names))
    if not stacks:
        raise InvalidState("no stacks found")
    state = canonical(stacks)
    if expected_blocks is not None and blocks_of(state) != frozenset(expected_blocks):
        raise InvalidState("state does not contain exactly the expected blocks")
    return state


def random_state(blocks, rng: random.Random) -> State:
    order = list(blocks)
    rng.shuffle(order)
    stacks: list[list[str]] = []
    for b in order:
        slot = rng.randrange(len(stacks) + 1)
        if slot == len(stacks):
            stacks.append([b])
        else:
            stacks[slot].append(b)
    return canonical(stacks)


# --------------------------------------------------------------- actions

def format_action(action: Action) -> str:
    block, dest = action
    return f"move {block} to table" if dest == TABLE else f"move {block} onto {dest}"


_ONTO_RE = re.compile(r"^\s*move\s+(\w+)\s+(?:onto|on\s+top\s+of|on)\s+(\w+)\s*\.?\s*$", re.I)
_TABLE_RE = re.compile(r"^\s*move\s+(\w+)\s+(?:to|onto|on)\s+(?:the\s+)?table\s*\.?\s*$", re.I)


def parse_action(text: str) -> Action:
    if not isinstance(text, str):
        raise InvalidAction("action is not text")
    m = _TABLE_RE.match(text)
    if m:
        return (m.group(1).upper(), TABLE)
    m = _ONTO_RE.match(text)
    if m:
        return (m.group(1).upper(), m.group(2).upper())
    raise InvalidAction(f"cannot parse action: {text!r}")


def legal_actions(state: State) -> list[Action]:
    state = canonical(state)
    acts: list[Action] = []
    for i, s in enumerate(state):
        top = s[-1]
        if len(s) > 1:  # a block alone on the table may not go "to table"
            acts.append((top, TABLE))
        for j, t in enumerate(state):
            if i != j:
                acts.append((top, t[-1]))
    return sorted(acts)


def validate_action(state: State, action: Action) -> None:
    """Raise InvalidAction with an explicit reason if the action is illegal."""
    state = canonical(state)
    block, dest = action
    blocks = blocks_of(state)
    tops = {s[-1]: s for s in state}
    if block not in blocks:
        raise InvalidAction(f"block {block} does not exist")
    if block not in tops:
        raise InvalidAction(f"block {block} is not on top of its stack")
    if dest == TABLE:
        if len(tops[block]) == 1:
            raise InvalidAction(f"block {block} is already alone on the table")
        return
    if dest == block:
        raise InvalidAction("a block cannot be placed on itself")
    if dest not in blocks:
        raise InvalidAction(f"block {dest} does not exist")
    if dest not in tops:
        raise InvalidAction(f"block {dest} is not clear")


def apply_action(state: State, action: Action) -> State:
    state = canonical(state)
    validate_action(state, action)
    block, dest = action
    stacks = [list(s) for s in state]
    for s in stacks:
        if s[-1] == block:
            s.pop()
            break
    if dest == TABLE:
        stacks.append([block])
    else:
        for s in stacks:
            if s and s[-1] == dest:
                s.append(block)
                break
    return canonical(stacks)
