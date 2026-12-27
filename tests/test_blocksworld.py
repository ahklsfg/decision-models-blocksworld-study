import random

import pytest

from src.environments.blocksworld import (TABLE, InvalidAction, InvalidState, apply_action, canonical, format_action,
                                          format_state, is_goal, legal_actions, parse_action, parse_state,
                                          random_state, validate_action)

S = canonical([["A", "B"], ["C"]])  # B on A, C alone


def test_canonical_ignores_stack_order():
    assert canonical([["C"], ["A", "B"]]) == canonical([["A", "B"], ["C"]])
    assert canonical([["A", "B"]]) != canonical([["B", "A"]])  # order inside a stack matters


def test_canonical_rejects_duplicates():
    with pytest.raises(InvalidState):
        canonical([["A"], ["A"]])


def test_legal_actions_hand_checked():
    # B can go to the table or onto C; C can go onto B; C is alone so "C to table" is not legal
    assert set(legal_actions(S)) == {("B", TABLE), ("B", "C"), ("C", "B")}


@pytest.mark.parametrize("action, fragment", [
    (("A", TABLE), "not on top"),
    (("C", TABLE), "already alone"),
    (("B", "B"), "itself"),
    (("B", "A"), "not clear"),
    (("Z", TABLE), "does not exist"),
    (("B", "Z"), "does not exist"),
])
def test_illegal_actions_are_rejected_with_a_reason(action, fragment):
    with pytest.raises(InvalidAction) as exc:
        validate_action(S, action)
    assert fragment in str(exc.value)
    with pytest.raises(InvalidAction):
        apply_action(S, action)


def test_transitions():
    assert apply_action(S, ("B", TABLE)) == canonical([["A"], ["B"], ["C"]])
    assert apply_action(S, ("B", "C")) == canonical([["A"], ["C", "B"]])
    assert apply_action(S, ("C", "B")) == canonical([["A", "B", "C"]])
    assert S == canonical([["A", "B"], ["C"]])  # input not mutated


def test_every_move_is_reversible_in_one_move():
    rng = random.Random(1)
    for _ in range(50):
        s = random_state("ABCDE", rng)
        for a in legal_actions(s):
            n = apply_action(s, a)
            assert any(apply_action(n, b) == s for b in legal_actions(n))


def test_goal_check():
    assert is_goal([["C"], ["A", "B"]], S)
    assert not is_goal([["A"], ["B"], ["C"]], S)


def test_text_round_trips():
    assert format_state(S) == "[A B] [C]"
    assert parse_state("[C] [A B]") == S
    assert parse_state("[a, b] [c]") == S
    for a in legal_actions(S):
        assert parse_action(format_action(a)) == a
    assert parse_action("Move b onto c.") == ("B", "C")
    assert parse_action("move B to the table") == ("B", TABLE)


@pytest.mark.parametrize("bad", ["A B C", "[A B] and then [C]", "", "[A] [A]"])
def test_parse_state_is_strict(bad):
    with pytest.raises(InvalidState):
        parse_state(bad)


def test_parse_state_checks_block_set():
    with pytest.raises(InvalidState):
        parse_state("[A B]", expected_blocks="ABC")


@pytest.mark.parametrize("bad", ["put B on C", "move B", "B onto C", None])
def test_parse_action_rejects_other_formats(bad):
    with pytest.raises(InvalidAction):
        parse_action(bad)


def test_random_state_is_reproducible():
    assert random_state("ABCDE", random.Random(7)) == random_state("ABCDE", random.Random(7))
