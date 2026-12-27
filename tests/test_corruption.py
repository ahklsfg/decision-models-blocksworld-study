from src.environments.blocksworld import parse_state
from src.environments.dataset import blocks_in, generate
from src.experiments.candidate_generation import legal_pool
from src.experiments.common import options_block
from src.experiments.lookahead import annotate, corrupt, corrupted_lookahead, exact_lookahead, swapped_lookahead, true_successors

TASKS = generate("dev", 15, 42)


def test_exact_lookahead_is_all_correct():
    for t in TASKS:
        la = exact_lookahead(t, legal_pool(t)["options"])
        assert la["all_correct"] and la["corrupted_labels"] == []
        # with true successors, the evidence points exactly at the optimal actions
        best = {o["label"] for o in legal_pool(t)["options"] if o["regret"] == 0}
        assert set(la["apparent_best_labels"]) == best


def test_zero_corruption_equals_exact():
    for t in TASKS:
        opts = legal_pool(t)["options"]
        assert corrupt(t, opts, 0.0, 1) == (true_successors(t, opts), [])


def test_corruption_is_deterministic_and_seeded():
    t = TASKS[0]
    opts = legal_pool(t)["options"]
    assert corrupt(t, opts, 0.5, 7) == corrupt(t, opts, 0.5, 7)
    assert any(corrupt(x, legal_pool(x)["options"], 0.5, 7) != corrupt(x, legal_pool(x)["options"], 0.5, 8) for x in TASKS)


def test_corrupted_entries_are_wrong_plausible_and_recorded():
    for t in TASKS:
        opts = legal_pool(t)["options"]
        truth = true_successors(t, opts)
        for frac in (0.25, 0.5, 1.0):
            shown, labels = corrupt(t, opts, frac, 3)
            assert len(labels) == min(len(opts), max(1, round(frac * len(opts))))
            for o in opts:
                label = o["label"]
                parse_state(shown[label], blocks_in(t))            # still a well-formed state with the same blocks
                if label in labels:
                    assert shown[label] != truth[label]            # really wrong
                else:
                    assert shown[label] == truth[label]            # untouched
            la = corrupted_lookahead(t, opts, frac, 3)
            assert la["corrupted_labels"] == labels
            assert la["n_correct"] == len(opts) - len(labels)
            assert all(v["well_formed"] for v in la["per_option"].values())


def test_full_corruption_marks_every_option():
    t = TASKS[1]
    opts = legal_pool(t)["options"]
    assert corrupted_lookahead(t, opts, 1.0, 3)["n_correct"] == 0


def test_corruption_does_not_change_prompt_shape():
    # same number of lines and the same prefix on every option, so format does not reveal corruption
    t = TASKS[2]
    opts = legal_pool(t)["options"]
    clean = options_block(opts, true_successors(t, opts)).splitlines()
    dirty = options_block(opts, corrupt(t, opts, 0.5, 3)[0]).splitlines()
    assert len(clean) == len(dirty)
    assert [l.split("|")[0] for l in clean] == [l.split("|")[0] for l in dirty]


def test_malformed_prediction_is_marked_not_repaired():
    t = TASKS[0]
    opts = legal_pool(t)["options"]
    shown = true_successors(t, opts)
    shown[opts[0]["label"]] = "B is now on the table"
    la = annotate(t, opts, shown, "llm")
    first = la["per_option"][opts[0]["label"]]
    assert first["shown"] == "B is now on the table"
    assert not first["correct"] and not first["well_formed"] and first["apparent_distance"] is None


def test_swap_always_points_the_evidence_at_a_non_optimal_move():
    for t in TASKS:
        opts = legal_pool(t)["options"]          # legal pools always hold an optimal and a suboptimal move
        la = swapped_lookahead(t, opts, 9)
        assert la == swapped_lookahead(t, opts, 9) and len(la["corrupted_labels"]) == 2
        regret = {o["label"]: o["regret"] for o in opts}
        a, b = la["corrupted_labels"]
        assert {regret[a] == 0, regret[b] == 0} == {True, False}
        # the set of displayed states is unchanged: only their assignment moved
        assert sorted(la["shown"].values()) == sorted(true_successors(t, opts).values())
        misled = next(l for l in (a, b) if regret[l] > 0)
        assert misled in la["apparent_best_labels"]


def test_swap_is_skipped_when_pool_has_no_contrast():
    t = TASKS[0]
    only_best = [o for o in legal_pool(t)["options"] if o["regret"] == 0]
    assert swapped_lookahead(t, only_best, 9) is None


def test_llm_prediction_with_stacks_in_another_order_is_correct():
    """Regression (2026-11-13): '[B D F] [C] [E] [A]' was scored wrong against '[A] [B D F] [C] [E]'."""
    import json
    from src.config import ROOT
    from src.experiments.candidate_generation import legal_pool
    from src.experiments.lookahead import NO_PREDICTION, annotate, true_successors
    task = json.loads(open(ROOT / "data" / "development.jsonl", encoding="utf-8").readline())
    options = legal_pool(task)["options"]
    truth = true_successors(task, options)
    first, second, third = options[0]["label"], options[1]["label"], options[2]["label"]
    shown = dict(truth)
    shown[first] = " ".join(reversed(truth[first].replace("] [", "]|[").split("|")))   # same state, stacks reversed
    shown[second] = NO_PREDICTION
    shown[third] = "[Z]"
    rec = annotate(task, options, shown, "llm")
    assert shown[first] != truth[first] or truth[first].count("[") == 1
    assert rec["per_option"][first]["correct"] and rec["per_option"][first]["error_type"] == "correct"
    assert rec["per_option"][second]["error_type"] == "missing" and not rec["per_option"][second]["correct"]
    assert rec["per_option"][third]["error_type"] == "malformed"
    assert rec["n_correct"] == len(options) - 2
    wrong = dict(truth)
    wrong[first] = truth[second]
    if truth[first] != truth[second]:
        assert annotate(task, options, wrong, "llm")["per_option"][first]["error_type"] == "wrong_state"
