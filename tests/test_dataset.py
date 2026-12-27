from src.config import ROOT
from src.environments.blocksworld import canonical, format_action, legal_actions
from src.environments.dataset import MAX_LEGAL_ACTIONS, generate, load_jsonl, task_key
from src.environments.solver import action_regrets, distance


def test_generation_is_reproducible():
    assert generate("dev", 10, 42) == generate("dev", 10, 42)
    assert generate("dev", 10, 42) != generate("dev", 10, 43)


def test_tasks_offer_a_real_choice_and_are_consistent():
    tasks = generate("dev", 30, 42)
    assert len({t["task_id"] for t in tasks}) == 30
    assert len({task_key(t) for t in tasks}) == 30
    for t in tasks:
        state, goal = canonical(t["state"]), canonical(t["goal"])
        regrets = {format_action(a): r for a, r in action_regrets(state, goal).items()}
        assert t["regrets"] == regrets
        assert t["optimal_length"] == distance(state, goal) >= 2
        assert sorted(t["legal_actions"]) == sorted(format_action(a) for a in legal_actions(state))
        assert t["optimal_actions"] and all(regrets[a] == 0 for a in t["optimal_actions"])
        assert any(r > 0 for r in regrets.values())       # not every action is equally good
        assert len(regrets) <= MAX_LEGAL_ACTIONS
        assert 0 < t["difficulty"]["random_accuracy"] < 1


def test_difficulty_is_varied():
    buckets = {t["difficulty"]["bucket"] for t in generate("eval", 40, 42)}
    assert buckets == {"easy", "medium", "hard"}


def test_splits_do_not_overlap():
    dev = generate("dev", 20, 42)
    ev = generate("eval", 60, 42, exclude={task_key(t) for t in dev})
    assert not ({task_key(t) for t in dev} & {task_key(t) for t in ev})


def test_committed_data_files_match_the_generator():
    dev_path, eval_path = ROOT / "data" / "development.jsonl", ROOT / "data" / "evaluation.jsonl"
    if not (dev_path.exists() and eval_path.exists()):
        return
    dev, ev = load_jsonl(dev_path), load_jsonl(eval_path)
    assert dev == generate("dev", len(dev), 42)
    assert ev == generate("eval", len(ev), 42, exclude={task_key(t) for t in dev})


# ---- harder development set (added 2026-11-14) ----

def test_hard_set_follows_its_documented_rules_and_exact_ground_truth():
    import json
    from src.config import ROOT
    from src.environments.blocksworld import TABLE, canonical, format_action, legal_actions
    from src.environments.hard_dataset import MAX_CHANCE, MAX_OPTIMAL, MIN_LEGAL, MIN_LENGTH, N_BLOCKS, goal_supports
    from src.environments.solver import action_regrets, distance, distance_map
    path = ROOT / "data" / "development_hard.jsonl"
    tasks = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    others = set()
    for name in ("development.jsonl", "evaluation.jsonl"):
        others |= {(t["state_text"], t["goal_text"]) for t in map(json.loads, open(ROOT / "data" / name, encoding="utf-8"))}
    assert 10 <= len(tasks) <= 15 and len({t["task_id"] for t in tasks}) == len(tasks)
    assert len({t["goal_text"] for t in tasks}) == len(tasks)            # one state per goal: independent items
    for t in tasks:
        state, goal = canonical(t["state"]), canonical(t["goal"])
        regrets = {format_action(a): r for a, r in action_regrets(state, goal).items()}
        assert t["split"] == "dev_hard" and t["n_blocks"] == N_BLOCKS
        assert regrets == t["regrets"] and distance(state, goal) == t["optimal_length"] >= MIN_LENGTH
        assert sorted(t["legal_actions"]) == sorted(format_action(a) for a in legal_actions(state))
        optimal = sorted(a for a, r in regrets.items() if r == 0)
        assert optimal == sorted(t["optimal_actions"]) and 1 <= len(optimal) <= MAX_OPTIMAL
        assert MIN_LEGAL <= len(regrets) <= 12 and len(optimal) / len(regrets) <= MAX_CHANCE
        below = goal_supports(goal)
        for trap in t["difficulty"]["trap_moves"]:                       # looks like progress, is not optimal
            _, x, _, y = trap.split()
            assert below[x] == y and regrets[trap] > 0
        assert t["difficulty"]["trap_moves"]
        if t["difficulty"]["category"] == "constructive":
            assert not any(a.endswith("to table") for a in optimal)
        assert (t["state_text"], t["goal_text"]) not in others           # not a dev or held-out state
        distance_map.cache_clear()


def test_hard_generation_is_reproducible():
    from src.environments.hard_dataset import make_hard_task
    from src.environments.solver import distance_map
    a = make_hard_task("42-devhard-1", "constructive")
    b = make_hard_task("42-devhard-1", "constructive")
    distance_map.cache_clear()
    assert a == b
