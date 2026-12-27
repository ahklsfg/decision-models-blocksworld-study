"""Cache/resume behaviour, leak checks, and an end-to-end offline run."""
import json

from src.config import load_config
from src.environments.dataset import generate
from src.experiments.action_selection import DecisionEvaluator, LLMEvaluator, LogprobEvaluator, run_selection
from src.experiments.analysis import analyze, calibration, paired_bootstrap
from src.experiments.candidate_generation import classify_candidates, legal_pool, run_candidates, run_direct
from src.experiments.closed_loop import SYSTEMS, run_closed_loop
from src.experiments.lookahead import build_lookahead, run_llm_lookahead
from src.providers.mock import MockChat, MockDecision
from src.schemas import ChatResult
from src.utils.caching import ErrorLog, Store, make_key
from src.utils.textparse import extract_answer_label, extract_json_object

TASKS = generate("dev", 12, 42)
CFG = load_config()


def test_store_resume_and_last_write_wins(tmp_path):
    s = Store(tmp_path / "x.jsonl")
    k = make_key("task", "model", "v1")
    assert k == make_key("task", "model", "v1") != make_key("task", "model", "v2")
    s.put(k, {"v": 1})
    s.put(k, {"v": 2})
    again = Store(tmp_path / "x.jsonl")
    assert again.has(k) and again.get(k)["v"] == 2 and len(again.all()) == 1


def test_finished_items_are_skipped_on_resume(tmp_path):
    chat = MockChat()
    run_candidates(TASKS, chat, CFG, Store(tmp_path / "c.jsonl"), ErrorLog(tmp_path / "e.jsonl"))
    first = chat.calls
    assert first == len(TASKS)
    pools = run_candidates(TASKS, chat, CFG, Store(tmp_path / "c.jsonl"), ErrorLog(tmp_path / "e.jsonl"))
    assert chat.calls == first and len(pools) == len(TASKS)       # nothing regenerated


class FlakyChat(MockChat):
    """Fails the first time it sees each prompt."""
    def __init__(self):
        super().__init__()
        self.seen = set()

    def complete(self, prompt, **kw):
        if prompt not in self.seen:
            self.seen.add(prompt)
            return ChatResult(provider="mock", model_requested=self.model, error="HTTP 503")
        return super().complete(prompt, **kw)


def test_api_errors_are_logged_not_cached(tmp_path):
    chat, errors = FlakyChat(), ErrorLog(tmp_path / "e.jsonl")
    pools = run_candidates(TASKS, chat, CFG, Store(tmp_path / "c.jsonl"), errors)
    assert pools == {} and errors.count == len(TASKS)
    assert Store(tmp_path / "c.jsonl").all() == []
    pools = run_candidates(TASKS, chat, CFG, Store(tmp_path / "c.jsonl"), errors)   # retry succeeds
    assert len(pools) == len(TASKS)


def test_invalid_candidates_are_counted_not_repaired():
    t = TASKS[0]
    legal = t["legal_actions"]
    valid, invalid, dup = classify_candidates(t, [legal[0], legal[0], "move Z onto Q", "jump", legal[1]])
    assert valid == [legal[0], legal[1]] and dup == 1
    assert [i["text"] for i in invalid] == ["move Z onto Q", "jump"]


def test_parsers_extract_but_do_not_guess():
    assert extract_json_object('Sure:\n```json\n{"candidates": ["move A to table"]}\n```') == {"candidates": ["move A to table"]}
    assert extract_json_object("no json here") is None
    assert extract_answer_label("thinking...\nANSWER: b", ["A", "B"]) == "B"
    assert extract_answer_label("ANSWER: Z", ["A", "B"]) is None
    assert extract_answer_label("probably the second one", ["A", "B"]) is None


def test_ground_truth_never_reaches_a_model(tmp_path):
    """No prompt or decision payload may contain regrets, distances or optimal-action hints."""
    class Spy(MockChat):
        prompts = []
        def complete(self, prompt, **kw):
            Spy.prompts.append(prompt)
            return super().complete(prompt, **kw)

    class SpyDecision(MockDecision):
        payloads = []
        def decide(self, state, question, options, context=None):
            SpyDecision.payloads.append(json.dumps([state, question, options]))
            return super().decide(state, question, options, context)

    chat, store, errors = Spy(), Store(tmp_path / "s.jsonl"), ErrorLog(tmp_path / "e.jsonl")
    pools = run_candidates(TASKS, chat, CFG, Store(tmp_path / "c.jsonl"), errors)
    run_direct(TASKS, chat, CFG, Store(tmp_path / "d.jsonl"), errors)
    la_llm = run_llm_lookahead(TASKS, pools, "llm", chat, CFG, Store(tmp_path / "l.jsonl"), errors)
    for la in (None, build_lookahead("exact", TASKS, pools, 1), build_lookahead("corrupt50", TASKS, pools, 1), la_llm):
        for ev in (LLMEvaluator(chat), LogprobEvaluator(chat), DecisionEvaluator(SpyDecision())):
            run_selection(TASKS, pools, la, ev, "llm", "x" if la else "none", store, errors)
    texts = Spy.prompts + SpyDecision.payloads
    assert len(texts) > 50
    for text in texts:
        low = text.lower()
        for word in ("regret", "optimal", "distance", "shortest", "corrupt", "oracle"):
            assert word not in low, f"leak: {word!r}"


def test_all_evaluators_see_identical_options_and_evidence(tmp_path):
    chat, store, errors = MockChat(), Store(tmp_path / "s.jsonl"), ErrorLog(tmp_path / "e.jsonl")
    pools = {t["task_id"]: legal_pool(t) for t in TASKS}
    la = build_lookahead("corrupt50", TASKS, pools, 1)
    for ev in (LLMEvaluator(chat), LogprobEvaluator(chat), DecisionEvaluator(MockDecision())):
        run_selection(TASKS, pools, la, ev, "legal", "corrupt50", store, errors)
    by_task = {}
    for r in store.all():
        by_task.setdefault(r["task_id"], []).append((json.dumps(r["options"]), json.dumps(r["corrupted_labels"])))
    assert all(len(v) == 3 and len(set(v)) == 1 for v in by_task.values())


def test_statistics_helpers():
    a = {f"t{i}": 1.0 for i in range(50)}
    b = {f"t{i}": 0.0 for i in range(50)}
    res = paired_bootstrap(a, b)
    assert res["diff"] == 1.0 and res["ci_low"] == 1.0 and res["n"] == 50
    assert paired_bootstrap({"t1": 1.0}, {"t2": 1.0}) is None
    # calibration reads the probability of the selected option (comparable across models),
    # not the provider's own "confidence" field, whose meaning differs between Jev and Gemini
    perfect = [{"probabilities": {"A": 1.0, "B": 0.0}, "selected_label": "A", "confidence": 0.3, "correct": True}] * 10
    assert calibration(perfect) == (0.0, 0.0)
    over = [{"probabilities": {"A": 1.0, "B": 0.0}, "selected_label": "A", "confidence": 0.3, "correct": False}] * 10
    assert calibration(over) == (1.0, 1.0)
    assert calibration([{"confidence": 1.0, "correct": True, "selected_label": "A", "probabilities": None}]) == (None, None)


def test_end_to_end_offline_run_and_analysis(tmp_path):
    chat, dm, errors = MockChat(), MockDecision(), ErrorLog(tmp_path / "errors.jsonl")
    pools = {"llm": run_candidates(TASKS, chat, CFG, Store(tmp_path / "candidates.jsonl"), errors),
             "legal": {t["task_id"]: legal_pool(t) for t in TASKS}}
    run_direct(TASKS, chat, CFG, Store(tmp_path / "direct.jsonl"), errors)
    sel = Store(tmp_path / "selections.jsonl")
    evaluators = [LLMEvaluator(chat), LogprobEvaluator(chat), DecisionEvaluator(dm)]
    for pool in ("llm", "legal"):
        for ev in evaluators:
            run_selection(TASKS, pools[pool], None, ev, pool, "none", sel, errors)
    for source in ("exact", "llm", "corrupt25", "corrupt50", "corrupt100"):
        la = (run_llm_lookahead(TASKS, pools["llm"], "llm", chat, CFG, Store(tmp_path / "lookahead_llm.jsonl"), errors)
              if source == "llm" else build_lookahead(source, TASKS, pools["llm"], CFG.seed))
        for ev in evaluators:
            run_selection(TASKS, pools["llm"], la, ev, "llm", source, sel, errors)
    run_closed_loop(TASKS[:3], SYSTEMS, chat, evaluators[0], evaluators[2], CFG, Store(tmp_path / "closed_loop.jsonl"), errors)

    tables = analyze(tmp_path, TASKS)
    assert errors.count == 0
    assert len(tables["selection"]) == (2 + 5) * 3            # 7 conditions x 3 evaluators
    assert {r["system"] for r in tables["closed_loop"]} == set(SYSTEMS)
    for row in tables["selection"]:
        assert 0 <= row["accuracy_all_tasks"] <= row["accuracy_eligible"] <= 1
        assert row["accuracy_eligible"] <= row["oracle_accuracy"] + 1e-9   # cannot beat the pool ceiling
    exact = [r for r in tables["selection"] if r["lookahead"] == "exact"]
    assert all(r["lookahead_all_correct_rate"] == 1.0 for r in exact)
    full = [r for r in tables["selection"] if r["lookahead"] == "corrupt100"]
    assert all(r["lookahead_all_correct_rate"] == 0.0 for r in full)
    assert (tmp_path / "summaries" / "selection.csv").exists() and tables["paired"]


# ---- diverse candidate condition, headroom and matched transitions (added 2026-11-14) ----

def test_diverse_candidates_are_a_separate_condition(tmp_path):
    from src.experiments.candidate_generation import CANDIDATE_FILES, CANDIDATE_VARIANTS, candidates_prompt
    chat, errors = MockChat(), ErrorLog(tmp_path / "e.jsonl")
    a = run_candidates(TASKS[:3], chat, CFG, Store(tmp_path / CANDIDATE_FILES["llm"]), errors)
    b = run_candidates(TASKS[:3], chat, CFG, Store(tmp_path / CANDIDATE_FILES["llm_diverse"]), errors, "llm_diverse")
    assert CANDIDATE_FILES["llm"] != CANDIDATE_FILES["llm_diverse"] and CANDIDATE_VARIANTS["llm"] != CANDIDATE_VARIANTS["llm_diverse"]
    t = TASKS[0]
    assert candidates_prompt(t, CFG) != candidates_prompt(t, CFG, "llm_diverse")
    assert a[t["task_id"]]["key"] != b[t["task_id"]]["key"]                 # never served from each other's cache
    assert a[t["task_id"]]["pool"] == "llm" and b[t["task_id"]]["pool"] == "llm_diverse"
    for word in ("regret", "optimal", "distance"):                          # no ground truth in the new prompt
        assert word not in candidates_prompt(t, CFG, "llm_diverse").lower()


def test_transition_and_headroom_tables():
    from src.experiments.analysis import headroom_summary, transition_summary

    def sel(task, la, correct, regret, action, p=None, **extra):
        return {"task_id": task, "pool": "legal", "evaluator": "jev", "lookahead": la, "correct": correct, "regret": regret,
                "selected_action": action, "p_optimal_total": p, "random_accuracy": 0.25, **extra}
    rows = [
        sel("t1", "none", False, 1, "x", 0.2), sel("t2", "none", True, 0, "y", 0.6),
        sel("t1", "exact", True, 0, "y", 0.9), sel("t2", "exact", True, 0, "y", 0.8),
        sel("t1", "swap", False, 2, "z", 0.1, evidence_points_to_optimal=False, followed_lookahead=True),
        sel("t2", "swap", True, 0, "y", 0.7, evidence_points_to_optimal=False, followed_lookahead=False),
    ]
    t = {(r["condition"], r["baseline"]): r for r in transition_summary(rows)}
    assert set(t) == {("exact", "none"), ("swap", "exact"), ("swap", "none")}   # corruption is also compared with no lookahead
    assert t[("exact", "none")]["suboptimal_to_optimal"] == 1 and t[("exact", "none")]["optimal_to_suboptimal"] == 0
    assert t[("exact", "none")]["mean_regret_change"] == -0.5 and t[("exact", "none")]["mean_p_optimal_change"] == 0.45
    s = t[("swap", "exact")]
    assert s["optimal_to_suboptimal"] == 1 and s["mean_regret_change"] == 1.0 and s["changed_action"] == 1
    assert s["n_points_away"] == 2 and s["followed_points_away"] == 1

    tasks = [{"task_id": "t1"}, {"task_id": "t2"}]
    pools = [{"task_id": "t1", "pool": "llm", "has_optimal": True, "options": [{"regret": 0}, {"regret": 1}]},
             {"task_id": "t2", "pool": "llm", "has_optimal": False, "options": [{"regret": 1}]}]
    direct = [{"task_id": "t1", "correct": True}, {"task_id": "t2", "correct": False}]
    picks = [{"task_id": "t1", "pool": "llm", "lookahead": "none", "evaluator": "llm", "correct": False, "random_accuracy": 0.5}]
    h = headroom_summary(tasks, pools, direct, picks)[0]
    assert h["pool_oracle_accuracy"] == 0.5 and h["generation_headroom"] == 0.5 and h["mixed_pool_rate"] == 0.5
    assert h["selection_accuracy_all_tasks"] == 0.0 and h["selection_headroom"] == 0.5 and h["direct_accuracy"] == 0.5


def test_four_way_transitions_and_evidence_classes():
    from src.experiments.analysis import TRANSITION_KINDS, evidence_class, transition_cases, transition_kind, transition_summary

    def pick(correct, action):
        return {"correct": correct, "selected_action": action}
    assert transition_kind(pick(False, "x"), pick(True, "y")) == "incorrect_to_correct"
    assert transition_kind(pick(True, "y"), pick(False, "x")) == "correct_to_incorrect"
    assert transition_kind(pick(False, "x"), pick(False, "z")) == "incorrect_to_other_incorrect"
    assert transition_kind(pick(True, "y"), pick(True, "w")) == "correct_to_other_optimal"
    assert transition_kind(pick(True, "y"), pick(True, "y")) == "correct_same"
    assert transition_kind(pick(False, "x"), pick(False, "x")) == "incorrect_same"

    options = [{"label": "A", "action": "good"}, {"label": "B", "action": "bad"}]
    regrets = {"good": 0, "bad": 2}
    rec = lambda **kw: {"lookahead": "corrupt50", "options": options, **kw}
    assert evidence_class({"lookahead": "none"}) == "none"
    assert evidence_class(rec(lookahead_all_correct=True, apparent_best_labels=["A"]), regrets) == "clean"
    # a wrong prediction that leaves the optimal move looking best does not count as misleading
    assert evidence_class(rec(lookahead_all_correct=False, apparent_best_labels=["A"]), regrets) == "irrelevant"
    # a suboptimal move looks at least as good as the best: misleading, even if an optimal move ties with it
    assert evidence_class(rec(lookahead_all_correct=False, apparent_best_labels=["A", "B"]), regrets) == "misleading"
    assert evidence_class(rec(lookahead_all_correct=False, apparent_best_labels=["B"]), regrets) == "misleading"

    def sel(task, la, correct, regret, action, **extra):
        return {"task_id": task, "pool": "legal", "evaluator": "jev", "lookahead": la, "correct": correct, "regret": regret,
                "selected_action": action, "p_optimal_total": None, "options": options, **extra}
    rows = [
        sel("t1", "exact", True, 0, "good", lookahead_all_correct=True, apparent_best_labels=["A"]),
        sel("t2", "exact", True, 0, "good", lookahead_all_correct=True, apparent_best_labels=["A"]),
        sel("t1", "corrupt50", False, 2, "bad", lookahead_all_correct=False, apparent_best_labels=["B"]),
        sel("t2", "corrupt50", True, 0, "good", lookahead_all_correct=False, apparent_best_labels=["A"]),
    ]
    tasks = [{"task_id": "t1", "regrets": regrets}, {"task_id": "t2", "regrets": regrets}]
    row = transition_summary(rows, tasks)[0]
    assert sum(row[k] for k in TRANSITION_KINDS) == row["n"] == 2          # every decision lands in exactly one kind
    assert row["correct_to_incorrect"] == 1 and row["correct_same"] == 1
    assert row["n_misleading"] == 1 and row["accuracy_misleading"] == 0.0 and row["regret_change_misleading"] == 2.0
    assert row["n_irrelevant"] == 1 and row["accuracy_irrelevant"] == 1.0 and row["regret_change_irrelevant"] == 0.0
    cases = {c["task_id"]: c for c in transition_cases(rows, tasks)}
    assert cases["t1"]["kind"] == "correct_to_incorrect" and cases["t1"]["evidence"] == "misleading"
    assert cases["t2"]["kind"] == "correct_same" and cases["t2"]["evidence"] == "irrelevant"


# ---- singleton pools and reasoning-off mode (added 2026-11-14) ----

def test_single_candidate_is_forced_without_any_api_call(tmp_path):
    from src.experiments.action_selection import FORCED_PROVIDER

    class Exploding:
        kind, model = "gemini", "would-be-rejected"
        def inference(self, *a, **k):
            raise AssertionError("no request may be built for a single-candidate pool")
        def select(self, *a, **k):
            raise AssertionError("no API call for a single-candidate pool")

    task = TASKS[0]
    best = task["optimal_actions"][0]
    worst = max(task["regrets"], key=task["regrets"].get)
    store, errors = Store(tmp_path / "s.jsonl"), ErrorLog(tmp_path / "e.jsonl")
    for name, action in (("one_good", best), ("one_bad", worst)):
        pool = {task["task_id"]: {"options": [{"label": "A", "action": action, "regret": task["regrets"][action]}]}}
        assert run_selection([task], pool, None, Exploding(), name, "none", store, errors) == 1
        assert run_selection([task], pool, None, Exploding(), name, "none", store, errors) == 0     # cached, not repeated
    recs = {r["pool"]: r for r in store.all()}
    assert errors.count == 0
    for r in recs.values():
        assert r["forced"] is True and r["provider"] == FORCED_PROVIDER and r["status"] == "ok" and not r["usage"]
    assert recs["one_good"]["correct"] is True
    assert recs["one_bad"]["correct"] is False and recs["one_bad"]["regret"] == task["regrets"][worst]   # forced, still scored honestly
    # a normal pool is not forced
    pool = {task["task_id"]: legal_pool(task)}
    run_selection([task], pool, None, DecisionEvaluator(MockDecision(), "jev"), "legal", "none", store, errors)
    assert [r for r in store.all() if r["pool"] == "legal"][0]["forced"] is False


def test_reasoning_off_changes_fingerprint_and_cache_key_only_when_requested():
    from src.experiments.common import REASONING_OFF, chat_inference, reasoning_setting
    from src.providers.base import OpenAIChatBackend
    on = OpenAIChatBackend(name="x", base_url="http://localhost/v1", api_key="k", model="m")
    off = OpenAIChatBackend(name="x", base_url="http://localhost/v1", api_key="k", model="m", extra_payload=REASONING_OFF)
    assert reasoning_setting(on) == "provider default (not sent)"          # old records keep their fingerprint
    assert reasoning_setting(off) == REASONING_OFF
    a, b = chat_inference(on, temperature=0.0, max_tokens=None), chat_inference(off, temperature=0.0, max_tokens=None)
    assert a != b and a["extra_payload"] == {} and b["extra_payload"] == REASONING_OFF
    sent = {}
    def fake_post(url, headers=None, json=None, timeout=None):
        sent.update(json)
        class R:
            status_code = 200
            text = ""
            def json(self):
                return {"model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}}
        return R()
    off.http_post = fake_post
    off.complete("hi", temperature=0.0, max_tokens=None, purpose="t")
    assert sent["thinking"] == {"type": "disabled"} and "max_tokens" not in sent
