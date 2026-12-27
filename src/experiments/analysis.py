"""Summaries, paired bootstrap intervals, calibration, and plots.

Standard library only (matplotlib is optional and used just for plots).
Everything here is descriptive: a pilot of ~100 states is exploratory.
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from ..utils.caching import Store


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def paired_bootstrap(a: dict, b: dict, n_boot=5000, seed=0):
    """Mean of (a - b) over shared tasks with a 95% percentile interval."""
    ids = sorted(set(a) & set(b))
    if len(ids) < 2:
        return None
    diffs = [a[i] - b[i] for i in ids]
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"n": n, "diff": sum(diffs) / n, "ci_low": boots[int(0.025 * n_boot)], "ci_high": boots[int(0.975 * n_boot) - 1]}


def selected_probability(record):
    """Probability the evaluator gave to the option it selected, if it reported a distribution.

    The provider's own "confidence" field is NOT used: its meaning differs by model
    (Jev reports a chance-normalised score, Gemini Decision reports the top probability),
    so only the probability of the selected option is comparable across evaluators.
    """
    probs, label = record.get("probabilities"), record.get("selected_label")
    if isinstance(probs, dict) and label in probs:
        return float(probs[label])
    return None


def calibration(records, bins=10):
    """ECE and Brier score of the probability assigned to the selected option."""
    pairs = [(selected_probability(r), 1.0 if r["correct"] else 0.0) for r in records if selected_probability(r) is not None]
    if not pairs:
        return None, None
    brier = mean((c - y) ** 2 for c, y in pairs)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inside = [(c, y) for c, y in pairs if (lo < c <= hi) or (b == 0 and c == 0)]
        if inside:
            ece += len(inside) / len(pairs) * abs(mean(c for c, _ in inside) - mean(y for _, y in inside))
    return ece, brier


def reasoning_tokens(usage) -> int:
    return int(((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)


def truncated_rate(records):
    """Share of chat responses cut off by max_tokens (finish_reason == "length")."""
    return _r(mean(1 if r.get("finish_reason") == "length" else 0 for r in records))


def tokens(usage) -> int:
    usage = usage or {}
    return sum(int(usage.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens"))


def _r(x, nd=4):
    return None if x is None else round(x, nd)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def candidate_summary(tasks, pools) -> list:
    """One row per generation condition (pool name); conditions are never pooled together."""
    rows = []
    for name in sorted({p.get("pool", "llm") for p in pools}):
        rows += _candidate_row(tasks, [p for p in pools if p.get("pool", "llm") == name], name)
    return rows


def _candidate_row(tasks, pools, name) -> list:
    if not pools:
        return []
    n = len(tasks)
    gen = sum(p["n_generated"] for p in pools)
    n_valid = sum(p["n_valid"] for p in pools)
    n_opt = sum(sum(1 for o in p["options"] if o["regret"] == 0) for p in pools)
    mixed = sum(1 for p in pools if 0 < sum(1 for o in p["options"] if o["regret"] == 0) < len(p["options"]))
    return [{
        "pool": name,
        # share of valid candidates that are globally optimal; 1.0 means the generator pre-selected
        "optimal_share_of_candidates": _r(n_opt / n_valid) if n_valid else None,
        # pools holding both an optimal and a suboptimal move: the only pools where selection can matter
        "mixed_pool_rate": _r(mixed / n),
        "n_tasks": n, "n_pools": len(pools), "mean_generated": _r(gen / len(pools)),
        "invalid_action_rate": _r(sum(p["n_invalid"] for p in pools) / gen) if gen else None,
        "duplicate_rate": _r(sum(p["n_duplicate"] for p in pools) / gen) if gen else None,
        "mean_valid_candidates": _r(mean(p["n_valid"] for p in pools)),
        "empty_pool_rate": _r(sum(1 for p in pools if p["n_valid"] == 0) / len(pools)),
        "parse_failure_rate": _r(sum(1 for p in pools if p.get("parse_failure")) / len(pools)),
        "oracle_accuracy_all_tasks": _r(sum(1 for p in pools if p["has_optimal"]) / n),
        "mean_min_regret": _r(mean(p["min_regret"] for p in pools if p["min_regret"] is not None)),
        "truncated_rate": truncated_rate(pools),
        "total_tokens": sum(tokens(p.get("usage")) for p in pools),
        "reasoning_tokens": sum(reasoning_tokens(p.get("usage")) for p in pools),
    }]


def direct_summary(tasks, direct) -> list:
    if not direct:
        return []
    n = len(tasks)
    valid = [d for d in direct if d["valid"]]
    return [{"n_tasks": n, "n_records": len(direct), "accuracy_all_tasks": _r(sum(d["correct"] for d in direct) / n),
             "invalid_action_rate": _r(1 - len(valid) / len(direct)), "mean_regret_valid": _r(mean(d["regret"] for d in valid)),
             "mean_latency_s": _r(mean(d["latency_s"] for d in direct)), "truncated_rate": truncated_rate(direct),
             "total_tokens": sum(tokens(d.get("usage")) for d in direct),
             "reasoning_tokens": sum(reasoning_tokens(d.get("usage")) for d in direct)}]


def selection_summary(tasks, selections) -> list:
    n = len(tasks)
    groups = defaultdict(list)
    for s in selections:
        groups[(s["pool"], s["lookahead"], s["evaluator"])].append(s)
    rows = []
    for (pool, la, ev), recs in sorted(groups.items()):
        answered = [r for r in recs if r["selected_label"] is not None]
        with_opt = [r for r in recs if r["pool_has_optimal"]]
        ece, brier = calibration(recs)
        row = {
            "pool": pool, "lookahead": la, "evaluator": ev, "model": recs[0]["model"],
            "n_tasks": n, "n_records": len(recs), "coverage": _r(len(recs) / n),
            "accuracy_all_tasks": _r(sum(r["correct"] for r in recs) / n),       # missing/empty pools count as wrong
            "n_correct": sum(1 for r in recs if r["correct"]),
            "accuracy_eligible": _r(mean(r["correct"] for r in recs)),
            # among decisions that were actually parsed (failed answers excluded; report next to the rows above)
            "accuracy_parsed": _r(mean(r["correct"] for r in answered)), "n_parsed": len(answered),
            # picked the best action that the pool contains, whether or not it is globally optimal
            "best_in_pool_accuracy": _r(mean(1 if (r["selected_label"] is not None and r["regret"] == r["pool_min_regret"]) else 0 for r in recs)),
            # regret measured against the best action in the pool instead of the global optimum
            "mean_regret_vs_pool_best": _r(mean(r["regret"] - r["pool_min_regret"] for r in answered)),
            "accuracy_given_optimal_in_pool": _r(mean(r["correct"] for r in with_opt)), "n_given_optimal": len(with_opt),
            "mean_regret": _r(mean(r["regret"] for r in answered)),
            "random_accuracy": _r(mean(r["random_accuracy"] for r in recs)),
            "oracle_accuracy": _r(mean(r["pool_has_optimal"] for r in recs)),
            "parse_failure_rate": _r(mean(1 if r["parse_failure"] else 0 for r in recs)),
            "truncated_rate": truncated_rate(recs) if ev == "llm" else None,   # the logprob judge is cut at 1 token by design
            "mean_selected_probability": _r(mean(selected_probability(r) for r in recs if selected_probability(r) is not None)),
            # mean probability mass the evaluator put on globally optimal options (None if it reports no distribution)
            "mean_p_optimal_total": _r(mean(r["p_optimal_total"] for r in recs if r.get("p_optimal_total") is not None)),
            "ece": _r(ece), "brier": _r(brier),
            "mean_allowed_mass": _r(mean(r["allowed_mass"] for r in recs if r.get("allowed_mass") is not None)),
            # logprob judge: answers where under 90% of first-token mass was on valid labels (distribution not trustworthy)
            "low_mass_rate": _r(mean(1 if r["allowed_mass"] < 0.9 else 0 for r in recs if r.get("allowed_mass") is not None)),
            "mean_latency_s": _r(mean(r["latency_s"] for r in recs)),
            "cost_actual_usd": _r(sum(r["cost_actual"] or 0 for r in recs), 6),
            "cost_estimated_usd": _r(sum(r["cost_estimated"] or 0 for r in recs), 6),
            "total_tokens": sum(tokens(r.get("usage")) for r in recs),
            "reasoning_tokens": sum(reasoning_tokens(r.get("usage")) for r in recs),
            "model_mismatches": sum(1 for r in recs if r.get("model_mismatch")),
        }
        if la != "none":
            ok = [r for r in recs if r.get("lookahead_all_correct")]
            bad = [r for r in recs if r.get("lookahead_all_correct") is False]
            misleading = [r for r in answered if r.get("evidence_points_to_optimal") is False]
            row.update({
                "lookahead_all_correct_rate": _r(len(ok) / len(recs)),
                "accuracy_lookahead_correct": _r(mean(r["correct"] for r in ok)), "n_lookahead_correct": len(ok),
                "accuracy_lookahead_has_error": _r(mean(r["correct"] for r in bad)), "n_lookahead_has_error": len(bad),
                "followed_lookahead_rate": _r(mean(1 if r["followed_lookahead"] else 0 for r in answered)),
                # when the shown evidence points away from every optimal action, how often is it followed?
                "followed_misleading_rate": _r(mean(1 if r["followed_lookahead"] else 0 for r in misleading)),
                "n_misleading": len(misleading),
            })
        rows.append(row)
    return rows


def headroom_summary(tasks, pools, direct, selections) -> list:
    """Is there anything for a selector to add? One row per generated pool and evaluator.

    generation_headroom = 1 - pool oracle accuracy   (the legal-action oracle is 1 by construction)
    selection_headroom  = pool oracle accuracy - selection accuracy   (all tasks; missing = wrong)
    """
    n = len(tasks)
    if not n:
        return []
    d_acc = _r(sum(1 for d in direct if d["correct"]) / n) if direct else None
    rows = []
    for name in sorted({p.get("pool", "llm") for p in pools}):
        ps = [p for p in pools if p.get("pool", "llm") == name]
        oracle = sum(1 for p in ps if p["has_optimal"]) / n
        mixed = sum(1 for p in ps if 0 < sum(1 for o in p["options"] if o["regret"] == 0) < len(p["options"])) / n
        base = {"pool": name, "n_tasks": n, "direct_accuracy": d_acc, "pool_oracle_accuracy": _r(oracle),
                "generation_headroom": _r(1 - oracle), "mixed_pool_rate": _r(mixed)}
        evs = sorted({s["evaluator"] for s in selections if s["pool"] == name and s["lookahead"] == "none"})
        if not evs:
            rows.append(base)
        for ev in evs:
            recs = [s for s in selections if s["pool"] == name and s["lookahead"] == "none" and s["evaluator"] == ev]
            acc = sum(1 for r in recs if r["correct"]) / n
            rows.append({**base, "evaluator": ev, "n_records": len(recs), "selection_accuracy_all_tasks": _r(acc),
                         "selection_headroom": _r(oracle - acc),
                         "random_accuracy_in_pool": _r(mean(r["random_accuracy"] for r in recs))})
    return rows


def evidence_class(record, regrets=None) -> str:
    """How the lookahead shown for this decision relates to the truth.

    none        no lookahead shown
    clean       every shown successor is correct
    irrelevant  some shown successors are wrong, but the moves that look best are all truly optimal
    misleading  some shown successors are wrong and a suboptimal move looks at least as good as the best
    `regrets` maps action text -> regret for the task (needed to tell the last two apart).
    """
    if record.get("lookahead") == "none" or "lookahead_all_correct" not in record:
        return "none"
    if record["lookahead_all_correct"]:
        return "clean"
    if regrets is None:
        return "misleading" if record.get("evidence_points_to_optimal") is False else "irrelevant"
    by_label = {o["label"]: o["action"] for o in record["options"]}
    bad = [l for l in record.get("apparent_best_labels", []) if regrets.get(by_label.get(l), 1) > 0]
    return "misleading" if bad else "irrelevant"


def transition_kind(base, cond) -> str:
    """Four-way change of one decision between the baseline and the condition."""
    same = base["selected_action"] == cond["selected_action"]
    if base["correct"] and cond["correct"]:
        return "correct_same" if same else "correct_to_other_optimal"
    if base["correct"]:
        return "correct_to_incorrect"
    if cond["correct"]:
        return "incorrect_to_correct"
    return "incorrect_same" if same else "incorrect_to_other_incorrect"


TRANSITION_KINDS = ["incorrect_to_correct", "correct_to_incorrect", "incorrect_to_other_incorrect",
                    "correct_to_other_optimal", "correct_same", "incorrect_same"]


def _transition_pairs(selections):
    by = defaultdict(dict)
    for s in selections:
        by[(s["pool"], s["evaluator"], s["lookahead"])][s["task_id"]] = s
    for pool, ev, cond in sorted(by):
        baselines = {"exact": ["none"], "llm": ["none", "exact"]}.get(cond, ["none", "exact"] if cond != "none" else [])
        for base in baselines:
            if (pool, ev, base) not in by:
                continue
            a, b = by[(pool, ev, cond)], by[(pool, ev, base)]
            ids = sorted(set(a) & set(b))
            if ids:
                yield pool, ev, cond, base, a, b, ids


def transition_cases(selections, tasks=()) -> list:
    """One row per matched decision: what the evaluator chose under the baseline and under the condition."""
    regrets = {t["task_id"]: t["regrets"] for t in tasks}
    rows = []
    for pool, ev, cond, base, a, b, ids in _transition_pairs(selections):
        for i in ids:
            rows.append({
                "pool": pool, "evaluator": ev, "condition": cond, "baseline": base, "task_id": i,
                "kind": transition_kind(b[i], a[i]), "evidence": evidence_class(a[i], regrets.get(i)),
                "baseline_action": b[i]["selected_action"], "baseline_regret": b[i]["regret"],
                "condition_action": a[i]["selected_action"], "condition_regret": a[i]["regret"],
                "followed_lookahead": a[i].get("followed_lookahead"),
                "p_optimal_baseline": b[i].get("p_optimal_total"), "p_optimal_condition": a[i].get("p_optimal_total"),
            })
    return rows


def transition_summary(selections, tasks=()) -> list:
    """Matched within-evaluator comparisons on the same tasks and pool.

    exact, llm            vs none          does (clean or LLM-written) evidence help?
    llm                   vs exact         cost of the LLM's real prediction errors
    corruptNN, swap       vs none, exact   cost of synthetic corruption (kept separate from the row above)
    Each matched decision falls in exactly one of TRANSITION_KINDS. Decisions are also split by
    whether the shown evidence was clean, wrong but irrelevant, or misleading (see evidence_class).
    """
    regrets = {t["task_id"]: t["regrets"] for t in tasks}
    rows = []
    for pool, ev, cond, base, a, b, ids in _transition_pairs(selections):
        both = [i for i in ids if a[i]["regret"] is not None and b[i]["regret"] is not None]
        dp = [a[i]["p_optimal_total"] - b[i]["p_optimal_total"] for i in ids
              if a[i].get("p_optimal_total") is not None and b[i].get("p_optimal_total") is not None]
        kinds = [transition_kind(b[i], a[i]) for i in ids]
        cls = {i: evidence_class(a[i], regrets.get(i)) for i in ids}
        row = {"pool": pool, "evaluator": ev, "condition": cond, "baseline": base, "n": len(ids)}
        row.update({k: kinds.count(k) for k in TRANSITION_KINDS})
        row.update({
            "optimal_to_suboptimal": kinds.count("correct_to_incorrect"),
            "suboptimal_to_optimal": kinds.count("incorrect_to_correct"),
            "changed_action": sum(1 for i in ids if a[i]["selected_action"] != b[i]["selected_action"]),
            "accuracy_condition": _r(mean(1 if a[i]["correct"] else 0 for i in ids)),
            "accuracy_baseline": _r(mean(1 if b[i]["correct"] else 0 for i in ids)),
            "mean_regret_change": _r(mean(a[i]["regret"] - b[i]["regret"] for i in both)),
            "mean_p_optimal_change": _r(mean(dp)),
        })
        for c in ("clean", "irrelevant", "misleading"):
            sel = [i for i in ids if cls[i] == c]
            row[f"n_{c}"] = len(sel)
            row[f"accuracy_{c}"] = _r(mean(1 if a[i]["correct"] else 0 for i in sel))
            row[f"regret_change_{c}"] = _r(mean(a[i]["regret"] - b[i]["regret"] for i in sel if i in both))
        # evidence that points away from EVERY optimal move (a stricter subset of "misleading")
        row["n_points_away"] = sum(1 for i in ids if a[i].get("evidence_points_to_optimal") is False)
        row["followed_points_away"] = sum(1 for i in ids if a[i].get("evidence_points_to_optimal") is False and a[i].get("followed_lookahead"))
        rows.append(row)
    return rows


def paired_comparisons(tasks, selections, direct) -> list:
    ids = [t["task_id"] for t in tasks]
    by = defaultdict(dict)
    for s in selections:
        by[(s["pool"], s["lookahead"], s["evaluator"])][s["task_id"]] = 1.0 if s["correct"] else 0.0
    rows = []

    def add(kind, label_a, a, label_b, b, scope):
        res = paired_bootstrap(a, b)
        if res:
            rows.append({"comparison": kind, "a": label_a, "b": label_b, "scope": scope, "n": res["n"],
                         "accuracy_diff_a_minus_b": _r(res["diff"]), "ci95_low": _r(res["ci_low"]), "ci95_high": _r(res["ci_high"])})

    conds = sorted(by)
    # evaluator vs evaluator on identical pools and evidence
    for pool, la in sorted({(p, l) for p, l, _ in conds}):
        evs = sorted(e for p, l, e in conds if (p, l) == (pool, la))
        for i, e1 in enumerate(evs):
            for e2 in evs[i + 1:]:
                add("evaluator", f"{pool}/{la}/{e1}", by[(pool, la, e1)], f"{pool}/{la}/{e2}", by[(pool, la, e2)], "shared eligible tasks")
    # effect of evidence for the same evaluator
    for pool, la, ev in conds:
        if la != "none" and (pool, "none", ev) in by:
            add("lookahead_vs_none", f"{pool}/{la}/{ev}", by[(pool, la, ev)], f"{pool}/none/{ev}", by[(pool, "none", ev)], "shared eligible tasks")
        if (la.startswith("corrupt") or la == "swap") and (pool, "exact", ev) in by:
            add("corrupt_vs_exact", f"{pool}/{la}/{ev}", by[(pool, la, ev)], f"{pool}/exact/{ev}", by[(pool, "exact", ev)], "shared eligible tasks")
    # end-to-end versus direct generation: every task counts, missing = wrong
    if direct:
        d = {i: 0.0 for i in ids}
        d.update({r["task_id"]: 1.0 if r["correct"] else 0.0 for r in direct})
        for pool, la, ev in conds:
            if pool == "llm":
                full = {i: by[(pool, la, ev)].get(i, 0.0) for i in ids}
                add("vs_direct_end_to_end", f"{pool}/{la}/{ev}", full, "direct", d, "all tasks")
    return rows


def lookahead_quality(lookaheads) -> list:
    rows = []
    groups = defaultdict(list)
    for la in lookaheads:
        groups[(la.get("pool", "llm"), la["source"])].append(la)
    for (pool, source), recs in sorted(groups.items()):
        n_opt = sum(r["n_options"] for r in recs)
        rows.append({"pool": pool, "source": source, "n_tasks": len(recs),
                     "option_level_accuracy": _r(sum(r["n_correct"] for r in recs) / n_opt) if n_opt else None,
                     "task_level_all_correct": _r(mean(1 if r["all_correct"] else 0 for r in recs)),
                     "well_formed_rate": _r(mean(1 if v["well_formed"] else 0 for r in recs for v in r["per_option"].values())),
                     "parse_failure_rate": _r(mean(1 if r.get("parse_failure") else 0 for r in recs)),
                     "n_options": n_opt,
                     "n_wrong_state": sum(1 for r in recs for v in r["per_option"].values() if v.get("error_type") == "wrong_state"),
                     "n_malformed": sum(1 for r in recs for v in r["per_option"].values() if v.get("error_type") == "malformed"),
                     "n_missing_predictions": sum(r.get("n_missing", 0) for r in recs),
                     "truncated_rate": truncated_rate(recs)})
    return rows


def closed_loop_summary(episodes) -> list:
    groups = defaultdict(list)
    for e in episodes:
        groups[e["system"]].append(e)
    rows = []
    for system, recs in sorted(groups.items()):
        done = [r for r in recs if r["success"]]
        rows.append({"system": system, "n": len(recs), "success_rate": _r(len(done) / len(recs)),
                     "mean_excess_moves_when_solved": _r(mean(r["excess_moves"] for r in done)),
                     "mean_invalid_steps": _r(mean(r["invalid_steps"] for r in recs)),
                     "mean_repeated_states": _r(mean(r["repeated_states"] for r in recs)),
                     "hit_step_limit_rate": _r(mean(1 if r["hit_step_limit"] else 0 for r in recs)),
                     "mean_inference_calls": _r(mean(r["inference_calls"] for r in recs))})
    return rows


def make_plots(out_dir, sel_rows, loop_rows) -> list:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    out_dir = Path(out_dir)

    base = [r for r in sel_rows if r["pool"] == "llm" and r["lookahead"] == "none"]
    if base:
        fig, ax = plt.subplots(figsize=(6, 4))
        names = [r["evaluator"] for r in base]
        ax.bar(names, [r["accuracy_eligible"] for r in base], color="#4878a8")
        ax.axhline(base[0]["random_accuracy"], color="gray", linestyle="--", label="random")
        ax.axhline(base[0]["oracle_accuracy"], color="black", linestyle=":", label="oracle (pool ceiling)")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("optimal-action accuracy (eligible tasks)")
        ax.set_title("Selection from LLM candidate pool, no lookahead")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "accuracy_by_evaluator.png", dpi=150)
        plt.close(fig)
        made.append("accuracy_by_evaluator.png")

    order = ["none", "exact", "llm", "corrupt25", "corrupt50", "corrupt100", "swap"]
    for pool in sorted({r["pool"] for r in sel_rows}):
        rows = [r for r in sel_rows if r["pool"] == pool]
        present = [c for c in order if any(r["lookahead"] == c for r in rows)]
        if len(present) < 2:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for ev in sorted({r["evaluator"] for r in rows}):
            pts = [(c, r["accuracy_eligible"]) for c in present for r in rows if r["lookahead"] == c and r["evaluator"] == ev]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=ev)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("optimal-action accuracy (eligible tasks)")
        ax.set_xlabel("lookahead condition")
        ax.set_title(f"Accuracy by lookahead condition (pool: {pool})")
        ax.legend()
        fig.tight_layout()
        name = f"accuracy_by_lookahead_{pool}.png"
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)
        made.append(name)

    if loop_rows:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([r["system"] for r in loop_rows], [r["success_rate"] for r in loop_rows], color="#4878a8")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("task success rate")
        ax.set_title("Closed-loop planning")
        fig.tight_layout()
        fig.savefig(out_dir / "closed_loop_success.png", dpi=150)
        plt.close(fig)
        made.append("closed_loop_success.png")
    return made


def analyze(results_dir, tasks, out_name: str = "summaries") -> dict:
    results_dir = Path(results_dir)
    load = lambda name: Store(results_dir / name).all() if (results_dir / name).exists() else []
    pools, direct = load("candidates.jsonl") + load("candidates_diverse.jsonl"), load("direct.jsonl")
    selections, lookaheads, episodes = load("selections.jsonl"), load("lookahead_llm.jsonl"), load("closed_loop.jsonl")
    ids = {t["task_id"] for t in tasks}
    pools, direct = [p for p in pools if p["task_id"] in ids], [d for d in direct if d["task_id"] in ids]
    selections = [s for s in selections if s["task_id"] in ids]
    lookaheads = [l for l in lookaheads if l["task_id"] in ids]
    episodes = [e for e in episodes if e["task_id"] in ids]

    out = results_dir / out_name
    tables = {
        "candidates": candidate_summary(tasks, pools),
        "direct": direct_summary(tasks, direct),
        "selection": selection_summary(tasks, selections),
        "paired": paired_comparisons(tasks, selections, direct),
        "headroom": headroom_summary(tasks, pools, direct, selections),
        "transitions": transition_summary(selections, tasks),
        "transition_cases": transition_cases(selections, tasks),
        "lookahead_quality": lookahead_quality(lookaheads),
        "closed_loop": closed_loop_summary(episodes),
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    tables["plots"] = make_plots(out, tables["selection"], tables["closed_loop"])
    return tables
