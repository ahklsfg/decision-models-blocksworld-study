"""Recompute every headline number in STUDY.md from the raw records (read-only, no API calls).

Writes docs/study_numbers.json and prints readable tables. Uses only files under data/ and results/live/.
"""
import collections
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.experiments.analysis import evidence_class

LIVE = ROOT / "results" / "live"
EVS = ["llm", "jev", "gemini", "logprob"]
CONDS = ["none", "exact", "llm", "llm_full", "corrupt25", "corrupt50", "corrupt100", "swap"]


def load(path):
    path = Path(path)
    return [json.loads(x) for x in path.open(encoding="utf-8") if x.strip()] if path.exists() else []


def sign_test(a, b):
    """Exact two-sided sign test on discordant pairs."""
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 2), round((c + h) / d, 2)]


def index(records):
    out = collections.defaultdict(dict)
    for r in records:
        out[(r["pool"], r["evaluator"], r["lookahead"])][r["task_id"]] = r
    return out


def grid(ix, pool, ids=None):
    out = {}
    for ev in EVS:
        for c in CONDS:
            rs = [r for i, r in ix.get((pool, ev, c), {}).items() if ids is None or i in ids]
            if rs:
                k = sum(bool(r["correct"]) for r in rs)
                out.setdefault(ev, {})[c] = [k, len(rs)]
    return out


def paired(ix, pool, ev, a, b):
    """Decisions fixed and broken going from condition a to condition b."""
    x, y = ix[(pool, ev, a)], ix[(pool, ev, b)]
    both = sorted(set(x) & set(y))
    fixed = sum(not x[i]["correct"] and y[i]["correct"] for i in both)
    broken = sum(x[i]["correct"] and not y[i]["correct"] for i in both)
    return {"n": len(both), "fixed": fixed, "broken": broken, "p_sign": round(sign_test(fixed, broken), 3)}


def main():
    N = {}
    dev = {t["task_id"]: t for t in load(ROOT / "data/development.jsonl")}
    hard = {t["task_id"]: t for t in load(ROOT / "data/development_hard.jsonl")}
    N["states"] = {"development": len(dev), "development_hard": len(hard), "held_out_unused": len(load(ROOT / "data/evaluation.jsonl"))}
    first5 = {f"dev-{i:03d}" for i in range(1, 6)}

    # Phase 1: archived truncated batch
    arch = LIVE / "dev_archive_v1_truncated_2026-11-13"
    chat = load(arch / "candidates.jsonl") + load(arch / "direct.jsonl") + [r for r in load(arch / "selections.jsonl") if r["evaluator"] == "llm"]
    N["phase1_truncated"] = {"deepseek_calls": len(chat), "finish_length": sum(r.get("finish_reason") == "length" for r in chat)}

    # Phases 2 and 3: development set
    sel = load(LIVE / "dev/selections.jsonl")
    ix = index(sel)
    c = load(LIVE / "dev/candidates.jsonl")
    d = load(LIVE / "dev/direct.jsonl")
    N["phase2"] = {"candidates": sum(r["n_valid"] for r in c), "optimal_candidates": sum(dev[r["task_id"]]["regrets"][o["action"]] == 0 for r in c for o in r["options"]),
                   "direct_optimal": [sum(r["correct"] for r in d), len(d)], "llm_pool": grid(ix, "llm", first5), "legal_pool": grid(ix, "legal", first5)}
    N["phase3_all20"] = grid(ix, "legal")
    N["phase3_other15"] = grid(ix, "legal", set(dev) - first5)
    N["phase3_random_legal"] = round(sum(len(t["optimal_actions"]) / len(t["legal_actions"]) for t in dev.values()) / len(dev), 3)
    N["phase3_paired_none_exact"] = {ev: paired(ix, "legal", ev, "none", "exact") for ev in EVS[1:]}
    N["phase3_paired_exact_swap"] = {ev: paired(ix, "legal", ev, "exact", "swap") for ev in EVS[1:]}
    cls = {}
    for ev in EVS[1:]:
        acc = collections.defaultdict(lambda: [0, 0, 0])
        for cond in ("corrupt25", "corrupt50", "corrupt100", "swap"):
            for i, r in ix[("legal", ev, cond)].items():
                k = evidence_class(r, dev[i]["regrets"])
                acc[k][0] += 1
                acc[k][1] += bool(ix[("legal", ev, "exact")][i]["correct"])
                acc[k][2] += bool(r["correct"])
        cls[ev] = {k: {"n": v[0], "exact": round(v[1] / v[0], 2), "corrupted": round(v[2] / v[0], 2)} for k, v in acc.items()}
    N["phase3_corruption_by_class"] = cls
    la = [r for r in load(LIVE / "dev/lookahead_llm.jsonl") if r["pool"] == "legal"]
    N["phase3_llm_lookahead"] = [sum(r["n_correct"] for r in la), sum(r["n_options"] for r in la)]
    noise = {}
    for ev in EVS[1:]:
        e, l = ix[("legal", ev, "exact")], ix[("legal", ev, "llm")]
        diff = [i for i in e if i in l and e[i]["raw_prompt"] != l[i]["raw_prompt"]]
        noise[ev] = {"prompts_differing_in_stack_order": len(diff), "picks_changed": sum(e[i]["selected_action"] != l[i]["selected_action"] for i in diff)}
    N["phase3_format_noise"] = noise

    # Phases 3B and 4: hard set, reasoning on
    H = LIVE / "dev_hard"
    hx = index(load(H / "selections.jsonl"))
    N["hard_reasoning_on"] = {"direct": [sum(r["correct"] for r in load(H / "direct.jsonl")), 12]}
    for name, f in (("original", "candidates.jsonl"), ("diverse", "candidates_diverse.jsonl")):
        rs = load(H / f)
        N["hard_reasoning_on"][name] = {"legal": sum(r["n_valid"] for r in rs), "optimal": sum(r["n_optimal_in_pool"] for r in rs), "mixed_pools": sum(bool(r["mixed"]) for r in rs),
                                        "random": round(sum(r["n_optimal_in_pool"] / len(r["options"]) for r in rs) / len(rs), 2)}
    N["phase4"] = {p: grid(hx, p) for p in ("llm", "llm_diverse", "legal")}
    N["phase4_paired_none_exact_legal"] = {ev: paired(hx, "legal", ev, "none", "exact") for ev in EVS[1:]}
    N["phase4_random_legal"] = round(sum(len(t["optimal_actions"]) / len(t["legal_actions"]) for t in hard.values()) / 12, 3)
    hl = load(H / "lookahead_llm.jsonl")
    N["phase4_llm_lookahead"] = [sum(r["n_correct"] for r in hl), sum(r["n_options"] for r in hl)]
    N["phase4_rejected_calls"] = len(load(H / "errors.jsonl"))
    probe = collections.defaultdict(list)
    for r in load(LIVE / "reasoning_probe.jsonl"):
        probe[r["config"]].append(r["reasoning_tokens"])
    N["reasoning_probe_tokens"] = dict(probe)

    # Phase 5: reasoning off
    O = LIVE / "dev_hard_reasoning_off"
    ox = index(load(O / "selections.jsonl"))
    A = {r["task_id"]: r for r in load(H / "direct.jsonl")}
    B = {r["task_id"]: r for r in load(O / "direct.jsonl")}
    a, b = sum(r["correct"] for r in A.values()), sum(r["correct"] for r in B.values())
    N["phase5"] = {"A_direct_on": a, "B_direct_off": b, "A_vs_B_sign_p": round(sign_test(a - b, 0), 3), "A_ci": wilson(a, 12), "B_ci": wilson(b, 12)}
    for name, p, f in (("original", "llm", "candidates.jsonl"), ("diverse", "llm_diverse", "candidates_diverse.jsonl")):
        rs = {r["task_id"]: r for r in load(O / f)}
        g = grid(ox, p)
        N["phase5"][name] = {"proposed": sum(r["n_generated"] for r in rs.values()), "legal": sum(r["n_valid"] for r in rs.values()), "illegal": sum(r["n_invalid"] for r in rs.values()),
                             "oracle": sum(r["has_optimal"] for r in rs.values()), "random_expected": round(sum(r["n_optimal_in_pool"] / len(r["options"]) for r in rs.values()), 1),
                             "states_without_optimal": sorted(i for i, r in rs.items() if not r["has_optimal"]), "systems": g,
                             "best_minus_B": max(v[0] for e in g.values() for v in e.values()) - b,
                             "worst_minus_B": min(v[0] for e in g.values() for v in e.values()) - b}
        N["phase5"][name]["vs_B_no_lookahead"] = {ev: {"system_only_right": sum(ox[(p, ev, "none")][i]["correct"] and not B[i]["correct"] for i in B),
                                                       "B_only_right": sum(B[i]["correct"] and not ox[(p, ev, "none")][i]["correct"] for i in B)} for ev in EVS}
        # selection given that an optimal move is present and there is a real choice
        N["phase5"][name]["given_optimal_in_nontrivial_pool"] = {
            ev: [sum(ox[(p, ev, "none")][i]["correct"] for i, r in rs.items() if r["has_optimal"] and len(r["options"]) > 1),
                 sum(r["has_optimal"] and len(r["options"]) > 1 for r in rs.values())] for ev in EVS}
        N["phase5"][name]["random_given_optimal_nontrivial"] = round(sum(r["n_optimal_in_pool"] / len(r["options"]) for r in rs.values() if r["has_optimal"] and len(r["options"]) > 1), 1)
    N["phase5"]["B_wrong"] = sorted(i for i, r in B.items() if not r["correct"])
    for f, k in (("lookahead_llm.jsonl", "lookahead_off"), ("lookahead_llm_full.jsonl", "lookahead_on")):
        rs = load(O / f)
        N["phase5"][k] = [sum(r["n_correct"] for r in rs), sum(r["n_options"] for r in rs)]

    # Cost
    led = load(LIVE / "openrouter_ledger.jsonl")
    N["openrouter_ledger"] = {"entries": len(led), "ok": sum(bool(x["ok"]) for x in led), "failed_charged_at_estimate": sum(not x["ok"] for x in led),
                              "counted_usd": round(sum(x["actual_usd"] if x["ok"] and x["actual_usd"] is not None else x["estimated_usd"] for x in led), 6),
                              "billed_usd": round(sum(x["actual_usd"] or 0 for x in led if x["ok"]), 6)}
    go = collections.Counter()
    seen = set()
    for f in LIVE.glob("dev*/*.jsonl"):
        for r in load(f):
            u = r.get("usage") or {}
            if not str(r.get("provider", "")).startswith("opencode"):
                continue
            tag = (f.parent.name, f.name, r.get("key"))
            if tag in seen:
                continue
            seen.add(tag)
            go["calls"] += 1
            go["completion_tokens"] += u.get("completion_tokens") or 0
            go["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            go["list_usd"] += (u.get("opencode") or {}).get("list_cost") or 0
            go["latency_h"] += (r.get("latency_s") or 0) / 3600
    N["opencode_go_stored_records"] = {k: round(v, 3) for k, v in go.items()}

    out = ROOT / "docs" / "study_numbers.json"
    out.write_text(json.dumps(N, indent=1) + "\n", encoding="utf-8")
    for k, v in N.items():
        print(f"\n## {k}\n{json.dumps(v)}")


if __name__ == "__main__":
    main()
