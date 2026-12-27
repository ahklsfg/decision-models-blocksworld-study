"""Summarise the reasoning-on versus reasoning-off experiment (read-only, no API calls).

Systems on the same states:
  A  generator with reasoning on, direct decision          (existing results/<mode>/<split>/direct.jsonl)
  B  generator with reasoning off, direct decision
  C  reasoning-off candidates, reasoning-off self-selection
  D  reasoning-off candidates, Jev selects
  E  reasoning-off candidates, Gemini Decision selects
  F  reasoning-off candidates, logprob judge selects
Random and oracle selection are computed from the pools (no calls).

Complete-system accuracy counts every state: an empty pool or a missing answer is wrong, a forced
selection (single candidate, no API call) counts as whatever that candidate is worth.
Evaluator accuracy on non-trivial pools leaves forced selections out.
Gap recovery = (system - B) / (A - B), printed only when A - B is at least MIN_GAP states.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)

from src.config import ROOT
from src.environments.dataset import load_jsonl
from src.experiments.analysis import evidence_class, transition_kind, write_csv
from src.experiments.factory import results_dir

MIN_GAP = 3
SYSTEMS = [("C", "llm"), ("D", "jev"), ("E", "gemini"), ("F", "logprob")]
CONDS = ["none", "exact", "llm", "llm_full"]
POOL_FILES = {"llm": "candidates.jsonl", "llm_diverse": "candidates_diverse.jsonl"}


def L(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if Path(path).exists() else []


def m(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def res(records):
    """Inference resources of a list of records (chat or decision-model)."""
    out = collections.Counter()
    for r in records:
        if r.get("forced"):
            out["forced"] += 1
            continue
        u = r.get("usage") or {}
        out["calls"] += 1
        out["input_tokens"] += u.get("prompt_tokens") or u.get("input_tokens") or 0
        out["output_tokens"] += u.get("completion_tokens") or u.get("output_tokens") or 0
        out["reasoning_tokens"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        out["latency_s"] += r.get("latency_s") or 0
        out["go_list_usd"] += (u.get("opencode") or {}).get("list_cost") or 0
        out["openrouter_usd"] += r.get("cost_actual") or 0
    return out


def fmt_res(c):
    return (f"calls {c['calls']:>3} forced {c['forced']:>2} | in {c['input_tokens']:>6} out {c['output_tokens']:>6} reasoning {c['reasoning_tokens']:>6} | "
            f"latency {c['latency_s']:>7.1f}s | Go list ${c['go_list_usd']:.4f} + OpenRouter ${c['openrouter_usd']:.4f} = ${c['go_list_usd'] + c['openrouter_usd']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev_hard")
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    tasks = load_jsonl(ROOT / "data" / {"dev": "development.jsonl", "dev_hard": "development_hard.jsonl"}[args.split])
    T = {t["task_id"]: t for t in tasks}
    ids = [t["task_id"] for t in tasks]
    n = len(ids)
    on_dir, off_dir = results_dir(args.live, args.split), results_dir(args.live, args.split + "_reasoning_off")
    A = {r["task_id"]: r for r in L(on_dir / "direct.jsonl")}
    B = {r["task_id"]: r for r in L(off_dir / "direct.jsonl")}
    sel = L(off_dir / "selections.jsonl")
    by = collections.defaultdict(dict)
    for r in sel:
        by[(r["pool"], r["evaluator"], r["lookahead"])][r["task_id"]] = r
    la = {"llm": L(off_dir / "lookahead_llm.jsonl"), "llm_full": L(off_dir / "lookahead_llm_full.jsonl")}
    errors = L(off_dir / "errors.jsonl")
    rows_csv = []

    print(f"Reasoning ON results: {on_dir}\nReasoning OFF results: {off_dir}\nStates: {n} (development; exploratory)")
    print(f"API errors logged in the reasoning-off run: {len(errors)}")

    # ---- reasoning really off? -------------------------------------------------------------------
    off_chat = list(B.values()) + [r for f in POOL_FILES.values() for r in L(off_dir / f)] + la["llm"] + [r for r in sel if r["evaluator"] == "llm" and not r.get("forced")]
    rt = [((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0 for r in off_chat]
    sent = collections.Counter(json.dumps((r.get("inference") or {}).get("reasoning"), sort_keys=True) for r in off_chat)
    print(f"\nReasoning-off generator/evaluator calls: {len(off_chat)}; calls with any reasoning tokens: {sum(1 for x in rt if x)}; setting sent: {dict(sent)}")
    print("models served:", dict(collections.Counter(r.get("model") or r.get("model_returned") for r in off_chat)))

    # ---- A and B -----------------------------------------------------------------------------------
    print("\n== Direct decision")
    acc = {}
    for name, D in (("A reasoning on ", A), ("B reasoning off", B)):
        recs = [D[i] for i in ids if i in D]
        ok = sum(r["correct"] for r in recs)
        acc[name[0]] = ok
        cons = [r for r in recs if T[r["task_id"]]["difficulty"]["category"] == "constructive"]
        print(f"{name}: optimal {ok}/{n} | mean regret {m(r['regret'] for r in recs if r['regret'] is not None):.2f} | invalid {sum(not r['valid'] for r in recs)} | missing {n - len(recs)} | "
              f"constructive {sum(r['correct'] for r in cons)}/{len(cons)} | 'to table' answers {sum(str(r['action']).endswith('to table') for r in recs)} | {fmt_res(res(recs))}")
        rows_csv.append({"system": name[0], "pool": "-", "lookahead": "-", "optimal": ok, "n": n, **res(recs)})
    gap = acc["A"] - acc["B"]
    print(f"gap A - B = {gap} states; gap recovery is {'reported' if gap >= MIN_GAP else 'NOT reported (gap below ' + str(MIN_GAP) + ')'}")

    # ---- pools -------------------------------------------------------------------------------------
    print("\n== Candidate pools (reasoning off; reasoning-on pools shown for reference only)")
    pools = {}
    for label, d in (("off", off_dir), ("on ", on_dir)):
        for p, f in POOL_FILES.items():
            recs = {r["task_id"]: r for r in L(d / f)}
            if label == "off":
                pools[p] = recs
            if not recs:
                continue
            rs = [recs[i] for i in ids if i in recs]
            sizes = collections.Counter(len(r["options"]) for r in rs)
            traps = sum(bool(set(T[r["task_id"]]["difficulty"]["trap_moves"]) & {o["action"] for o in r["options"]}) for r in rs)
            print(f"[{label}] {p:<11} pools {len(rs)}/{n} | proposed {sum(r['n_generated'] for r in rs)} legal {sum(r['n_valid'] for r in rs)} illegal {sum(r['n_invalid'] for r in rs)} "
                  f"duplicate {sum(r['n_duplicate'] for r in rs)} parse failures {sum(bool(r.get('parse_failure')) for r in rs)} | per state: {m(len(r['options']) for r in rs):.2f} candidates, "
                  f"{m(r['n_optimal_in_pool'] for r in rs):.2f} optimal | sizes {dict(sorted(sizes.items()))} | has optimal {sum(r['has_optimal'] for r in rs)}/{n} (oracle) | "
                  f"random {sum((r['n_optimal_in_pool'] / len(r['options'])) if r['options'] else 0 for r in rs) / n:.2f} | mixed {sum(bool(r.get('mixed')) for r in rs)}/{n} | trap in pool {traps}/{n}")
            print(f"       generation: {fmt_res(res(rs))}")

    # ---- lookahead quality -------------------------------------------------------------------------
    print("\n== LLM lookahead accuracy against the simulator")
    la_by = {}
    for src, recs in la.items():
        for p in POOL_FILES:
            rs = [r for r in recs if r["pool"] == p]
            la_by[(src, p)] = {r["task_id"]: r for r in rs}
            if rs:
                kinds = collections.Counter(v.get("error_type") for r in rs for v in r["per_option"].values())
                print(f"{'reasoning off' if src == 'llm' else 'reasoning on '} {p:<11} states {len(rs)} moves {sum(r['n_options'] for r in rs)} correct {sum(r['n_correct'] for r in rs)} "
                      f"all-correct states {sum(r['all_correct'] for r in rs)} | {dict(kinds)} | {fmt_res(res(rs))}")

    # ---- systems -----------------------------------------------------------------------------------
    for p in POOL_FILES:
        pool = pools.get(p, {})
        if not pool:
            continue
        gen = res([pool[i] for i in ids if i in pool])
        oracle = sum(pool[i]["has_optimal"] for i in ids if i in pool)
        rand = sum((pool[i]["n_optimal_in_pool"] / len(pool[i]["options"])) if pool[i]["options"] else 0 for i in ids if i in pool)
        nontrivial = [i for i in ids if i in pool and len(pool[i]["options"]) > 1]
        rand_nt = m((pool[i]["n_optimal_in_pool"] / len(pool[i]["options"])) for i in nontrivial)
        print(f"\n== Systems on the reasoning-off '{p}' pool | random {rand:.1f}/{n} | oracle {oracle}/{n} | non-trivial pools {len(nontrivial)} (random there {rand_nt:.2f})")
        for cond in CONDS:
            lagen = res(list(la_by.get((cond, p), {}).values())) if cond in ("llm", "llm_full") else collections.Counter()
            for sysname, ev in SYSTEMS:
                recs = by.get((p, ev, cond), {})
                if not recs:
                    continue
                ok = sum(bool(recs[i]["correct"]) for i in ids if i in recs)
                missing = n - sum(1 for i in ids if i in recs)
                nt = [recs[i] for i in nontrivial if i in recs and not recs[i].get("forced")]
                reg = m((recs[i]["regret"] if i in recs and recs[i]["regret"] is not None else float("nan")) for i in ids if i in recs and recs[i]["regret"] is not None)
                total = res(list(recs.values())) + gen + lagen
                rec_txt = f"recovers {(ok - acc['B']) / gap:+.0%} of gap" if gap >= MIN_GAP else "gap recovery n/a"
                pm = m(r["p_optimal_total"] for r in nt if r.get("p_optimal_total") is not None)
                print(f"{sysname} {ev:<8} lookahead={cond:<8} system {ok}/{n} (missing {missing}) regret {reg:.2f} | vs B {ok - acc['B']:+d} vs A {ok - acc['A']:+d} {rec_txt} | "
                      f"non-trivial {sum(r['correct'] for r in nt)}/{len(nt)} p(opt) {pm:.2f}")
                print(f"     end-to-end: {fmt_res(total)}")
                rows_csv.append({"system": sysname, "pool": p, "lookahead": cond, "optimal": ok, "n": n, "missing": missing,
                                 "nontrivial_optimal": sum(r["correct"] for r in nt), "nontrivial_n": len(nt), **total})

        # paired per-state outcomes, no lookahead and exact lookahead
        for cond in ("none", "exact"):
            print(f"\n   per state, pool '{p}', lookahead={cond}: A B | C D E F | pool size / optimal in pool   (1 = optimal, 0 = not, f = forced, - = missing)")
            for i in ids:
                def mark(r):
                    return "-" if r is None else (("F" if r["correct"] else "f") if r.get("forced") else str(int(bool(r["correct"]))))
                cells = " ".join(mark(by.get((p, ev, cond), {}).get(i)) for _, ev in SYSTEMS)
                pl = pool.get(i)
                print(f"   {i} {T[i]['difficulty']['category'][:5]:<5} {int(A[i]['correct']) if i in A else '-'} {int(B[i]['correct']) if i in B else '-'} | {cells} | "
                      f"{len(pl['options']) if pl else 0}/{pl['n_optimal_in_pool'] if pl else 0}  B chose: {B[i]['action'] if i in B else None}")
            for sysname, ev in SYSTEMS[1:]:
                c, o = by.get((p, "llm", cond), {}), by.get((p, ev, cond), {})
                both = [i for i in ids if i in c and i in o and not c[i].get("forced")]
                print(f"   C vs {sysname} ({ev}) on non-trivial pools: C only right {sum(c[i]['correct'] and not o[i]['correct'] for i in both)}, "
                      f"{sysname} only right {sum(o[i]['correct'] and not c[i]['correct'] for i in both)}, both {sum(c[i]['correct'] and o[i]['correct'] for i in both)}, neither {sum(not c[i]['correct'] and not o[i]['correct'] for i in both)}")

        # natural lookahead errors: what did each evaluator do?
        for src in ("llm", "llm_full"):
            bad = [i for i, r in la_by.get((src, p), {}).items() if not r["all_correct"]]
            if not bad:
                continue
            print(f"\n   natural prediction errors ({'reasoning off' if src == 'llm' else 'reasoning on'}) in pool '{p}': {len(bad)} states")
            for _, ev in SYSTEMS:
                kinds = collections.Counter()
                for i in bad:
                    c, e = by.get((p, ev, src), {}).get(i), by.get((p, ev, "exact"), {}).get(i)
                    if c is None or e is None or c.get("forced"):
                        continue
                    kinds[(evidence_class(c, T[i]["regrets"]), transition_kind(e, c))] += 1
                print(f"     {ev:<8} (error class, change vs exact lookahead): {dict(kinds)}")

    write_csv(off_dir / "summaries" / "systems.csv", [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows_csv])
    print(f"\nCSV: {off_dir / 'summaries' / 'systems.csv'}")
    print("Exploratory, development states only. Latency is the sum of sequential request times.")


if __name__ == "__main__":
    main()
