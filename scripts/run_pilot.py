"""Run the pilot. Offline (mock) by default.

Examples
  python scripts/run_pilot.py --split dev --limit 5                 offline dry run
  python scripts/run_pilot.py --split dev --limit 5 --live          first live batch
  python scripts/run_pilot.py --split eval --live --stages candidates,direct,select

Live calls need BOTH --live and ENABLE_LIVE_API_CALLS=true in .env.
Runs are resumable: finished items are skipped, API errors are retried next run.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)  # show progress live, also when output is redirected

from src.config import ROOT, load_config
from src.environments.dataset import load_jsonl
from src.experiments.action_selection import DecisionEvaluator, LLMEvaluator, LogprobEvaluator, run_selection
from src.experiments.candidate_generation import CANDIDATE_FILES, legal_pool, run_candidates, run_direct
from src.experiments.closed_loop import SYSTEMS, run_closed_loop
from src.experiments.factory import build_backends, results_dir
from src.experiments.lookahead import build_lookahead, run_llm_lookahead
from src.experiments.smoke_test import logprob_capability
from src.schemas import ProviderUnavailable
from src.utils.budget import BudgetExceeded
from src.utils.caching import ErrorLog, Store

LOOKAHEAD_SOURCES = ["exact", "llm", "corrupt25", "corrupt50", "corrupt100", "swap"]
# "llm_full": predictions written by the generator WITH reasoning, shown in a reasoning-off run as a reference.
# It is not part of a cheap system: its generation cost is the full-reasoning cost.
DATA_FILES = {"dev": "development.jsonl", "dev_hard": "development_hard.jsonl", "eval": "evaluation.jsonl"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "dev_hard", "eval"], default="dev")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N tasks")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--stages", default="candidates,direct,select,lookahead")
    ap.add_argument("--evaluators", default="llm,jev,gemini,logprob")
    ap.add_argument("--pools", default="llm,legal",
                    help="pools for the no-lookahead selection stage: llm, legal, llm_diverse (separate generation condition)")
    ap.add_argument("--lookahead-pools", default="llm", help="pools for the lookahead stage")
    ap.add_argument("--lookahead-sources", default=",".join(LOOKAHEAD_SOURCES),
                    help="lookahead conditions; 'llm_full' (reasoning-on predictions) is allowed with --reasoning off")
    ap.add_argument("--reasoning", choices=["on", "off"], default="on",
                    help="off: generator and LLM evaluator run with reasoning disabled; results go to <split>_reasoning_off/")
    ap.add_argument("--closed-loop", action="store_true", help="also run experiment C (needs ENABLE_CLOSED_LOOP=true)")
    ap.add_argument("--closed-loop-limit", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config()
    data_file = ROOT / "data" / DATA_FILES[args.split]
    if not data_file.exists():
        sys.exit("Dataset missing. Run: python scripts/generate_dataset.py")
    tasks = load_jsonl(data_file)[: args.limit] if args.limit else load_jsonl(data_file)
    stages = set(args.stages.split(","))

    b = build_backends(cfg, args.live, args.reasoning)
    out = results_dir(b.live, args.split + ("_reasoning_off" if args.reasoning == "off" else ""))
    sources = args.lookahead_sources.split(",")
    bad = [s for s in sources if s not in LOOKAHEAD_SOURCES + ["llm_full"]]
    if bad or ("llm_full" in sources and args.reasoning != "off"):
        sys.exit(f"bad --lookahead-sources {bad or ['llm_full needs --reasoning off']}")
    print("REASONING:", "OFF for generator and LLM evaluator (thinking disabled)" if args.reasoning == "off" else "on (provider default)")
    print("MODE:", "LIVE" if b.live else "OFFLINE (mock backends, no network, no spending)")
    print(f"Tasks: {len(tasks)} from {data_file.name} | results: {out}")
    for note in b.notes:
        print("NOTE:", note)

    errors = ErrorLog(out / "errors.jsonl")
    evaluators = []
    wanted = args.evaluators.split(",")
    if "llm" in wanted:
        evaluators.append(LLMEvaluator(b.judge, cfg.judge_temperature))
    if "jev" in wanted:
        evaluators.append(DecisionEvaluator(b.decision, "jev"))
    if "gemini" in wanted:
        evaluators.append(DecisionEvaluator(b.gemini, "gemini"))
    if "logprob" in wanted:
        if b.logprob_chat is None:
            print("Logprob judge: disabled (ENABLE_LOGPROB_JUDGE is not true in .env).")
        else:
            status, detail = logprob_capability(b.logprob_chat, ROOT / "results" / "live" if b.live else out)
            if status == "available":
                print(f"Logprob judge: available ({detail}).")
                evaluators.append(LogprobEvaluator(b.logprob_chat, cfg.judge_temperature))
            elif status == "unsupported":
                print(f"Logprob judge: UNSUPPORTED on {b.logprob_chat.name} ({detail}). Baseline skipped.")
            else:  # transport failures only: capability unknown, so do not call it unsupported
                print(f"Logprob judge: NOT RUN THIS TIME, the probe could not connect ({detail}). "
                      "This says nothing about logprob support; rerun the same command.")

    try:
        pools = {"legal": {t["task_id"]: legal_pool(t) for t in tasks}}
        wanted_pools = set(args.pools.split(",")) | set(args.lookahead_pools.split(","))
        unknown = wanted_pools - {"legal"} - set(CANDIDATE_FILES)
        if unknown:
            sys.exit(f"unknown pool(s): {sorted(unknown)}")
        for pool_name in [p for p in CANDIDATE_FILES if p in wanted_pools]:   # generated pools that this run uses
            store = Store(out / CANDIDATE_FILES[pool_name])
            if "candidates" in stages:
                pools[pool_name] = run_candidates(tasks, b.generator, cfg, store, errors, pool_name)
                print(f"candidate pools ({pool_name}): {len(pools[pool_name])}/{len(tasks)}")
            else:
                existing = {r["task_id"]: r for r in store.all()}
                pools[pool_name] = {t["task_id"]: existing[t["task_id"]] for t in tasks if t["task_id"] in existing}

        if "direct" in stages:
            done = run_direct(tasks, b.generator, cfg, Store(out / "direct.jsonl"), errors)
            print(f"direct generation: {len(done)}/{len(tasks)}")

        selections = Store(out / "selections.jsonl")
        if "select" in stages:
            for pool_name in args.pools.split(","):
                for ev in evaluators:
                    n = run_selection(tasks, pools[pool_name], None, ev, pool_name, "none", selections, errors)
                    print(f"select  pool={pool_name:<11} lookahead=none       evaluator={ev.kind:<7} new={n}")

        if "lookahead" in stages:
            for pool_name in args.lookahead_pools.split(","):
                for source in sources:
                    if source == "llm":
                        la = run_llm_lookahead(tasks, pools[pool_name], pool_name, b.generator, cfg, Store(out / "lookahead_llm.jsonl"), errors)
                    elif source == "llm_full":
                        la = run_llm_lookahead(tasks, pools[pool_name], pool_name, b.full_generator, cfg,
                                               Store(out / "lookahead_llm_full.jsonl"), errors)
                    else:
                        la = build_lookahead(source, tasks, pools[pool_name], cfg.seed)
                    for ev in evaluators:
                        n = run_selection(tasks, pools[pool_name], la, ev, pool_name, source, selections, errors)
                        print(f"select  pool={pool_name:<5} lookahead={source:<10} evaluator={ev.kind:<7} new={n}")

        if args.closed_loop:
            if not cfg.enable_closed_loop:
                print("Closed loop: skipped (ENABLE_CLOSED_LOOP is not true in .env).")
            else:
                n = run_closed_loop(tasks[: args.closed_loop_limit], SYSTEMS, b.generator,
                                    LLMEvaluator(b.judge, cfg.judge_temperature), DecisionEvaluator(b.decision, "jev"),
                                    cfg, Store(out / "closed_loop.jsonl"), errors)
                print(f"closed loop: {n} new episodes")
    except BudgetExceeded as exc:
        print("\nBUDGET STOP:", exc)
        print("Completed work is saved. Nothing further was sent.")
    except ProviderUnavailable as exc:
        print("\nSTOPPED:", exc)

    if errors.count:
        print(f"\n{errors.count} API errors were logged to {out / 'errors.jsonl'} (not cached; rerun to retry).")
    if b.budget is not None:
        print(f"OpenRouter ledger: spent ${b.budget.spent():.6f} of limit ${b.budget.limit:.2f}")
    if args.reasoning == "off":
        print(f"Next: python scripts/analyze_reasoning_off.py --split {args.split}" + (" --live" if b.live else ""))
    else:
        print(f"Next: python scripts/analyze_results.py --split {args.split}" + (" --live" if b.live else ""))


if __name__ == "__main__":
    main()
