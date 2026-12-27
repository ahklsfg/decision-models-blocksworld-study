"""Summarise results into CSV tables and plots under results/<mode>/<split>/summaries/."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)  # show progress live, also when output is redirected

from src.config import ROOT
from src.environments.dataset import load_jsonl
from src.experiments.analysis import analyze
from src.experiments.factory import results_dir


def table(title, rows, cols):
    print(f"\n{title}")
    if not rows:
        print("  (no data)")
        return
    widths = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    print("  " + "  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  " + "  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(cols, widths)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "dev_hard", "eval"], default="dev")
    ap.add_argument("--live", action="store_true", help="analyse live results (default: dry-run results)")
    ap.add_argument("--limit", type=int, default=None, help="analyse only the first N tasks (match the run)")
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N tasks (e.g. states already examined)")
    ap.add_argument("--tag", default="", help="write to summaries_<tag>/ so subsets do not overwrite each other")
    args = ap.parse_args()
    data_file = ROOT / "data" / {"dev": "development.jsonl", "dev_hard": "development_hard.jsonl", "eval": "evaluation.jsonl"}[args.split]
    tasks = load_jsonl(data_file)[: args.limit] if args.limit else load_jsonl(data_file)
    tasks = tasks[args.skip:]
    rdir = results_dir(args.live, args.split)
    out_name = f"summaries_{args.tag}" if args.tag else "summaries"
    t = analyze(rdir, tasks, out_name)

    kind = "HELD-OUT EVALUATION" if args.split == "eval" else "DEVELOPMENT (prompts may still change)"
    print(f"Results: {rdir}\nSplit: {kind} | tasks: {len(tasks)}")
    if not args.live:
        print("NOTE: dry-run results come from random mock models and have no scientific meaning.")
    table("Candidate generation", t["candidates"], ["pool", "n_pools", "mean_valid_candidates", "invalid_action_rate", "duplicate_rate", "empty_pool_rate",
                                                    "oracle_accuracy_all_tasks", "optimal_share_of_candidates", "mixed_pool_rate"])
    table("Headroom (per generated pool)", t["headroom"], ["pool", "n_tasks", "direct_accuracy", "pool_oracle_accuracy", "generation_headroom",
                                                           "mixed_pool_rate", "evaluator", "selection_accuracy_all_tasks", "selection_headroom", "random_accuracy_in_pool"])
    table("Matched transitions (same evaluator, same tasks; condition vs baseline)", t["transitions"],
          ["pool", "evaluator", "condition", "baseline", "n", "incorrect_to_correct", "correct_to_incorrect",
           "incorrect_to_other_incorrect", "correct_to_other_optimal", "accuracy_condition", "accuracy_baseline",
           "mean_regret_change", "n_irrelevant", "accuracy_irrelevant", "n_misleading", "accuracy_misleading"])
    table("Direct generation (A1)", t["direct"], ["n_records", "accuracy_all_tasks", "invalid_action_rate", "mean_regret_valid"])
    table("Selection", t["selection"], ["pool", "lookahead", "evaluator", "n_records", "accuracy_all_tasks", "accuracy_eligible",
                                        "accuracy_given_optimal_in_pool", "mean_regret", "random_accuracy", "oracle_accuracy", "ece", "cost_actual_usd"])
    table("Lookahead robustness", [r for r in t["selection"] if r["lookahead"] != "none"],
          ["pool", "lookahead", "evaluator", "accuracy_lookahead_correct", "accuracy_lookahead_has_error", "followed_lookahead_rate", "followed_misleading_rate", "n_misleading"])
    table("LLM lookahead quality", t["lookahead_quality"], ["pool", "source", "n_tasks", "option_level_accuracy", "task_level_all_correct", "well_formed_rate"])
    table("Paired comparisons (95% bootstrap interval)", t["paired"], ["comparison", "a", "b", "n", "accuracy_diff_a_minus_b", "ci95_low", "ci95_high"])
    table("Closed loop", t["closed_loop"], ["system", "n", "success_rate", "mean_excess_moves_when_solved", "mean_invalid_steps", "mean_inference_calls"])
    print(f"\nCSV files and plots: {rdir / out_name}  (plots: {', '.join(t['plots']) or 'none - install matplotlib'})")
    print("This is an exploratory pilot. Intervals describe this sample; they are not confirmatory tests.")


if __name__ == "__main__":
    main()
