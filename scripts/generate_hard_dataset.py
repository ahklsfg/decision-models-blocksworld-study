"""Generate data/development_hard.jsonl: a separate, harder development set (no API calls).

It never touches data/development.jsonl or data/evaluation.jsonl, and it refuses to
overwrite its own output: once any model has been run on the hard set it must not change.
Rules are documented in src/environments/hard_dataset.py.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)

from src.config import ROOT, load_config
from src.environments.dataset import load_jsonl, save_jsonl, task_key
from src.environments.hard_dataset import generate_hard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()
    cfg = load_config()
    out = ROOT / "data" / "development_hard.jsonl"
    if out.exists():
        print(f"{out.name} already exists and is not overwritten. Delete it yourself only if no model has been run on it.")
        return
    exclude = set()
    for name in ("development.jsonl", "evaluation.jsonl"):
        if (ROOT / "data" / name).exists():
            exclude |= {task_key(t) for t in load_jsonl(ROOT / "data" / name)}
    tasks = generate_hard(args.n, cfg.seed, exclude)
    save_jsonl(tasks, out)
    print(f"wrote {len(tasks)} tasks to {out}")
    print("categories:", dict(Counter(t["difficulty"]["category"] for t in tasks)))
    print("optimal length:", dict(sorted(Counter(t["optimal_length"] for t in tasks).items())))
    print("legal moves:", dict(sorted(Counter(t["difficulty"]["n_legal"] for t in tasks).items())))
    print("optimal moves:", dict(sorted(Counter(t["difficulty"]["n_optimal"] for t in tasks).items())))
    print("mean chance accuracy over legal moves: %.3f" % (sum(t["difficulty"]["random_accuracy"] for t in tasks) / len(tasks)))
    for t in tasks:
        d = t["difficulty"]
        print(f"  {t['task_id']} {d['category']:<12} len={t['optimal_length']:<2} legal={d['n_legal']:<2} state {t['state_text']}  goal {t['goal_text']}"
              f"  optimal={t['optimal_actions']} traps={d['trap_moves']}")


if __name__ == "__main__":
    main()
