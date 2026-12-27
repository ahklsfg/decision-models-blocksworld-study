"""Generate data/development.jsonl and data/evaluation.jsonl (no API calls).

Refuses to overwrite existing files unless --force is given, because the
evaluation set must stay frozen once development starts.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT, load_config
from src.environments.dataset import generate, save_jsonl, task_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing dataset files")
    args = ap.parse_args()
    cfg = load_config()
    dev_path, eval_path = ROOT / "data" / "development.jsonl", ROOT / "data" / "evaluation.jsonl"
    if (dev_path.exists() or eval_path.exists()) and not args.force:
        print("Dataset files already exist. Use --force to regenerate (this changes nothing if the seed is unchanged).")
        return
    dev = generate("dev", cfg.development_cases, cfg.seed)
    evaluation = generate("eval", cfg.evaluation_cases, cfg.seed, exclude={task_key(t) for t in dev})
    save_jsonl(dev, dev_path)
    save_jsonl(evaluation, eval_path)
    for name, tasks in (("development", dev), ("evaluation", evaluation)):
        buckets = Counter(t["difficulty"]["bucket"] for t in tasks)
        sizes = Counter(t["n_blocks"] for t in tasks)
        rand = sum(t["difficulty"]["random_accuracy"] for t in tasks) / len(tasks)
        print(f"{name}: {len(tasks)} tasks | difficulty {dict(buckets)} | blocks {dict(sorted(sizes.items()))} | "
              f"mean chance accuracy over legal actions {rand:.2f}")


if __name__ == "__main__":
    main()
