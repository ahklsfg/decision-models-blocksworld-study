"""Capability check: can reasoning effort be controlled for the generator on OpenCode Go?

OpenCode Go documents no reasoning parameter (checked 2026-11-14). DeepSeek's own API documents
`reasoning_effort` (none / low / high / max) and `thinking: {"type": "enabled" | "disabled"}`.
An accepted request proves nothing: the backend may ignore the field. So this script sends the
SAME direct-decision prompt for ONE development state under each configuration, several times,
and records what actually came back (reasoning tokens, completion tokens, latency, answer).

Nothing is cached and nothing is retried on a rejected request; every call is appended to
results/live/reasoning_probe.jsonl. Uses OpenCode Go only (no OpenRouter spending).
Low reasoning and disabled reasoning are different configurations and are reported separately.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)

from src.config import ROOT, load_config
from src.environments.dataset import load_jsonl
from src.experiments.candidate_generation import direct_once
from src.providers.opencode_go import make_opencode_backend

CONFIGS = {
    "default": {},                                         # what every run so far has used: nothing sent
    "effort_high": {"reasoning_effort": "high"},          # documented DeepSeek default, sent explicitly
    "effort_low": {"reasoning_effort": "low"},
    "effort_none": {"reasoning_effort": "none"},          # documented as "disables thinking"
    "thinking_disabled": {"thinking": {"type": "disabled"}},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="devhard-010")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    args = ap.parse_args()
    cfg = load_config()
    if not cfg.enable_live_api_calls:
        sys.exit("ENABLE_LIVE_API_CALLS is not true in .env; this check needs live calls.")
    task = {t["task_id"]: t for t in load_jsonl(ROOT / "data" / "development_hard.jsonl")}[args.task]
    shared = ROOT / "results" / "live"
    out = shared / "reasoning_probe.jsonl"
    print(f"task {task['task_id']}  state {task['state_text']}  goal {task['goal_text']}  optimal {task['optimal_actions']}")
    for rep in range(1, args.repeats + 1):        # interleave configurations so drift over time is not confused with the setting
        for name in args.configs.split(","):
            chat = make_opencode_backend(cfg, cfg.generator_model, shared)
            chat.extra_payload = dict(CONFIGS[name])
            started = time.strftime("%Y-%m-%dT%H:%M:%S")
            record, error = direct_once(task, chat, cfg)
            row = {"time": started, "config": name, "sent": CONFIGS[name], "repeat": rep, "task_id": task["task_id"],
                   "model_requested": cfg.generator_model, "error": error}
            if record:
                usage = record.get("usage") or {}
                row.update({
                    "model_returned": record.get("model"),
                    "provider": record.get("provider"), "finish_reason": record.get("finish_reason"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
                    "answer_chars": len(record.get("raw_response") or ""),
                    "list_cost": (usage.get("opencode") or {}).get("list_cost"),
                    "latency_s": record.get("latency_s"), "valid": record.get("valid"), "action": record.get("action"),
                    "correct": record.get("correct"), "regret": record.get("regret"), "record": record,
                })
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            shown = {k: row.get(k) for k in ("reasoning_tokens", "completion_tokens", "answer_chars", "latency_s", "finish_reason",
                                             "valid", "action", "correct", "model_returned")}
            print(f"  {time.strftime('%H:%M:%S')} rep={rep} {name:<18} " + (f"ERROR {str(error)[:300]}" if error else json.dumps(shown)))
    print(f"log: {out}")


if __name__ == "__main__":
    main()
