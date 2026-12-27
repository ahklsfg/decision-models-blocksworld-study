"""API smoke test: one generator call, one decision call per decision model, optional logprob probe.

Offline by default. Live calls need BOTH:  --live  and  ENABLE_LIVE_API_CALLS=true in .env

  --only gemini            just the Gemini Decision call (does not repeat the others)
  --only logprob           just the configured logprob backend (not the judge backend)
  --only generator,jev     any comma-separated subset of: generator, jev, gemini, judge-logprob, logprob

Every live result is appended to results/live/smoke_log.jsonl (no secrets).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)  # show progress live, also when output is redirected

from src.config import ROOT, load_config
from src.experiments.factory import build_backends
from src.experiments.smoke_test import probe_logprobs, smoke_chat, smoke_decision
from src.providers.openrouter_decisions import model_mismatch
from src.schemas import ProviderUnavailable
from src.utils.budget import BudgetExceeded

CHECKS = ["generator", "jev", "gemini", "judge-logprob", "logprob"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--skip-decision", action="store_true", help="do not call the paid decision models")
    ap.add_argument("--probe-logprobs", action="store_true", help="also test logprob support on the judge backend")
    ap.add_argument("--only", default=None, help="comma-separated subset of: " + ", ".join(CHECKS))
    args = ap.parse_args()
    if args.only:
        checks = args.only.split(",")
        unknown = [c for c in checks if c not in CHECKS]
        if unknown:
            sys.exit(f"unknown check(s): {unknown}; choose from {CHECKS}")
    else:
        checks = ["generator"] + ([] if args.skip_decision else ["jev", "gemini"]) + (["judge-logprob", "logprob"] if args.probe_logprobs else [])

    cfg = load_config()
    b = build_backends(cfg, args.live)
    print("MODE:", "LIVE" if b.live else "OFFLINE (mock backends, no network, no spending)")
    for note in b.notes:
        print("NOTE:", note)

    def show(title, data):
        print(f"\n== {title} ==")
        print(json.dumps(data, indent=2, default=str))
        if b.live:
            log = ROOT / "results" / "live" / "smoke_log.jsonl"
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "check": title, "result": data}, default=str) + "\n")

    try:
        if "generator" in checks:
            show("generator", smoke_chat(b.generator))
        if "jev" in checks:
            show("decision model (jev)", smoke_decision(b.decision))
        if "gemini" in checks:
            show("decision model (gemini)", smoke_decision(b.gemini))
        if "judge-logprob" in checks:
            show("logprob probe (judge backend)", probe_logprobs(b.judge))
        if "logprob" in checks:
            if b.logprob_chat is None:
                print("\nlogprob backend: not configured (ENABLE_LOGPROB_JUDGE is not true, or model/key missing).")
            elif b.logprob_chat is b.judge and "judge-logprob" in checks:
                pass  # same backend, already probed
            else:
                probe = probe_logprobs(b.logprob_chat)
                probe["model_mismatch"] = model_mismatch(b.logprob_chat.model, probe.get("model_returned") or "")
                show("logprob probe (configured logprob backend)", probe)
    except (BudgetExceeded, ProviderUnavailable) as exc:
        print("STOPPED:", exc)
    if b.budget is not None:
        print(f"\nOpenRouter ledger: spent ${b.budget.spent():.6f} of limit ${b.budget.limit:.2f} "
              f"(max ${b.budget.max_usd:.2f}, reserve ${b.budget.reserve_usd:.2f})")


if __name__ == "__main__":
    main()
