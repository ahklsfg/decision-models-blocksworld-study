# Running the harness

How to set up and run the code. For the question, results and conclusions see [STUDY.md](../STUDY.md).

Environment: small deterministic Blocksworld with an exact BFS solver, so every
action has a known regret and several actions can be equally correct.

Everything runs offline by default. No request leaves your PC until you both
set `ENABLE_LIVE_API_CALLS=true` in `.env` **and** pass `--live`.

## 1. Setup (Windows, PowerShell)

```powershell
cd decision-research
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

If PowerShell blocks the activate script, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use
`.venv\Scripts\activate.bat` from cmd. CPU only; no Docker; no GPU.

## 2. Where the keys go

Open `.env` in a text editor (it is git-ignored) and fill in:

| Line | What to enter |
|---|---|
| `OPENCODE_API_KEY=` | OpenCode Go API key |
| `OPENROUTER_API_KEY=` | an OpenRouter key, ideally with its own low spending limit |

Leave everything else as is for the first run. Never paste keys into a chat.
Keys are read only in `src/config.py`, sent only in the `Authorization` header,
and never written to logs, results or the ledger (a test checks this).

**Before using OpenCode Go, read section 7.**

## 3. Run order

```powershell
# 0. offline: dataset already generated in data/; this only verifies it
python scripts/generate_dataset.py

# 1. offline dry run with mock models (free, proves the pipeline works)
python scripts/run_pilot.py --split dev --limit 5
python scripts/analyze_results.py --split dev --limit 5

# 2. set ENABLE_LIVE_API_CALLS=true in .env, then the API smoke test (3 tiny calls)
python scripts/run_smoke_test.py --live --probe-logprobs

# 3. first small live development batch (5 tasks)
python scripts/run_pilot.py --split dev --limit 5 --live --evaluators llm,jev
python scripts/analyze_results.py --split dev --limit 5 --live

# 4. full development set (20 tasks). Fix prompts here if needed, then FREEZE.
python scripts/run_pilot.py --split dev --live --evaluators llm,jev
python scripts/analyze_results.py --split dev --live

# 5. held-out pilot (100 tasks): selection first, then lookahead
python scripts/run_pilot.py --split eval --live --evaluators llm,jev --stages candidates,direct,select
python scripts/run_pilot.py --split eval --live --evaluators llm,jev --stages lookahead
python scripts/analyze_results.py --split eval --live
```

Runs are resumable: rerun the same command after an interruption. Finished
items are skipped; API errors are logged to `errors.jsonl` and retried.

If you change any file in `prompts/`, bump `PROMPT_VERSION` in
`src/experiments/common.py`. It is part of every cache key, so old results are
not silently reused. Do not change prompts after looking at `eval` results.

## 4. What gets run

| Stage | Conditions |
|---|---|
| `candidates` | generator proposes up to 4 moves; invalid and duplicate moves are counted, never repaired |
| `direct` | A1: generator picks one move directly |
| `select` | A2-A4: each evaluator picks from the LLM pool and, separately, from the full legal set |
| `lookahead` | B: same pool with evidence `exact`, `llm`, `corrupt25/50/100`, `swap` |
| `--closed-loop` | C1-C5 episodes (also needs `ENABLE_CLOSED_LOOP=true`) |

Evaluators: `llm` (may reason, ends with `ANSWER: X`), `jev` and `gemini`
(two decision models on the same Decisions API adapter: `typesafe/jev-1.14`
and `google/gemini-decision-1`), `logprob` (one constrained token,
probabilities from token logprobs). Random and oracle baselines are computed
exactly in the analysis from each pool.

Token limits (changed 2026-11-13): OpenCode Go calls (candidates, direct,
lookahead, `llm` evaluator) send **no** `max_tokens`, so DeepSeek reasons at its
full provider-defined capacity; set `OPENCODE_MAX_TOKENS` only to impose a cap.
Expect 4,000 to 20,000 reasoning tokens and 1 to 4 minutes per call. The
`logprob` judge keeps its one-token limit by design. Every record stores its
inference settings, `finish_reason`, reasoning tokens and a `status`
(`ok` or `failed`), and the cache key covers the exact prompt and every
inference setting, so changing any of them never reuses old answers.

All evaluators get the same options in the same shuffled order and the same
evidence text. Ground truth (regret, distances, optimal moves) never enters a
prompt; `tests/test_pipeline.py` scans every prompt and payload for leaks.

## 5. Budget protection (OpenRouter)

- Every paid request is checked **before** sending against
  `MAX_OPENROUTER_BUDGET_USD - OPENROUTER_BUDGET_RESERVE_USD` (default $0.90).
- The check uses the larger of a deliberately high estimate and the most
  expensive request billed so far.
- Every attempt, including failures and retries, is appended to
  `results/live/openrouter_ledger.jsonl`. Failed attempts are charged at the estimate.
- Retries are capped (`MAX_RETRIES=1`). No fallback model is ever selected.
- Connection-level failures (TLS handshake, refused connection), where nothing was
  sent, get up to 3 extra attempts. Each is still written to the ledger at its estimate.
- Expected spend: about 800 Jev calls for the full held-out run, estimated at
  roughly $0.04 in the ledger and likely less in actual billing. The $1 key
  limit on OpenRouter's side remains the final backstop.

OpenCode Go usage has no per-request price, so it is not in the ledger, but
tokens, request counts and latency are stored on every record. A full held-out
run is roughly 1,100 generator/judge requests.

## 6. Logprob baseline

Off by default. `run_smoke_test.py --probe-logprobs` tells you whether the
judge backend returns token logprobs. OpenCode Go's docs do not mention them.

- If the probe says `available: true`: set `ENABLE_LOGPROB_JUDGE=true` and add
  `logprob` to `--evaluators`.
- Current setup (2026-11-13): OpenCode Go does not support logprobs, so the judge
  runs on OpenRouter `deepseek/deepseek-v4.1-flash`, pinned to the `cohere/fp8`
  provider with fallbacks off and reasoning effort `none` (settings are in `.env`;
  see `.env.example`). Support differs per provider even when the model page
  lists it. This deployment is a different host and quantisation (fp8) from the
  OpenCode Go model used as generator and `llm` evaluator, so `logprob` vs `llm`
  differences mix "one-pass vs reasoning" with "different deployment".
- A probe that fails only with a connection or TLS error is reported as
  "not run this time", never as unsupported. A successful probe is remembered in
  `results/live/logprob_capability.json`.
- If not: the baseline is reported as unavailable and skipped. Nothing is
  invented. To use a paid endpoint instead set `LOGPROB_BACKEND=openrouter`,
  `OPENROUTER_LOGPROB_MODEL`, and both `LOGPROB_PRICE_*` values; those calls
  then count against the same $1 budget.

## 7. Read before the first live run

1. **OpenCode Go terms.** The Go docs say the plan is designed for coding agents and
   that clients should identify themselves with their own user agent. A benchmark
   harness is not coding-agent traffic, so check that your use is acceptable before
   running it. This client identifies itself honestly as a research harness. Keep
   "Extra Usage" off so nothing falls back to pay-as-you-go. Any OpenAI-compatible
   endpoint works instead: change `OPENCODE_BASE_URL`, the key and the model ids.
2. **Model ids** in `.env.example` were checked against the provider docs on
   2026-11-12. The smoke test prints the model each provider actually served;
   a served model that is not a snapshot of the requested one is flagged as
   `model_mismatch`.
3. **Reasoning mode.** The generator reasons for thousands of tokens by default and no
   token limit is sent. `--reasoning off` disables it and writes to a separate folder.

## 8. Reading the results

`results/<live|dryrun>/<dev|eval>/summaries/`:

- `candidates.csv`: invalid/duplicate rates, pool oracle accuracy (generation headroom)
- `direct.csv`: A1
- `selection.csv`: one row per pool x lookahead x evaluator. `accuracy_all_tasks`
  counts empty pools and missing answers as wrong; `accuracy_eligible` and
  `accuracy_given_optimal_in_pool` isolate the evaluator. Also regret,
  calibration (ECE, Brier), cost, latency, and for lookahead conditions
  `followed_lookahead_rate` and `followed_misleading_rate`.
- `paired.csv`: paired bootstrap differences with 95% intervals
- `lookahead_quality.csv`: accuracy of the LLM's predicted successor states
- `closed_loop.csv`: when enabled
- plots (`.png`)

Dry-run numbers come from random mock models and mean nothing.

## 9. Layout

```
src/environments/   blocksworld.py, solver.py (exact BFS), dataset.py
src/providers/      base.py (interfaces, retry, OpenAI-compatible chat),
                    opencode_go.py, openrouter_decisions.py, logprob_judge.py, mock.py
src/experiments/    candidate_generation.py, action_selection.py, lookahead.py,
                    closed_loop.py, analysis.py, smoke_test.py, factory.py, common.py
src/utils/          budget.py (ledger + guard), caching.py (resumable JSONL), textparse.py
prompts/            all prompt text
data/               development.jsonl (20), development_hard.jsonl (12), evaluation.jsonl (100, never used)
tests/              93 offline tests
docs/               protocol, phase reports, research log, figures, study_numbers.json
scripts/            dataset, pilot, probes, analysis, reproduce_study.py, make_figures.py
```

Adding a decision model (Perplexity Decider, Snap): implement
`decide(state, question, options, context)` returning a `DecisionResult`, then
wrap it in `DecisionEvaluator(model, "name")`. Nothing else changes.
