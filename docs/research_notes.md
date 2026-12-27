# Research notes

## API facts verified on 2026-11-12 (re-check before relying on them)

OpenCode Go (https://opencode.ai/docs/console/go/)
- Chat completions: `https://opencode.ai/inference/go/openai/v1/chat/completions`
- Model list endpoint: `https://opencode.ai/inference/go/v1/models`
- Model ids include `deepseek-v4.1-flash`, `deepseek-v4-pro`, `glm-5.3-flash`, `glm-5.3`
- Limits are monthly dollar amounts per model, with a 5-hour window at 20% and
  a weekly window at 50% of the monthly limit
- Overage is the "Extra Usage" toggle; keep it off
- Intended for coding-agent traffic; clients should use their own user agent
  and a stable `x-opencode-session` header
- logprobs, temperature and response_format support: not documented

OpenRouter Decisions API (https://openrouter.ai/blog/insights/what-is-jev/)
- `POST https://openrouter.ai/api/alpha/decisions`
- Request: `model`, `state`, `questions{id: {type, instructions, criteria}}`
- Choice answer: `choice`, `probabilities`, `confidence`
- `usage`: `input_tokens`, `output_tokens`, `cost`
- `typesafe/jev-1.14`: $0.042 per million input tokens, output free
- Limits: 64k tokens per request, 32k for state plus any one question;
  long-context mode switches on automatically above about 32,000 bytes and is
  described as slower and less accurate (pilot requests are about 1.5 KB)
- Other decision models listed there include `perplexity/pplx-decider-v1.1-27b`
  ($0.02 per million) and `inception/mercury-decide`
- The endpoint is in an `alpha` path, so the schema may change

Not verified: whether the Decisions API accepts provider-routing options;
whether OpenCode Go returns logprobs; current prices of any chat model.

## Closest prior work (read the originals before citing)

- Code Owns the Simulation, Jev Owns the Evaluation: https://arxiv.org/html/2610.01834
  Code-supplied lookahead makes Jev a strong controller; Lookahead written by a separate LLM was not tested; the paper does test
  writing Jev's own predictions back into the prompt (corrected 2026-12-27).
- Good Judgment, Bad Advice: https://arxiv.org/abs/2610.24649
  Fixed-option gating on Terminal-Bench; no success gain, higher cost.
- REFLEX with Jev: https://arxiv.org/html/2609.26532v1
- LLM-as-Jev / LLM2Jev: https://arxiv.org/abs/2610.02076
  Ordinary LLMs read through token probabilities behave like decision models,
  which is why the logprob baseline matters.
- Jev vs. LLMs as Rubric Judges: https://arxiv.org/html/2609.29769v1
- Variation in Verification: https://arxiv.org/abs/2509.17995
- RAP (LLM as world model with search): Hao et al., 2023

## Log

Use this section for dated notes: what was run, what changed, what was frozen.

### 2026-11-13: smoke tests, second decision model, first dev batch (invalid: truncation)

Environment: Python 3.13.2 (3.11 not installed). Tests: 80 pass (75 original + 5 new).

Smoke tests
- OpenCode Go `deepseek-v4.1-flash`: works after the owner switched to a key with
  global region access (first key: HTTP 400, region restricted). Logprobs: not
  supported ("logprobs are not supported by the cell router yet").
- `typesafe/jev-1.14` served as `typesafe/jev-1.14-20261014`. Two identical smoke
  requests returned B (0.57) and then A (0.56): answers are not deterministic.
- `google/gemini-decision-1` served as `google/gemini-decision-1-20261111` by Google
  AI Studio, $0.10 per million input tokens. Same Decisions API envelope as Jev; the
  existing adapter is reused with a different model id and price.
  Difference: `confidence` is the top probability for Gemini but a chance-normalised
  score for Jev, so the analysis now uses the probability of the selected option.
- Logprob judge via OpenRouter `deepseek/deepseek-v4.1-flash`, reasoning effort
  `none`, `require_parameters`: CoreWeave listed logprobs but returned none; Cohere
  returned them (99.2% of first-token mass on valid labels, 0 reasoning tokens).
  The judge is pinned to `cohere/fp8` with fallbacks off. It is a different host and
  quantisation from the OpenCode Go generator.

Code changes (no prompt changed, `PROMPT_VERSION` still `v1`)
- `gemini` evaluator; `--only` option and `results/live/smoke_log.jsonl` in the smoke script
- OpenRouter logprob routing (`OPENROUTER_LOGPROB_PROVIDER`, reasoning off)
- `finish_reason` and reasoning tokens stored on every chat record
- analysis: calibration from the selected option's probability; new columns
  `n_correct`, `accuracy_parsed`, `best_in_pool_accuracy`, `mean_regret_vs_pool_best`,
  `truncated_rate`, `low_mass_rate`, `reasoning_tokens`

Dev batch, 5 states, `llm,jev,gemini,logprob`: NOT usable.
- All 15 DeepSeek calls ended with `finish_reason=length` and empty content: the
  whole token limit was spent on reasoning (candidates 300/300, direct 200/200,
  LLM evaluator 800/800). Result: 5 of 5 candidate pools empty, 5 of 5 direct answers
  invalid, 5 of 5 LLM-evaluator answers unparsed. No LLM-pool or lookahead condition ran.
- Only the `legal` pool without lookahead ran for the decision models (n=5, a
  diagnostic only): Jev 2 of 5 optimal, Gemini 3 of 5, random expectation 0.33.
- Logprob baseline did not run: its start-of-run probe hit a TLS failure and the
  runner treated that as "unavailable".
- TLS: local antivirus HTTPS scanning intercepts about one in three connections to
  openrouter.ai on this PC. Python rejects those connections before anything is sent.
  4 logprob attempts failed this way and were charged to the ledger at their estimate.
- Ledger: $0.001063, of which $0.000377 is billed and $0.000687 is estimates for
  the 4 failed attempts. OpenCode Go: 15 requests, 4,423 prompt and 6,500 completion
  tokens (all reasoning), list cost about $0.0046.
- Nothing was changed after seeing this; waiting for the owner's decision on limits.

### 2026-11-13 (later): limits removed, dev batch rerun (5 states)

Owner's decision: no `max_tokens` on OpenCode Go calls, reasoning on; logprob judge
keeps its 1-token limit. Full report: `docs/phase2_dev_report.md`.

- Changes: no token limit sent; cache key hashes the exact prompt and every inference
  setting; `status` and `inference` on each record; connection-level retries (max 3);
  logprob probe separates "unsupported" from "could not connect"; logprob settings
  stored in `.env`; `p_selected`, `p_optimal_total`, `best_in_pool`; per-request
  progress lines. Tests: 86 pass. Prompts unchanged (`v1`).
- Bug fixed: LLM lookahead predictions were compared as strings, so the same state
  with stacks in another order counted as wrong. Now compared as states.
- Archived intact: `dev_archive_v1_truncated_2026-11-13`,
  `dev_archive_1state_validation_2026-11-13`.
- Result: 50 of 50 DeepSeek calls complete, none truncated. 13 of 13 generated
  candidates optimal, direct 5 of 5 optimal, LLM lookahead 13 of 13 correct. Every
  LLM-pool condition is 5 of 5 for all evaluators (random is also 1.0); `swap` had
  nothing to swap. Legal pool, no lookahead: llm 5/5, logprob 4/5, gemini 3/5, jev 2/5.
- Usage: OpenCode Go 50 requests, 408k completion tokens (407k reasoning), 73 minutes,
  $0.247 list. OpenRouter ledger $0.005736 ($0.005049 billed).
- Not frozen. Held-out and closed loop not started. Open decision: the LLM pool has
  no headroom, so the held-out design needs to change (legal-pool lookahead, harder
  instances, or more dev states first).

### 2026-11-14: headroom diagnostics (legal-pool lookahead, hard set, 20-state fast diagnostic)

Full write-up: `docs/phase3_headroom_report.md`. Development only; nothing confirmatory.

- New, separate material: `data/development_hard.jsonl` (12 states, 7 blocks, rules in `src/environments/hard_dataset.py`) and the
  `llm_diverse` candidate condition (`prompts/generate_candidates_diverse.txt`). Original prompts unchanged, `PROMPT_VERSION` still v1.
- DeepSeek (unrestricted reasoning) was optimal everywhere: 12/12 direct and 12/12 selecting on the hard set; 5/5 on legal pools under
  every lookahead condition, including fully corrupted. No generation or selection headroom for it in Blocksworld up to 7 blocks.
- Original candidate prompt preselects: 1.33 candidates per hard state, 94% optimal, 1/12 mixed pools. Diverse prompt: 4 candidates,
  33% optimal, 12/12 mixed, optimal move always present, trap move in 9/12. It cost more reasoning (10.5k vs 6.1k tokens per call).
- One-pass evaluators on 20 legal pools (first 5 already examined, other 15 new; not 20 independent fresh cases), optimal picks:
  none / exact / swap = Jev 13 / 10 / 5, Gemini 9 / 14 / 4, logprob 9 / 11 / 5. Chance 0.31.
  Misleading corruption hurts all three; irrelevant corruption does not. Gemini exact vs none: 6 fixed, 1 broken (sign test p about 0.13).
- LLM lookahead was 120/120 correct, so no real prediction error has been observed. Noise floor: when the same states were written with
  stacks in a different order (16 of 20 prompts), Jev changed its pick in 6, Gemini in 3, logprob in 1.
- Analysis additions: four-way decision transitions, evidence classes (clean / irrelevant / misleading), `transition_cases.csv`,
  `analyze_results.py --skip N --tag NAME` for subsets. 91 tests pass.
- Budget: OpenRouter ledger $0.0232 of $0.90. OpenCode Go this session: about 110 DeepSeek calls, about 0.8M completion tokens,
  about $0.48 at list price (subscription usage, not zero cost). At most one OpenRouter-spending process runs at a time.
- Not started: low-reasoning-effort experiment (owner asked to hold), held-out evaluation, closed loop.

### 2026-11-14 (later): decision models on hard pools; reasoning-control check

Full write-up: `docs/phase4_hard_pools_and_reasoning_control.md`. Development only.

- Jev, Gemini and the logprob judge on the existing 12 hard-state pools (no regeneration). Diverse pool (chance 4/12): 2 to 5 of 12 in
  every condition. Legal pool (chance about 2/12): Jev 0 to 3, Gemini 0 to 5, logprob 2/12 without and 7/12 with exact lookahead.
  Full-reasoning DeepSeek was 12/12 on the diverse pools. Trap moves were chosen in about 4 of 9 diverse pools that contained one.
- API fact (2026-11-14): the Decisions endpoint rejects a Gemini question with one choice (HTTP 400, needs 2 to 255). 8 hard original
  pools have one candidate; 48 rejections are logged in `results/live/dev_hard/errors.jsonl` and charged at estimates in the ledger.
  Rerunning that combination would be rejected and charged again.
- Reasoning control on OpenCode Go (not documented there; fields taken from DeepSeek's API docs; `scripts/probe_reasoning.py`,
  log `results/live/reasoning_probe.jsonl`, one state, 2 repeats): `thinking: {"type": "disabled"}` and `reasoning_effort: "none"`
  give 0 reasoning tokens and about 2 s; `reasoning_effort: "low"` is accepted but reasoning tokens stay in the default range
  (6.7k and 10.5k vs 5.4k and 11.7k default). So the controllable contrast is reasoning on vs off, not low vs high.
- OpenRouter lists `reasoning` / `reasoning_effort` for all 37 endpoints of the model; not tested (would cost about $0.03 and would
  change the generator's provider).
- Proposed, not started: reasoning-disabled experiment on the 12 hard states (see the report, section 4).
- OpenRouter ledger: $0.0550 of $0.90.

### 2026-11-14 (final): reasoning on versus reasoning off; stopping point

Full write-up: `docs/phase5_reasoning_off_final.md`. Development only, 12 hard states, exploratory.

- Contrast is reasoning on vs off (`thinking: {"type": "disabled"}` on OpenCode Go), not high vs low. 152 reasoning-off calls,
  0 with reasoning tokens. Run with `run_pilot.py --split dev_hard --reasoning off`; results in `results/live/dev_hard_reasoning_off/`;
  analysis with `scripts/analyze_reasoning_off.py`.
- Direct: reasoning on 12/12 (existing), reasoning off 8/12 (31 s and $0.0005 list for 12 calls vs 833 s and $0.042). Off fails on
  constructive states by answering "to table".
- Reasoning-off pools: optimal move present in 8/12 for both prompts (generation bottleneck; mostly the states the direct answer misses);
  33% and 21% of proposed moves illegal.
- Systems (no lookahead; original / diverse pool): self-select 6 / 7, Jev 2 / 3, Gemini 6 / 4, logprob 4 / 2, out of 12.
  Nothing reaches the reasoning-off direct answer (8/12); gap recovery negative everywhere; hybrids cost more and take longer than it.
- Reasoning-off lookahead: 67 of 70 predicted states correct; too few natural errors to study.
- API fact: with reasoning off the provider's default output limit is 8,192 tokens; one self-selection answer hit it and is kept as a failure.
- Singleton pools are now forced selections without an API call (`forced: true`), for every evaluator. 93 tests pass.
- Predefined outcome: generation bottleneck plus selection failure. Per the owner's stopping rule this ends the Blocksworld pilot:
  no empirical support here for the capability or the efficiency claim. Held-out set and closed loop were never run.
- OpenRouter ledger at the end: $0.0642 of $0.90.

### 2026-12-27: write-up and correction pass

- `STUDY.md` written from the raw records; `scripts/reproduce_study.py` recomputes its numbers and `scripts/make_figures.py` draws its figures.
  No model was called and no raw record was changed.
- Prose corrected in earlier reports: Phase 5 hybrid cost is 1.8 to 19 times B (not two to ten) and time 1.6 to 8.9 times (not two to five),
  and every hybrid is strictly worse than B (not "equal or worse"); Phase 4 made 675 successful OpenRouter calls (699 included 24 earlier
  DeepSeek selections); the prior-work note on arXiv 2610.01834 above.
- The gap between reasoning on and off (12/12 vs 8/12) has a sign-test p of 0.125, so it is not statistically established.
- Wording about account ownership and local software was made neutral. The client session identifier file is not published.
