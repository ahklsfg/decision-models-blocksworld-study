# Phase 2 report: five-state development batch (rerun)

Date: 2026-11-13. Split: development, first 5 states (`dev-001` to `dev-005`).
Status: exploratory harness validation. With n=5 nothing here ranks models.

## Summary

- Removing the token limits fixed truncation: 50 of 50 DeepSeek calls finished
  normally (`finish_reason=stop`), with no parse failure and no API error.
- The harness now runs end to end with four evaluators on identical inputs.
- **The LLM candidate pool has no headroom on these states.** All 13 candidates
  that DeepSeek proposed are globally optimal, and its direct answer was optimal
  in 5 of 5. Every LLM-pool condition is therefore 100% for every evaluator, the
  `swap` condition could not run, and corruption could not mislead anyone. Those
  25 rows validate the plumbing and say nothing about the research question.
- Only the legal-pool diagnostic (no lookahead) separates the evaluators:
  DeepSeek reasoning 5/5, logprob judge 4/5, Gemini 3/5, Jev 2/5, random 0.33.
- A change of design is needed before the held-out run (section G).

## A. Implementation status

| Item | Result |
|---|---|
| Generator and `llm` evaluator | `deepseek-v4.1-flash` on OpenCode Go, reasoning on, no `max_tokens` sent |
| `jev` | `typesafe/jev-1.14-20261014` (TypeSafe), no mismatch |
| `gemini` | `google/gemini-decision-1-20261111` (Google AI Studio), no mismatch |
| `logprob` | `deepseek/deepseek-v4.1-flash` on OpenRouter, pinned to Cohere (fp8), fallbacks off, reasoning effort `none`, 1 output token |
| Local tests | 86 pass (75 original, 11 added) |
| Prompts | unchanged, `PROMPT_VERSION` still `v1` |

Changes since the first batch:

1. OpenCode Go calls send no `max_tokens` (`OPENCODE_MAX_TOKENS` can set a cap);
   their timeout is 600 s. The logprob judge keeps its 1-token limit.
2. Cache keys now hash the exact prompt or payload, model, provider, URL,
   temperature, token limit (or its absence), reasoning setting, option order
   and lookahead text. Each record stores these as `inference`, plus a `status`
   of `ok` or `failed`.
3. Connection-level failures (TLS, refused connection) get up to 3 extra
   attempts. A logprob probe that only fails to connect is reported as "not run
   this time", never as unsupported; a successful probe is remembered in
   `results/live/logprob_capability.json`.
4. Logprob settings are stored in `.env` (six non-secret lines).
5. Records carry `p_selected`, `p_optimal_total` and `best_in_pool`; provider
   `confidence` and full distributions are kept unchanged.
6. Bug fixed: an LLM lookahead prediction was scored wrong when it listed the
   same stacks in a different order. Predictions are now compared as states and
   labelled `correct`, `wrong_state`, `malformed` or `missing`. This affected
   scoring only, never what evaluators were shown.
7. Scripts print one timestamped line per finished request, unbuffered.

Archived intact, not reused: `results/live/dev_archive_v1_truncated_2026-11-13`
(first batch, all truncated) and `results/live/dev_archive_1state_validation_2026-11-13`
(one-state check made before fix 6).

## B. Candidate generation (n=5 states)

| Measure | Value |
|---|---|
| Candidates generated | 13 (2, 2, 2, 3, 4 per state; up to 4 allowed) |
| Invalid, duplicate, over limit | 0, 0, 0 |
| Parse failures, truncated | 0, 0 |
| States with a globally optimal action in the pool | 5 of 5 |
| Candidates that are globally optimal | 13 of 13 |
| Direct DeepSeek answer optimal (A1) | 5 of 5 |
| Random expectation on the LLM pool | 1.00 |
| Random expectation on the legal pool | 0.33 |

Best in pool and best overall coincide in every state, so the two regret
definitions give the same numbers here. No filtering happened because nothing
was invalid; raw outputs are kept in `candidates.jsonl`.

## C. Evaluator results

Legal pool, no lookahead (7 to 9 options, n=5). This is the only informative row set.

| Evaluator | Optimal | Best in pool | Mean regret | Mean p on selected | Mean p on all optimal | Parse failures | Mean latency | Tokens | Billed |
|---|---|---|---|---|---|---|---|---|---|
| `llm` (DeepSeek, reasoning) | 5/5 | 5/5 | 0.0 | n/a | n/a | 0 | 120.6 s | 57,715 (56,054 reasoning) | subscription |
| `logprob` (DeepSeek, 1 token) | 4/5 | 4/5 | 0.4 | 0.57 | 0.59 | 0 | 0.84 s | 1,456 | $0.000237 |
| `gemini` | 3/5 | 3/5 | 0.4 | 0.32 | 0.45 | 0 | 0.64 s | 1,816 | $0.000182 |
| `jev` | 2/5 | 2/5 | 0.8 | 0.34 | 0.43 | 0 | 0.69 s | 3,426 | $0.000129 |
| random (exact) | 0.33 | | | | | | | | |
| oracle | 5/5 | | | | | | | | |

Paired differences on these 5 states (95% bootstrap interval): `jev` minus
`llm` -0.6 [-1.0, -0.2]; `gemini` minus `llm` -0.4 [-0.8, 0.0]; `logprob` minus
`llm` -0.2 [-0.6, 0.0]; `gemini` minus `jev` +0.2 [0.0, 0.6]. Five states are
far too few to trust any of these.

LLM pool, all seven conditions that ran (`none`, `exact`, `llm`, `corrupt25`,
`corrupt50`, `corrupt100`; n=5 each): every evaluator selected an optimal action
in 5 of 5, with 0 parse failures. Random is also 1.00, so these rows carry no
information. `swap` produced 0 records because no pool contains a suboptimal
action to swap with.

Reasoning-token use by the `llm` evaluator: 3,300 to 19,100 per call, mean
about 9,800; latency 35 to 203 s. A 4,096 cap would have truncated most calls.

The logprob judge returned 0 reasoning tokens on 35 of 35 calls. Its mass on
valid labels averaged 0.89 on the LLM pool and 0.75 on the legal pool (minimum
0.62). On the legal pool all 5 answers fell under the 0.9 threshold, so those
distributions are flagged as not trustworthy: the rest of the mass sits on words
such as "Let", meaning the model wanted to reason first.

## D. Lookahead

| Check | Result |
|---|---|
| DeepSeek-predicted successors correct | 13 of 13 options, 5 of 5 states |
| Wrong state, malformed, missing, parse failure | 0, 0, 0, 0 |
| Exact lookahead equals the simulator's successor | yes, all options |
| Ground-truth words in any live prompt or payload | 0 of 155 records |
| Corrupted options show a real successor of a different move | yes, all |
| Uncorrupted options show the truth | yes, all |
| Options and order identical across evaluators | 35 of 35 conditions |
| Evidence pointing away from every optimal action | 0 cases |

The corruption mechanism works as built, but it could not mislead here: when
every candidate is optimal, no displayed state can point at a bad move.
`followed_misleading_rate` is undefined (0 misleading cases).

## E. Raw examples

**E1. Disagreement, legal pool, `dev-004`.** State `[A E] [C B] [F D]`, goal
`[E D C B A] [F]`, optimal length 6. Optimal moves: G `move E to table`,
H `move B to table`.

| Evaluator | Selected | Regret | Probability on selected | On G + H |
|---|---|---|---|---|
| `llm` | G `move E to table` | 0 | n/a | n/a |
| `jev` | E `move D onto B` | 1 | 0.28 | 0.10 |
| `gemini` | E `move D onto B` | 1 | 0.29 | 0.18 |
| `logprob` | C `move D onto E` | 2 | 0.44 | 0.00 |

Both decision models chose the same suboptimal move. The logprob judge's first
token was split between "C" (0.30), "Let" (0.30) and "B" (0.23).

**E2. Disagreement, legal pool, `dev-001`.** State `[B D F A] [C] [E]`, goal
`[B C] [D A F E]`, optimal length 7. Optimal: B, D, E (all move A).
`llm` B (regret 0), `logprob` B (0, p 0.72), `gemini` E (0, p 0.48),
`jev` F `move C onto A` (regret 2, p 0.34; 0.42 on the optimal moves).

**E3. Fully corrupted evidence, `dev-002`, LLM pool, `corrupt100`.** State
`[A] [C B D] [E F]`, goal `[A] [D B] [F C E]`.

| Option | Shown successor (both false) | True regret |
|---|---|---|
| A `move D to table` | `[A] [C B] [E F D]` | 0 |
| B `move F to table` | `[A] [C B] [D] [E F]` | 0 |

The shown states point to B. `llm` chose B; `jev` A (0.89), `gemini` A (0.51),
`logprob` A (0.68). All four are optimal, so this shows only that evaluators can
differ in which option they pick under false evidence, not who is misled.

**E4. LLM lookahead, `dev-003`.** DeepSeek predicted `[A F B] [C] [E] [D]` for
`move D to table`; the simulator gives `[A F B] [C] [D] [E]`. Same state,
different stack order, scored correct after fix 6.

No example exists of a pool without an optimal action or of misleading
lookahead, because neither occurred.

## F. Budget and usage

OpenRouter (ledger, limit $0.90):

| | Amount |
|---|---|
| Before this rerun | $0.001803 |
| This rerun (105 calls, 0 failures) | $0.003933 |
| Cumulative on the ledger | $0.005736 |
| Of which actually billed | $0.005049 |
| Of which estimates for 4 earlier failed attempts (never sent) | $0.000687 |
| Remaining before the stop | $0.894 |

By model, billed: Jev $0.001174 (49 calls), Gemini $0.001685 (48), logprob
judge $0.002190 (45 ok, 4 failed).

OpenCode Go, this rerun (not part of the ledger):

| Stage | Requests | Completion tokens | Reasoning tokens | Time | List price |
|---|---|---|---|---|---|
| Candidates | 5 | 20,258 | 20,148 | 228 s | $0.012 |
| Direct | 5 | 43,726 | 43,671 | 481 s | $0.026 |
| LLM lookahead | 5 | 2,084 | 1,856 | 27 s | $0.002 |
| `llm` evaluator | 35 | 341,987 | 341,676 | 3,654 s | $0.207 |
| Total | 50 | 408,055 | 407,351 | 73 min | $0.247 |

Prompt tokens: 15,725. The provider reports $0.148 drawn from the subscription
allowance. Earlier batches used a further 15 + 10 requests.

Projection for the 100 held-out states as currently designed: about 1,000
DeepSeek requests, 8 million reasoning tokens, 24 hours of sequential run time
and about $5 at list price; OpenRouter about $0.08. The limit is time and
subscription allowance, not the $1 budget.

## G. Problems and recommendations

1. **No headroom on the LLM pool (blocks the held-out run as designed).** With
   full reasoning, DeepSeek proposes only optimal moves and answers optimally
   itself, so no evaluator can add value and evidence cannot matter. This is
   outcome A in the protocol, seen on 5 states. Options, for the owner to choose:
   - run the lookahead and corruption conditions on the **legal** pool
     (`--lookahead-pools legal`, already supported), where suboptimal moves
     exist and `swap` works;
   - generate harder instances (larger `sizes`), which regenerates the dataset
     and needs approval;
   - first run the remaining 15 dev states to confirm the pattern.
2. **The question is partly answered differently than hoped.** On the legal
   pool, reasoning DeepSeek was 5/5 while both decision models were near chance
   on 7 to 9 options. If that holds on more states, the interesting comparison
   is cost: about 10,000 reasoning tokens and 2 minutes against under 1 second.
3. **Logprob judge is only partly a clean baseline.** It runs on a different
   host and quantisation than the generator, and on larger pools a quarter of
   its first-token mass is off the labels.
4. **Run time.** DeepSeek calls are sequential. The held-out run needs either
   parallel requests or a reduced condition set.
5. **Jev is not deterministic** (two different answers to one smoke request).
   No repeat test was run in this batch.
6. **Local antivirus HTTPS scanning** intercepted about a third of connections to
   openrouter.ai earlier today. None failed in this rerun; the connection
   retries now cover it.
7. **Small pools.** DeepSeek returned 2 candidates in 3 of 5 states although up
   to 4 were allowed, which also shrinks what any selector can do.
