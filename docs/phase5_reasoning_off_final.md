# Phase 5 report: reasoning on versus reasoning off (final exploratory test, 2026-11-14)

Development-only, 12 hard states, one sample per call. Exploratory; nothing here is confirmatory.
Held-out data and closed loop untouched. No new models, benchmarks or prompt variants were added.
The contrast is **reasoning on versus reasoning off** (`thinking: {"type": "disabled"}`), not high versus low.

## 1. Result in one paragraph

Disabling reasoning lowered DeepSeek's direct accuracy from 12/12 to 8/12, so there was a real gap to recover. No hybrid system recovered any of it. Every candidate-plus-selector system scored at or below the cheap direct baseline (best: 7/12, by DeepSeek selecting from its own candidates), and Jev, Gemini and the logprob judge were all worse than that. Two things caused it: the reasoning-off generator failed to propose an optimal move in 4 of 12 states (a generation bottleneck, in almost exactly the states where the direct answer was wrong), and where an optimal move was in the pool the external selectors chose it less often than DeepSeek did. By the criteria fixed in advance this is **Outcome 2 and Outcome 3 together**. Under the agreed stopping rule, this is the stopping point for this project.

## 2. Direct baselines

| System | Optimal | Mean regret | Invalid | Constructive states | Reasoning tokens | Completion tokens | Latency (12 calls) | List-price cost |
|---|---|---|---|---|---|---|---|---|
| A. Reasoning on (existing) | 12/12 | 0.00 | 0 | 6/6 | 68,895 | 69,026 | 833 s | $0.0419 |
| B. Reasoning off | 8/12 | 0.33 | 0 | 2/6 | 0 | 120 | 31 s | $0.0005 |

- Reasoning was off in every reasoning-off call of the whole experiment: 152 calls, 0 with any reasoning tokens, all served as `deepseek-v4.1-flash` with the same setting recorded.
- B answered "move X to table" in 10 of 12 states. It was right on all 6 mixed states and wrong on 4 of the 6 constructive states, where the table move is the tempting wrong default. All four errors cost one extra move.
- Gap A − B = 4 states, so gap recovery is reported (threshold: 3).

## 3. Reasoning-off candidate pools

| | Original prompt | Diverse prompt | (reference) reasoning-on original | (reference) reasoning-on diverse |
|---|---|---|---|---|
| Proposed candidates | 48 | 48 | 16 | 48 |
| Legal / illegal / duplicate | 32 / 16 / 0 | 38 / 10 / 0 | 16 / 0 / 0 | 48 / 0 / 0 |
| Legal candidates per state | 2.67 | 3.17 | 1.33 | 4.00 |
| Optimal candidates per state | 0.75 | 0.75 | 1.25 | 1.33 |
| States with an optimal candidate (oracle) | 8/12 | 8/12 | 12/12 | 12/12 |
| Random-selection accuracy | 0.35 | 0.27 | 0.96 | 0.33 |
| Pools with both optimal and suboptimal moves | 7/12 | 8/12 | 1/12 | 12/12 |
| Pools containing a trap move | 5/12 | 8/12 | 0/12 | 9/12 |
| Generation latency, tokens, list cost | 41 s, 360 out, $0.0007 | 55 s, 360 out, $0.0008 | 874 s, 73k out, $0.044 | 1,471 s, 127k out, $0.077 |

- Without reasoning the generator proposes illegal moves often (33% and 21% of proposals), where the reasoning-on generator proposed none.
- **Generation bottleneck:** the optimal move is missing in 4 of 12 pools for both prompts. For the original prompt these are exactly the four states B got wrong. For the diverse prompt it is three of those four plus one state B got right.
- So the model does not "know the move but fail to pick it". Where it fails to choose the right move it mostly also fails to propose it. The best any selector could reach is 8/12, the same as B.
- Without reasoning, the original prompt no longer preselects: it returns mixed pools in 7 of 12 states.

## 4. Systems on identical pools

Complete-system results count all 12 states; an empty pool or missing answer would count as wrong (none occurred). One original-prompt pool had a single candidate; it was taken without an API call for every evaluator and is marked forced (16 forced records: 4 evaluators, 4 conditions).

### Original-prompt pool (random 4.2/12, oracle 8/12)

| System | No lookahead | Exact | Reasoning-off LLM lookahead | Reasoning-on LLM lookahead (reference) | Non-trivial pools, no lookahead |
|---|---|---|---|---|---|
| C. DeepSeek off, self-select | 6/12 (one answer truncated) | 6/12 | 7/12 | 6/12 | 5/11 |
| D. Jev | 2/12 | 4/12 | 4/12 | 4/12 | 1/11 |
| E. Gemini | 6/12 | 5/12 | 4/12 | 4/12 | 5/11 |
| F. Logprob | 4/12 | 5/12 | 5/12 | 4/12 | 3/11 |

### Diverse-prompt pool (random 3.2/12, oracle 8/12)

| System | No lookahead | Exact | Reasoning-off LLM lookahead | Reasoning-on LLM lookahead (reference) |
|---|---|---|---|---|
| C. DeepSeek off, self-select | 7/12 | 6/12 | 6/12 | 6/12 |
| D. Jev | 3/12 | 3/12 | 3/12 | 3/12 |
| E. Gemini | 4/12 | 5/12 | 5/12 | 5/12 |
| F. Logprob | 2/12 | 1/12 | 1/12 | 1/12 |

All 12 diverse pools are non-trivial, so the complete-system and evaluator-only figures coincide there.

Reference points: A = 12/12, B = 8/12.

- **Against B (cheap direct answer):** every hybrid is worse. Differences range from −1 to −7 states.
- **Gap recovery:** negative for every system and condition (from −25% to −175%). Nothing recovers any part of the 4-state gap.
- **Primary comparison, C versus D, E, F on identical pools (no lookahead, diverse pool):** C alone right versus the other alone right: Jev 4 to 0, Gemini 4 to 1, logprob 5 to 0. On the original pool: Jev 4 to 0, Gemini 2 to 2, logprob 3 to 1. No external selector beats DeepSeek's own reasoning-off selection; Gemini ties it on one pool and is behind on the other.
- **Selection headroom existed and was not used:** the oracle is 8/12; Jev, Gemini and logprob reached 1 to 6. Jev was below random on the original pool without lookahead (2/12 against 4.2).
- **Lookahead did not help** any system by more than one or two states in either direction, which is within the noise seen earlier.
- One recovery did happen: in the diverse pool, state devhard-011 (wrong in B) was answered correctly by C and by Jev. It was offset by losses elsewhere.

A note on C: with reasoning off, the evaluation prompt still lets the model write out its thinking before "ANSWER:". C produced 675 visible output tokens per decision on average and took about 10 s per call. It has zero hidden reasoning tokens but is not a one-token decision.

One C answer (devhard-004, original pool, no lookahead) ran to 8,192 output tokens, the provider's default limit when reasoning is off, and was cut off before giving an answer. It is kept as a failure and counted as wrong in C's 6/12. No limit was sent by this project; the reasoning-on runs were not affected because the provider's default there is far higher.

## 5. Lookahead from the reasoning-off model

| Predictions written by | Pool | Moves | Correct | States fully correct |
|---|---|---|---|---|
| DeepSeek, reasoning off | original | 32 | 31 | 11/12 |
| DeepSeek, reasoning off | diverse | 38 | 36 | 11/12 |
| DeepSeek, reasoning on (reference, newly generated for these pools) | original | 32 | 32 | 12/12 |
| DeepSeek, reasoning on (reference) | diverse | 38 | 38 | 12/12 |

Natural errors finally appeared, but only 3 wrong states in 70 predictions, in one state per pool. The wrong predictions were for devhard-005 (original pool, one move) and devhard-003 (diverse pool, two moves given the same wrong state). Both cases were misleading (a worse move looked at least as good as the best). In both, every evaluator was already wrong with exact lookahead and stayed wrong; one evaluator moved to a different wrong move. Two cases cannot show whether evaluators correct, ignore or follow natural errors. Next-state prediction in Blocksworld is too easy, even without reasoning, to study imperfect lookahead.

The reasoning-on reference predictions were generated fresh for these pools (24 short calls) because the earlier ones were written for different option lists; their cost is listed below and is not part of any cheap system.

## 6. End-to-end resources per system (all 12 states, sequential)

Candidate generation, lookahead generation and selection are all included. "Exact" lookahead needs a simulator and no model call.

| System | Optimal | Calls | Output tokens | Reasoning tokens | Sequential latency | List-price cost (Go + OpenRouter) |
|---|---|---|---|---|---|---|
| A. Reasoning on, direct | 12/12 | 12 | 69,026 | 68,895 | 833 s | $0.0419 |
| B. Reasoning off, direct | 8/12 | 12 | 120 | 0 | 31 s | $0.0005 |
| C. Off + self-select, diverse, no lookahead | 7/12 | 24 | 6,999 | 0 | 158 s | $0.0052 |
| D. Off + Jev, diverse, no lookahead | 3/12 | 24 | 830 | 0 | 63 s | $0.0011 |
| E. Off + Gemini, diverse, no lookahead | 4/12 | 24 | 360 | 0 | 64 s | $0.0012 |
| F. Off + logprob, diverse, no lookahead | 2/12 | 24 | 372 | 0 | 66 s | $0.0014 |
| E. Off + Gemini, diverse, reasoning-off lookahead | 5/12 | 36 | 1,004 | 0 | 106 s | $0.0022 |
| E. Off + Gemini, original, no lookahead | 6/12 | 23 (+1 forced) | 360 | 0 | 53 s | $0.0010 |
| Any system with reasoning-on lookahead | 1 to 6/12 | 35 to 36 | 5,000 to 14,300 | about 4,200 | 129 to 276 s | $0.004 to $0.010 |

All systems and conditions: `results/live/dev_hard_reasoning_off/summaries/systems.csv`.

- Every hybrid costs 1.8 to 19 times as much as B and takes 1.6 to 8.9 times as long, and scores lower. (Corrected 2026-12-27; the first version said two to ten times and two to five times.) B dominates all of them on both axes.
- A costs about 80 times more than B and takes about 27 times longer, for 4 more correct states out of 12. That trade-off is between A and B only; no hybrid sits between them.
- Jev and Gemini are individually fast (about 0.7 s per call), but the complete system is not better on the performance-cost trade-off. No efficiency claim is supported.

## 7. Interpretation against the predefined outcomes

| Outcome | Verdict |
|---|---|
| 1. Insufficient headroom | No. B is 8/12; the gap is 4 states. |
| 2. Generation bottleneck | **Yes.** Optimal move missing in 4/12 reasoning-off pools, mostly the same states B gets wrong; pool oracle equals B. |
| 3. Selection failure | **Yes.** Where the optimal move is in the pool, Jev and Gemini select it no better than DeepSeek without reasoning, and usually worse. |
| 4. External evaluation helps, specialisation not needed | No. Neither the logprob judge nor the LLM self-evaluator improved on B. |
| 5. Promising hybrid recovery | No. Gap recovery is negative everywhere; cost and latency are higher than B. |

Taken with the earlier phases:

- With reasoning on, the generator is already perfect here, so a selector has nothing to add.
- With reasoning off, the generator loses the right move at the proposal stage, and the selectors cannot find it when it is there.
- The specialised decision models were at or near chance on hard states in every setting tested (full-reasoning diverse pools, legal pools, reasoning-off pools).

This does not show that every hybrid architecture fails. It does show that in this environment, with these models, there is no empirical support for the capability claim or the efficiency claim.

## 8. Limitations

- 12 development states, one sample per call. Candidate generation ran at temperature 0.7 as in every earlier run, so pools would differ on a rerun; with reasoning on the provider ignores temperature, with reasoning off it applies.
- The gap (4 states) and every difference between systems are small counts. The direction is consistent across both pools and all four lookahead conditions, which is the main reason to trust it.
- One environment, one generator, one provider.
- F is the same DeepSeek model without reasoning, served by another provider (Cohere, fp8) with a one-token answer. It is not an independent specialised model.
- Corrupted-lookahead conditions were not run in this phase (not requested).

## 9. Budget and code

- **OpenRouter:** $0.064153 counted of the $0.90 limit; this phase added $0.0092 (276 decision-model and logprob calls taking 259 s in total, no failures, no rejected Gemini calls).
- **OpenCode Go** this phase: 152 reasoning-off calls (64,167 output tokens, almost all from C's written-out answers; 1,111 s; $0.044 list) and 24 reasoning-on lookahead calls (9,616 output tokens, $0.007 list). Subscription usage, not zero cost.
- **Singleton pools:** a pool with one legal candidate is now taken by the controller without an API call, for every evaluator, and recorded with `forced: true`. Forced selections are scored like any other in complete-system results and excluded from evaluator-only results.
- **New:** `--reasoning off` and `--lookahead-sources` in `scripts/run_pilot.py` (results go to a separate `<split>_reasoning_off/` folder; the cache key includes the reasoning setting), `scripts/analyze_reasoning_off.py`, `scripts/probe_reasoning.py`.
- No prompt changed; `PROMPT_VERSION` is still v1. 93 tests pass (2 added: forced selection, reasoning-off fingerprint).
- Existing reasoning-on results were reused, not rerun.
