# Phase 4 report: decision models on the hard pools, and reasoning control (2026-11-14)

Development-only, exploratory, 12 states. Held-out data and closed loop untouched. Existing full-reasoning results were reused, not rerun.

## 1. Short answers

1. **On the hard states the one-pass decision models select at about chance** on the pools that matter (diverse and full legal), with or without lookahead. Full-reasoning DeepSeek was 12/12 on the same diverse pools. The candidate headroom is there; the decision models do not exploit it.
2. **One exception:** the logprob judge with exact (or LLM-written) lookahead on the full legal pool reached 7/12, against chance 0.18, and 6/6 on the constructive states.
3. **Reasoning control on OpenCode Go is on/off, not graded.** Switching reasoning off works and is measurable (0 reasoning tokens, about 2 s). `reasoning_effort: "low"` is accepted but did not reduce reasoning. So a "low reasoning" condition is not available on the current provider; a "reasoning disabled" condition is.
4. With reasoning disabled, DeepSeek still answered the one probe state optimally (2 of 2 calls). One state says nothing about accuracy; it only shows the configuration returns valid answers.

## 2. Decision models on the 12 hard-state pools

Existing pools were reused; no candidates were regenerated. Cells are optimal picks / states. In every pool an optimal move is present, so "best in pool" equals "optimal" throughout and is not listed separately.

### Original-prompt pool (chance 0.96, not informative)

| Evaluator | none | exact | LLM | corrupt 25 | corrupt 50 | corrupt 100 |
|---|---|---|---|---|---|---|
| DeepSeek full reasoning | 12/12 | not run | not run | not run | not run | not run |
| Jev | 12/12 | 12/12 | 12/12 | 11/12 | 12/12 | 12/12 |
| Gemini | 4/4 | 4/4 | 4/4 | 3/4 | 4/4 | 4/4 |
| Logprob | 11/12 | 11/12 | 11/12 | 11/12 | 12/12 | 11/12 |

Gemini has only 4 states here: the Decisions endpoint rejects a question with a single choice (HTTP 400, "needs between 2 and 255 choices"), and 8 of these pools hold one candidate. Those 48 rejected calls are recorded as failures, not dropped. Swap applies to one state only (one mixed pool).

### Diverse-prompt pool (4 candidates, chance 0.33)

| Evaluator | none | exact | LLM | corrupt 25 | corrupt 50 | corrupt 100 | swap |
|---|---|---|---|---|---|---|---|
| DeepSeek full reasoning | 12/12 | not run | not run | not run | not run | not run | not run |
| Jev | 3/12 | 3/12 | 3/12 | 4/12 | 4/12 | 4/12 | 2/12 |
| Gemini | 2/12 | 4/12 | 2/12 | 5/12 | 2/12 | 4/12 | 2/12 |
| Logprob | 2/12 | 4/12 | 4/12 | 4/12 | 1/12 | 5/12 | 3/12 |

Chance is 4/12. No cell is distinguishable from chance. Mean regret is 0.8 to 1.3 moves; probability mass on optimal moves is 0.22 to 0.43 (chance 0.33).

### Full legal pool (7 to 8 moves, chance 0.18)

| Evaluator | none | exact | LLM | corrupt 25 | corrupt 50 | corrupt 100 | swap |
|---|---|---|---|---|---|---|---|
| Jev | 2/12 | 3/12 | 3/12 | 3/12 | 1/12 | 2/12 | 0/12 |
| Gemini | 0/12 | 1/12 | 4/12 | 5/12 | 1/12 | 1/12 | 1/12 |
| Logprob | 2/12 | 7/12 | 7/12 | 6/12 | 4/12 | 2/12 | 1/12 |

Chance is about 2/12. DeepSeek was not run as evaluator on this pool; its direct answer (which chooses from the same legal moves, unprompted) was 12/12.

- Logprob, exact vs none: 5 decisions fixed, 0 broken; probability on optimal moves rose from 0.15 to 0.46; mean regret fell from 1.17 to 0.50. Misleading corruption undid it (0.53 to 0.21 accuracy).
- Gemini's 4/12 with LLM lookahead and 1/12 with exact lookahead carry the same information (LLM predictions were 152/152 correct on the hard pools); the difference is the stack-order formatting noise seen in Phase 3.

### Traps and constructive states (no lookahead / exact lookahead)

| Pool | Evaluator | Constructive (6) | Mixed (6) | Trap in pool | Times a trap move was chosen |
|---|---|---|---|---|---|
| Diverse | DeepSeek full | 6 / not run | 6 / not run | 9 of 9 | 0 |
| Diverse | Jev | 3 / 3 | 0 / 0 | 3 / 3 of 9 | 4 / 4 |
| Diverse | Gemini | 1 / 1 | 1 / 3 | 1 / 3 of 9 | 4 / 4 |
| Diverse | Logprob | 1 / 2 | 1 / 2 | 2 / 4 of 9 | 5 / 4 |
| Legal | Jev | 1 / 2 | 1 / 1 | 2 / 3 of 12 | 3 / 4 |
| Legal | Gemini | 0 / 1 | 0 / 0 | 0 / 1 of 12 | 4 / 4 |
| Legal | Logprob | 2 / 6 | 0 / 1 | 2 / 7 of 12 | 3 / 1 |

The trap moves work as designed against one-pass evaluators: in the diverse pools, about 4 of the 9 states with a trap ended in the trap being chosen, with or without lookahead. The decision models almost never chose a "to table" move, so they are not falling back on the safe default; they prefer moves that build a goal relation, including the wrong ones.

### Latency and cost (all pools and conditions on the hard set)

| Evaluator | Calls | Total latency (sequential) | Mean | Input tokens | Billed |
|---|---|---|---|---|---|
| Jev | 241 | 171 s | 0.71 s | 150,509 | $0.0063 |
| Gemini | 193 (+48 rejected) | 137 s | 0.71 s | 80,622 | $0.0081 |
| Logprob | 241 | 238 s | 0.99 s | 79,033 | $0.0133 |
| DeepSeek full (existing, 2 pools, no lookahead) | 24 | 1,630 s | 67.9 s | 133,350 completion tokens | Go list $0.081 |

Full-reasoning lookahead generation for the three pool types: 36 calls, 27,246 completion tokens, 353 s, Go list $0.018. All 152 predicted states were correct.

Logprob label mass was 0.87 (diverse), 0.78 (original), 0.67 (legal); its probabilities are renormalised and uncalibrated.

## 3. Can reasoning be controlled?

### Documentation

- **OpenCode Go and Zen docs:** no reasoning or thinking parameter is documented for any model.
- **DeepSeek's own API docs:** `reasoning_effort` with values none / low / high / max (medium maps to high, minimal to low), and `thinking: {"type": "enabled" | "disabled"}`. Default is thinking on at high effort. Their examples use other model ids, so applicability to `deepseek-v4.1-flash` on OpenCode Go was not documented anywhere.
- **OpenRouter metadata** (public endpoint list, no cost): all 37 endpoints for `deepseek/deepseek-v4.1-flash` list `reasoning` and `reasoning_effort` as accepted. Quantisation varies (fp8, fp4, mxfp4, unknown). No DeepSeek first-party endpoint is listed. A listed parameter is not proof it is honoured: CoreWeave listed logprobs and returned none.

### Controlled calls (OpenCode Go, state devhard-010, same direct-decision prompt, two interleaved repeats)

| Configuration sent | Reasoning tokens | Completion tokens | Latency | Valid answer | Optimal |
|---|---|---|---|---|---|
| nothing (current setup) | 5,417 and 11,688 | 5,428 and 11,699 | 65 s and 139 s | yes, yes | yes, yes |
| `reasoning_effort: "high"` | 10,365 and 7,717 | 10,376 and 7,728 | 125 s and 93 s | yes, yes | yes, yes |
| `reasoning_effort: "low"` | 10,510 and 6,717 | 10,521 and 6,727 | 133 s and 81 s | yes, yes | yes, yes |
| `reasoning_effort: "none"` | 0 and 0 | 10 and 10 | 2.7 s and 1.4 s | yes, yes | yes, yes |
| `thinking: {"type": "disabled"}` | 0 and 0 | 10 and 10 | 2.4 s and 1.4 s | yes, yes | yes, yes |

Requested and served model: `deepseek-v4.1-flash` in all ten calls; all finished with `stop`; no request was rejected. Full log: `results/live/reasoning_probe.jsonl`; script: `scripts/probe_reasoning.py`.

Reading:

- **Disabled reasoning is real and controllable.** Both spellings give zero reasoning tokens and a 10-token answer in about 2 seconds.
- **Low is not distinguishable from the default.** Means are about 8,600 (default), 9,000 (high), 8,600 (low) tokens, inside the run-to-run spread of the default alone (5,400 to 11,700). With two calls each I cannot prove "low" is ignored, but there is no sign it reduces reasoning, and certainly not by a useful amount.
- Low reasoning and disabled reasoning are different conditions. Only the second is available on OpenCode Go.
- The earlier 12/12 direct results used the "nothing sent" configuration and remain valid as the full-reasoning baseline.

A graded "low" setting might be honoured by some OpenRouter provider. Testing that costs about $0.03 for four calls (reasoning tokens are billed as output), and using it for the experiment would change provider and possibly quantisation for the generator, which confounds the comparison with the existing baseline. I have not run it.

## 4. Proposed minimal experiment: reasoning disabled instead of reasoning low

Same provider, same model, same 12 hard states, same prompts (`PROMPT_VERSION` stays v1); the only change is `thinking: {"type": "disabled"}` on generator calls. New pools go into new files and never mix with the full-reasoning pools; the cache key already includes the reasoning setting.

| System | What runs | New calls |
|---|---|---|
| A. Full reasoning, direct | existing result (12/12) | 0 |
| B. No reasoning, direct | DeepSeek, reasoning off | 12 |
| Pools | No-reasoning candidates, original and diverse prompts (kept separate) | 24 |
| C. No reasoning, self-select | DeepSeek, reasoning off, on its own pools | 24 |
| D, E, F. Jev / Gemini / logprob select | on the no-reasoning pools | fast calls |
| Lookahead | none; exact; no-reasoning LLM lookahead; full-reasoning LLM lookahead as reference only | 24 no-reasoning + up to 24 full-reasoning |
| Diagnostics | random and oracle selection per pool (computed, no calls) | 0 |

Estimated resources: about 85 no-reasoning DeepSeek calls at roughly 2 s and well under 100 completion tokens each (a few minutes, under $0.01 at list price); up to 24 short full-reasoning lookahead calls (about 4 minutes, about $0.01 list); about 290 decision-model calls (about 5 minutes sequential, about $0.015 on OpenRouter, more if Gemini rejections recur). OpenRouter total would stay under $0.08 of the $0.90 limit.

Measured per system: accuracy, best-in-pool accuracy, regret, pool oracle and random baselines, invalid and duplicate candidates, lookahead errors against the simulator, and the full bill (calls, input and output tokens, reasoning tokens, sequential latency, list-price cost) summed over generation, lookahead and selection.

Decision rules, fixed before running:

- Gap recovery = (hybrid − B) / (A − B), reported only if A − B is at least 3 of 12 states. Otherwise report "no gap".
- If B is 12/12 or 11/12: stop using Blocksworld at this size for the recovery question.
- If B drops and the no-reasoning pools still contain an optimal move: that is the interesting case; compare C, D, E, F.
- If the pools themselves lose the optimal move: the loss is in generation, and no selector can recover it.

Two cautions from the data above:

- The decision models were at chance on full-reasoning diverse pools from these same states. Unless no-reasoning pools are easier to choose from, D and E are likely to recover little. That would be a clean negative for this setting, and worth knowing.
- F is not an independent specialised model. The logprob judge is DeepSeek V4.1 Flash with reasoning off, served by Cohere (fp8) through OpenRouter. C and F are close to the same thing through two providers; a difference between them would mostly measure provider and answer-format effects.

## 5. Budget and housekeeping

- **OpenRouter:** $0.054955 counted of the $0.90 limit ($0.050203 billed; the rest is estimates charged for failed calls). This run added $0.0317, about double my $0.015 estimate: I ran all three pool types under all seven conditions (675 successful calls, not about 250), and the 48 Gemini rejections were charged at their estimates ($0.0041) although they were probably not billed.
- **OpenCode Go:** 10 probe calls (52,519 completion tokens, about $0.03 list) and 36 lookahead calls (about $0.018 list). Subscription usage, not zero cost.
- Only one OpenRouter-spending process ran at a time.
- **Do not rerun the hard set with Gemini on the original pool as it stands:** the 8 single-candidate pools would be rejected and charged again. A single-option pool needs no evaluator; handling that case without a call is a small change I have not made, because it alters what gets recorded.
- New file: `scripts/probe_reasoning.py`. No prompts changed. 91 tests pass (no test changes in this phase).
