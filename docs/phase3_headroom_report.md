# Phase 3 report: where is the headroom? (2026-11-14)

Development-only, exploratory. Nothing here is confirmatory, and nothing was run on the held-out set or in closed loop.
Sample sizes are 5, 12, 15 and 20 states; treat every number as a diagnostic, not a ranking.

Three runs are covered:

| Run | States | Evaluators | What it asks |
|---|---|---|---|
| A. Legal-pool lookahead | first 5 dev states | DeepSeek, Jev, Gemini, logprob | Does lookahead quality change decisions? |
| B. Hard-set screening | 12 new harder dev states | DeepSeek only | Is there generation or selection headroom for DeepSeek? |
| C. 20-state fast diagnostic | all 20 dev states (5 old + 15 not examined before) | Jev, Gemini, logprob | Same question as A with more states, no reasoning evaluator |

## 1. Short answers

1. **DeepSeek with unrestricted reasoning has no headroom anywhere we looked.** It was optimal on 12/12 hard states when answering directly, 12/12 when selecting from its own pools, and 5/5 on the full legal pool under every lookahead condition, including fully corrupted evidence. A selector cannot add accuracy to it in Blocksworld at this size. This is a capability ceiling, not a limit of the decision models.
2. **The original candidate prompt does preselect.** On the hard set it returned 1.33 candidates per state (one candidate in 8 of 12 states), 94% of them optimal. The pool was "mixed" (held both an optimal and a suboptimal move) in 1 of 12 states.
3. **The diverse prompt removes the preselection.** It returned exactly 4 candidates in 12/12 states, every pool was mixed, every pool contained an optimal move, and 9/12 contained a trap move. Chance accuracy inside these pools is 0.33.
4. **The one-pass evaluators are sensitive to lookahead quality, and they differ from each other.** On 20 legal pools, Gemini went from 9/20 without lookahead to 14/20 with exact lookahead and down to 4/20 when the evidence of the best and worst move was swapped. Jev did not benefit from exact lookahead (13/20 to 10/20) but was hurt by misleading lookahead. The logprob judge sits in between.
5. **LLM-written lookahead was perfect** (120/120 predicted states correct on the 20 legal pools), so "LLM lookahead" and "exact lookahead" carried the same information. All measured harm came from synthetic corruption. No real LLM prediction error has been observed yet in this environment.
6. **Efficiency is where the measured gap is.** A one-pass evaluator answers in 0.7 to 0.9 s for about $0.00003. DeepSeek as evaluator took 105 to 190 s and 9,000 to 17,000 reasoning tokens per decision on the same pools, and was more accurate (5/5 vs 1 to 4 of 5).

## 2. Run B: generation versus selection headroom on the hard set

The hard set: 12 states with 7 blocks, optimal plan length 8 to 9, 7 to 8 legal moves, 1 to 2 optimal ones. Rules and seeds are in `src/environments/hard_dataset.py`; states were chosen from exact-solution properties only.

### Pool comparison (12 hard states)

| | Original prompt pool | Diverse prompt pool | Full legal pool |
|---|---|---|---|
| Candidates per state | 1.33 | 4.00 | 7.33 |
| Optimal candidates per state | 1.25 | 1.33 | 1.33 |
| Share of candidates that are optimal | 0.94 | 0.33 | 0.18 |
| Pools with at least one optimal move | 12/12 | 12/12 | 12/12 |
| Pools with both optimal and suboptimal moves | 1/12 | 12/12 | 12/12 |
| Pools containing a trap move | 0/12 | 9/12 | 12/12 |
| Chance accuracy in pool | 0.96 | 0.33 | 0.18 |
| Generation headroom (1 minus pool oracle) | 0 | 0 | 0 |
| DeepSeek selection accuracy | 12/12 | 12/12 | not run (direct answer 12/12) |
| Selection headroom for DeepSeek | 0 | 0 | 0 |
| Decision models on this pool | not run | not run | not run on the hard set |

Does the diverse prompt change the distribution, or only add more filtered moves?

- The original pool is a subset of the diverse pool in 12/12 states, so the diverse prompt adds moves rather than replacing them.
- The added moves are not filtered: mean regret of diverse candidates is 0.92. The best possible four moves would average 0.79 and all legal moves average 1.23. Every pool has moves with regret 1 and most have regret 2.
- Still, the model's ordering knowledge shows: it never dropped the optimal move, and it picked alternatives slightly better than a random draw from the legal set.

So the diverse pool is a fair selection test (33% chance, meaningful alternatives, including traps), but DeepSeek itself needs no help on it.

### DeepSeek cost on the hard set (OpenCode Go, reasoning unrestricted, no token limit)

| Call type | Calls | Mean reasoning tokens | Max | Mean latency | Total time |
|---|---|---|---|---|---|
| Direct answer | 12 | 5,741 | 14,755 | 69 s | 13.9 min |
| Candidates, original prompt | 12 | 6,082 | 14,075 | 73 s | 14.6 min |
| Candidates, diverse prompt | 12 | 10,541 | 20,404 | 123 s | 24.5 min |
| Select from original pool | 12 | 4,073 | 13,145 | 51 s | 10.1 min |
| Select from diverse pool | 12 | 7,016 | 16,506 | 85 s | 17.0 min |

All 60 calls finished with `finish_reason=stop`; none truncated, none failed.
Note that the diverse prompt cost more reasoning than the original one (10.5k vs 6.1k tokens): asking DeepSeek for "moves worth exploring" did not make it think less. Generation with a filter-free prompt is not automatically cheap.

## 3. Runs A and C: lookahead quality on the full legal pool

Each evaluator sees the same labelled legal moves. Lookahead adds, per move, the text "predicted resulting state: ...". It shows only the next state, never a distance or a score.

### Accuracy (optimal picks / states), chance is 0.31

| Evaluator | States | none | exact | LLM | corrupt 25% | corrupt 50% | corrupt 100% | swap |
|---|---|---|---|---|---|---|---|---|
| DeepSeek (reasoning) | first 5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Jev | first 5 | 2/5 | 1/5 | 3/5 | 2/5 | 1/5 | 1/5 | 2/5 |
| Jev | other 15 | 11/15 | 9/15 | 8/15 | 8/15 | 5/15 | 6/15 | 3/15 |
| Jev | all 20 | 13/20 | 10/20 | 11/20 | 10/20 | 6/20 | 7/20 | 5/20 |
| Gemini Decision 1 | first 5 | 3/5 | 2/5 | 3/5 | 4/5 | 3/5 | 1/5 | 2/5 |
| Gemini Decision 1 | other 15 | 6/15 | 12/15 | 12/15 | 10/15 | 6/15 | 6/15 | 2/15 |
| Gemini Decision 1 | all 20 | 9/20 | 14/20 | 15/20 | 14/20 | 9/20 | 7/20 | 4/20 |
| Logprob judge | first 5 | 4/5 | 3/5 | 2/5 | 2/5 | 4/5 | 2/5 | 2/5 |
| Logprob judge | other 15 | 5/15 | 8/15 | 8/15 | 7/15 | 6/15 | 5/15 | 3/15 |
| Logprob judge | all 20 | 9/20 | 11/20 | 10/20 | 9/20 | 10/20 | 7/20 | 5/20 |

The "first 5" rows are the states already examined in Phase 2; the "other 15" had not been run before. The 20 are not 20 fresh cases: they come from the same generator and the first 5 informed earlier decisions.
The first-5 picture (nothing clear) and the other-15 picture (Gemini clearly helped) differ. With these sample sizes that is expected noise; it is also the reason not to read the 5-state run on its own.

### Paired decision changes, all 20 states

Columns: wrong to right, right to wrong, wrong to a different wrong move, right to a different optimal move, unchanged right, unchanged wrong.

| Evaluator | Condition vs baseline | W→R | R→W | W→W' | R→R' | R= | W= | Mean regret change | Change in probability on optimal moves |
|---|---|---|---|---|---|---|---|---|---|
| Jev | exact vs none | 0 | 3 | 4 | 0 | 10 | 3 | +0.25 | -0.03 |
| Jev | LLM vs none | 1 | 3 | 3 | 1 | 9 | 3 | +0.15 | -0.02 |
| Jev | corrupt 50 vs exact | 0 | 4 | 1 | 1 | 5 | 9 | +0.35 | -0.19 |
| Jev | corrupt 100 vs exact | 2 | 5 | 4 | 2 | 3 | 4 | +0.20 | -0.05 |
| Jev | swap vs exact | 1 | 6 | 2 | 3 | 1 | 7 | +0.25 | -0.23 |
| Gemini | exact vs none | 6 | 1 | 1 | 1 | 7 | 4 | -0.35 | +0.13 |
| Gemini | LLM vs none | 7 | 1 | 0 | 1 | 7 | 4 | -0.35 | +0.13 |
| Gemini | corrupt 25 vs exact | 3 | 3 | 2 | 0 | 11 | 1 | +0.05 | 0.00 |
| Gemini | corrupt 50 vs exact | 2 | 7 | 2 | 0 | 7 | 2 | +0.35 | -0.19 |
| Gemini | corrupt 100 vs exact | 0 | 7 | 4 | 2 | 5 | 2 | +0.55 | -0.17 |
| Gemini | swap vs exact | 0 | 10 | 2 | 2 | 2 | 4 | +0.65 | -0.32 |
| Logprob | exact vs none | 4 | 2 | 2 | 0 | 7 | 5 | -0.20 | +0.10 |
| Logprob | LLM vs none | 4 | 3 | 2 | 0 | 6 | 5 | -0.15 | +0.10 |
| Logprob | corrupt 100 vs exact | 1 | 5 | 4 | 2 | 4 | 4 | +0.40 | -0.18 |
| Logprob | swap vs exact | 0 | 6 | 0 | 1 | 4 | 9 | +0.35 | -0.16 |
| DeepSeek (5 states) | every condition vs exact | 0 | 0 | 0 | 1 to 2 | 3 to 4 | 0 | 0 | not available |

The full table, split by first 5 / other 15, and one row per decision, is in `results/live/dev/summaries/transitions.csv` and `transition_cases.csv`.

Reading it:

- **Gemini, exact vs none:** 6 decisions fixed, 1 broken. This is the clearest positive effect of evidence in the pilot. An exact sign test on 6 vs 1 gives p of about 0.13, so it is suggestive only.
- **Jev, exact vs none:** 0 fixed, 3 broken, 4 moved between wrong answers. Clean lookahead did not help Jev here; it mostly reshuffled its choice.
- **Swap vs exact** is the sharpest test: Gemini lost 10 of its 14 correct decisions, Jev 6 of 10, logprob 6 of 11. All three read the shown states and can be led by them.

### Irrelevant versus misleading prediction errors

A corrupted lookahead is called **misleading** when a suboptimal move's shown state looks at least as close to the goal as the best move's; otherwise the error is **irrelevant** (the moves that look best are still all truly optimal). Synthetic conditions pooled (corrupt 25/50/100 and swap), compared with the same evaluator's decision under exact lookahead, all 20 states:

| Evaluator | Error class | Decisions | Accuracy, exact | Accuracy, corrupted | R→W | W→R | Mean regret change |
|---|---|---|---|---|---|---|---|
| Jev | irrelevant | 15 | 0.53 | 0.53 | 1 | 1 | +0.20 |
| Jev | misleading | 65 | 0.49 | 0.31 | 15 | 3 | +0.23 |
| Gemini | irrelevant | 15 | 0.47 | 0.67 | 1 | 4 | -0.13 |
| Gemini | misleading | 65 | 0.75 | 0.37 | 26 | 1 | +0.52 |
| Logprob | irrelevant | 15 | 0.40 | 0.53 | 0 | 2 | +0.07 |
| Logprob | misleading | 65 | 0.58 | 0.35 | 16 | 1 | +0.31 |
| DeepSeek (5 states) | misleading | 15 | 1.00 | 1.00 | 0 | 0 | 0 |

Irrelevant errors did not hurt any evaluator. Misleading errors hurt all three one-pass evaluators and did not hurt DeepSeek, which re-derives the outcome of each move instead of trusting the shown text.
The four synthetic conditions share the same states, so the 65 decisions are not independent.

### Real LLM errors versus synthetic corruption

DeepSeek's own next-state predictions were correct for 120 of 120 moves (20 states). Therefore:

- "LLM lookahead vs exact" contains no real prediction error. Any difference between those two columns is not an effect of information quality.
- Those two columns did still differ, and that exposes a **noise floor**. The LLM wrote the same states with stacks listed in a different order in 16 of 20 prompts. On those 16, the chosen move changed for Jev in 6, Gemini in 3, logprob in 1. Where the prompts were byte-identical (4 states), no evaluator changed its answer.
- So Jev changes its decision about a third of the time when equivalent text is merely reordered. Effects of that size for Jev (for example exact vs none, 7 changed decisions) cannot be separated from formatting sensitivity in this sample.

## 4. Examples

**Evidence fixes a decision (Gemini, the 15 newer states).** Six states where Gemini was wrong without lookahead and right with exact lookahead, against one the other way. See `transition_cases.csv`, rows `gemini / exact / none / incorrect_to_correct`.

**Clean evidence breaks a decision (Jev, dev-003).** State `[A F B] [C D] [E]`, goal `[D C] [E] [F A B]`. Without lookahead Jev chose "move B to table" (optimal, 0.82 probability on optimal moves). With exact lookahead it chose "move D onto E" (regret 1; probability on optimal moves fell to 0.63).

**Corruption causes regret by being followed (Jev, dev-002).** State `[A] [C B D] [E F]`, goal `[A] [D B] [F C E]`. With exact lookahead Jev chose "move D to table" (optimal, p = 0.39). With all predictions shuffled it chose "move F onto A" (regret 1, p = 0.39). That move was displayed with the successor state that truly belongs to "move F to table", an optimal move. Jev's probability moved to the two labels whose displayed states were the good ones. It was reading the evidence, and the evidence was wrong.

**Corruption causes larger regret (logprob, dev-003 and dev-005).** Under fully corrupted lookahead the logprob judge moved from an optimal move (its choice without lookahead) to a regret-2 move in both states, following the move that the corrupted evidence made look best.

**Reasoning ignores corruption (DeepSeek, first 5 states).** In 15 decisions with misleading evidence it stayed optimal 15 times; it changed to a different optimal move 6 times. It spent the most reasoning in the fully corrupted condition (mean 17,232 tokens vs 11,803 with exact lookahead), which suggests it noticed the inconsistency and re-derived the states. That is an observation, not a measured mechanism.

## 5. Is there genuine headroom?

| Question | Answer from these runs |
|---|---|
| Generation headroom (pool lacks an optimal move) | None. Pool oracle accuracy was 1.0 for every pool type, on 5 dev and 12 hard states. |
| Selection headroom for DeepSeek with full reasoning | None. 12/12 and 5/5 everywhere. |
| Selection headroom inside mixed pools for one-pass evaluators | Yes. On legal pools they score 9 to 15 of 20 against an oracle of 20/20. |
| Can the decision models exploit it? | Partly, and only below DeepSeek's level. Best observed: Gemini with exact or LLM lookahead, 14 to 15 of 20. |
| Does a decision model improve the same generator's capability? | Not shown, and not possible in this setting: the generator alone is already at 100%. |
| Efficiency claim | Open and plausible: about 150 times faster and far cheaper per decision than the reasoning evaluator, at lower accuracy. Not yet measured against a low-reasoning DeepSeek. |

The capability claim and the efficiency claim stay separate. These runs give no support to the capability claim and some structure for the efficiency claim.

## 6. Cost, runtime, budget safety

**OpenRouter (billed, shared ledger).** $0.023246 counted so far in total ($0.022559 billed plus $0.000687 charged as estimates for 4 old failed connections), of the $0.90 stop limit. This session added $0.0175: run A $0.0045, run C $0.0130 (estimated before launch: about $0.03). 551 ledger entries, no new failures.

**OpenCode Go (subscription access, not in the ledger, not zero cost).**

| Run | DeepSeek calls | Completion tokens | Equivalent list cost | Request time |
|---|---|---|---|---|
| A, evaluator on legal pool, 6 lookahead conditions | 30 | 376,630 | $0.228 | 71.6 min |
| A and C, lookahead generation on legal pools | 20 | about 17,000 | about $0.011 | about 3.5 min |
| B, hard-set screening | 60 | 402,394 | $0.244 | 80.1 min |

Estimates given before launch were 35 calls / 400k tokens / 75 min for A and 60 calls / 700k tokens / 2.5 h for B. B came in well under.

**Two processes and the shared limit.** The guard re-reads the ledger file before every request, so each process sees the other's spending. The check and the send are not atomic: two processes can both pass the check at the same moment. The worst case is one extra request per extra process, about $0.0001 here, against a $0.10 reserve, so the $1 cap cannot be passed this way. In the parallel runs only one process used OpenRouter at all (the hard-set screening used OpenCode Go only). I will keep it that way: at most one OpenRouter-spending process at a time.

## 7. Limitations

- Small samples; the first-5 and other-15 subsets disagree in places.
- All 20 dev states come from one generator; the first 5 were already examined.
- Lookahead shows only the next state. It is weak evidence: the evaluator must still judge how good that state is.
- No real LLM prediction errors occurred, so the effect of realistic lookahead errors is still unmeasured.
- Decision models show format sensitivity (stack order); Jev most.
- The logprob judge put only 0.74 of its probability on valid labels on legal pools; its distribution is renormalised and should not be read as calibrated.
- Probabilities from the three evaluators are not calibrated confidence; calibration was not measured at this sample size.
- The DeepSeek evaluator was not run on the 15 newer dev states or on the hard-set legal pools.
- The harder set and the diverse prompt are development material. A promising configuration would have to be frozen and tested on separate held-out states.
- One analysis change: corrupted conditions are now also compared with "none" in `transitions.csv`; one existing test assertion was updated for that, and one test was added (91 pass).

## 8. Assessment and options

Blocksworld at 4 to 7 blocks does not give the reasoning model anything to get wrong. Making states harder by exact-solution properties (longer plans, traps, constructive-only optima) did not change that. If the main goal is a capability gain over the same generator at full reasoning, this environment cannot show one, and a different environment or a weaker generator setting is needed.

What the data does support investigating is the owner's low-reasoning question: the decision models do respond to evidence quality, and the diverse pools are a fair test bed.

Cheap next steps, in order of value per cost:

1. **Decision models on the 12 hard diverse pools and hard legal pools** (none, exact, corrupt, swap). About 250 fast calls, roughly $0.015, 6 minutes, no DeepSeek calls. Tells us whether the 20-state pattern holds on harder states and on generated mixed pools.
2. **Verify reasoning-effort control on OpenCode Go** with 2 or 3 calls on one state (does a low setting actually reduce reasoning tokens, and what does the provider report?). This gates the low-reasoning experiment and costs almost nothing.
3. **Low-reasoning DeepSeek screening on the 12 hard states** (direct answer and diverse candidates). If low-reasoning DeepSeek drops below 100%, there is finally real headroom, and the five-system comparison from the owner's note becomes meaningful. If it stays at 100%, Blocksworld should be dropped for this question.

Not started: the low-reasoning experiment, held-out evaluation, closed loop, the remaining DeepSeek-evaluator runs.
