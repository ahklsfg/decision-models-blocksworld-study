# Can one-pass decision models choose actions for an LLM planner? An exploratory negative result in Blocksworld

- **Authors:** Ahmed Khaled ([ahklsfg](https://github.com/ahklsfg)) and Ahmed Yasser ([Homd11](https://github.com/Homd11))
- **Experiments:** 12 to 14 November 2026. **Write-up:** 27 December 2026.
- **Status:** exploratory pilot on development data. Not peer reviewed. The held-out test set was never used.

## Abstract

One-pass decision models return a choice among listed options in a single fast call, without writing out reasoning. We asked whether such a model can improve or cheapen an LLM planner by choosing among actions that the LLM proposes, optionally with the predicted result of each action (lookahead). We tested Jev, Gemini Decision 1 and a one-token logprob judge with DeepSeek V4.1 Flash as the planner, in Blocksworld, where an exact solver gives the true quality of every move.

With reasoning on, the planner made no mistakes: 12/12 optimal first moves on 12 hard states, leaving nothing to improve. With reasoning off it fell to 8/12, but no combination recovered the loss. Across 32 combinations of selector, candidate pool and lookahead source, the best reached 7/12 and the worst 1/12. Every one was less accurate, more expensive and slower than asking the non-reasoning planner directly. Two failures coincided: the non-reasoning planner left every optimal move out of its proposals in 4 of 12 states, and the external selectors often missed the optimal move when it was there.

The samples are small (20 and 12 states, one environment, one planner, one sample per call), so this does not show that such hybrids fail in general. It shows that this setting gave no support for either the accuracy claim or the efficiency claim, and we stopped there.

## 1. Question

A planner that reasons at length is accurate but slow. A decision model answers in under a second for a small fraction of a cent. This suggests a hybrid:

1. the LLM proposes a few candidate actions;
2. optionally, the LLM predicts the state each action leads to;
3. a one-pass decision model picks one.

We separate two claims that are easy to mix up:

- **Capability:** the hybrid decides better than the same LLM alone.
- **Efficiency:** the hybrid keeps most of the accuracy at lower total cost and latency, counting proposal and lookahead calls.

## 2. Related work

- **Yang et al. (2026)** [1] let code simulate outcomes and Jev judge them. Exact lookahead helped a great deal: in ALFWorld, accuracy at misleading steps rose from 36% to 79%. They also wrote Jev's *own* predictions back into the prompt, with mixed results. We ask the neighbouring question of lookahead written by a separate LLM planner, and of controlled corruption.
- **Vats (2026)** [2] used decision models as controllers for a terminal agent. The Jev arm had the same pass rate as no controller (73.0%) at about 19% higher cost per attempt. Our result points the same way in a different setting.
- **Wu and Lim (2026)** [3] report the more favourable case: routing bounded control decisions to Jev, with a strong LLM as fallback, cut strong-model calls by 72.7% in their simulated tool environment, at 0.95 success against 0.88.
- **Li and Wagle (2026)** [4] argue that ordinary LLMs can act as decision models when their option probabilities are read directly. This is why we include a logprob judge.
- **Rao and Callison-Burch (2026)** [5] compared Jev with LLM judges on rubric grading. Accuracy differed significantly in only 8 of 27 paired comparisons.
- **Zhou et al. (2025)** [6] study how generator and verifier strength interact. They find that errors of weak generators are easier to detect than those of strong ones.
- **Hao et al. (2023)** [7] use an LLM as its own world model inside a search. **Valmeekam et al. (2023)** [8] provide a planning benchmark for LLMs that includes Blocksworld. We use our own generator, not theirs.

We make no novelty claim. This list covers the closest papers we know of and is not a systematic review.

## 3. Method

### 3.1 Environment and ground truth

A state is a set of block stacks, and a move takes one top block onto another stack or the table. An exact breadth-first solver gives the distance `d` to the goal, and each move has

`regret(s, a) = 1 + d(next state, goal) - d(s, goal)`.

A move is **optimal** if its regret is 0. Several moves can be optimal. The main metric is the number of states where the chosen first move is optimal.

| Dataset | States | Blocks | Role |
|---|---|---|---|
| [`development.jsonl`](data/development.jsonl) | 20 | 4 to 6 | Phases 1 to 3 |
| [`development_hard.jsonl`](data/development_hard.jsonl) | 12 | 7 | Phases 3 to 5; optimal plans of 8 to 9 moves |
| [`evaluation.jsonl`](data/evaluation.jsonl) | 100 | 4 to 6 | Held out. **Never shown to any model** |

Hard states were selected only by properties of the exact solution, never by model answers. Each has at least one **trap**: a move that builds a relation present in the goal but must later be undone. Six are **constructive**: moving a block to the table, the usual safe default, is never optimal.

### 3.2 Models

| Role | Model | Access |
|---|---|---|
| Planner, lookahead writer, self-selector | DeepSeek V4.1 Flash | OpenCode Go |
| Selector | Jev (`typesafe/jev-1.14-20261014`) | OpenRouter Decisions API |
| Selector | Gemini Decision 1 (`google/gemini-decision-1-20261111`) | OpenRouter Decisions API |
| Selector (baseline) | Logprob judge: DeepSeek V4.1 Flash, reasoning off, probabilities of the first token | OpenRouter, pinned to Cohere fp8 |

The logprob judge is the planner's model on another host, not an independent specialised model.

### 3.3 Conditions

- **Candidate pool.** *Original*: up to 4 moves that "could be good first steps". *Diverse*: exactly 4 moves, with an instruction not to pre-filter. *Legal*: every legal move, which removes the proposal step.
- **Lookahead.** None; exact; written by the planner; 25%, 50% or 100% of entries replaced by the result of a different move; or *swap*, where the results of one optimal and one worst move are exchanged.
- **Reasoning.** On, or off (`thinking: {"type": "disabled"}`). A two-call probe per setting found that `reasoning_effort: "low"` was accepted but used 10,510 and 6,717 reasoning tokens, against 5,417 and 11,688 by default. We therefore compare reasoning **on versus off**, not high versus low.

All selectors saw the same options, order and evidence. Ground truth never entered a prompt, and a test checks this. Random and oracle baselines are computed exactly from each pool.

### 3.4 Stopping rules

Before Phase 5 we wrote down five possible outcomes and a rule: report gap recovery only if turning reasoning off costs at least 3 of 12 states, and stop the project if the result is negative. These rules were fixed inside the project. They were not registered externally.

## 4. Results

### 4.1 Phase 1: an invalid first batch

All 15 DeepSeek calls spent their whole output limit (200 to 800 tokens) on reasoning and returned nothing. We discarded the batch as evidence, archived it, removed the limits and started again. The raw records are kept in [`results/live/dev_archive_v1_truncated_2026-11-13`](results/live/dev_archive_v1_truncated_2026-11-13).

### 4.2 Phase 2: no headroom with reasoning on (5 states)

The planner's direct answer was optimal in 5/5 states, and all 13 moves it proposed were optimal. Any selector, including a random one, scores 100% on such pools, so they cannot test the question.

### 4.3 Phase 3: does lookahead quality matter? (20 states, all legal moves)

![Optimal picks by lookahead condition](docs/figures/fig1_lookahead_quality.png)

*Figure 1. Optimal picks out of 20 when choosing among all legal moves.*

- **Exact lookahead** did not help uniformly. Against no lookahead, it fixed 6 of Gemini's decisions and broke 1 (sign test p = 0.13), fixed 4 and broke 2 for the logprob judge (p = 0.69), and fixed 0 and broke 3 for Jev (p = 0.25).
- **Swapped lookahead** broke 10 of Gemini's decisions and fixed none (p = 0.002), broke 6 and fixed 0 for the logprob judge (p = 0.03), and broke 6 and fixed 1 for Jev (p = 0.13). These p-values are not corrected for multiple comparisons.
- **The type of error matters.** When corruption made a bad move look at least as good as the best one (65 decisions per selector, not independent), accuracy fell from 0.49 to 0.31 for Jev, 0.75 to 0.37 for Gemini and 0.58 to 0.35 for the logprob judge. When it did not (15 decisions), accuracy did not fall.
- **The planner's own lookahead was perfect**, 120/120 states. Realistic lookahead errors could not be studied here.
- **Formatting noise is real.** In 16 states the exact and planner-written prompts differed only in the order the stacks were listed. Jev still changed its pick in 6 of them, Gemini in 3 and the logprob judge in 1.

The first 5 states had already been examined in Phase 2. On the other 15 alone, no lookahead against exact lookahead gives Jev 11 and 9, Gemini 6 and 12, logprob 5 and 8. Reasoning DeepSeek was run as a selector only on the first 5 and scored 5/5 in every condition, including fully corrupted lookahead.

### 4.4 Phases 3 and 4: harder states, reasoning on (12 states)

The planner stayed perfect: 12/12 answering directly and 12/12 selecting from its own pools. The diverse prompt did create a fair selection test, with 4 candidates per state, one third of them optimal, and an optimal move always present. The one-pass selectors did not pass it.

| Pool | Selector | None | Exact | Planner-written | 25% | 50% | 100% | Swap |
|---|---|---|---|---|---|---|---|---|
| **Diverse** (chance 4.0/12) | DeepSeek, reasoning on | 12 | | | | | | |
| | Jev | 3 | 3 | 3 | 4 | 4 | 4 | 2 |
| | Gemini | 2 | 4 | 2 | 5 | 2 | 4 | 2 |
| | Logprob | 2 | 4 | 4 | 4 | 1 | 5 | 3 |
| **Legal** (chance 2.2/12) | Jev | 2 | 3 | 3 | 3 | 1 | 2 | 0 |
| | Gemini | 0 | 1 | 4 | 5 | 1 | 1 | 1 |
| | Logprob | 2 | 7 | 7 | 6 | 4 | 2 | 1 |

*Table 1. Optimal picks out of 12. Blank cells were not run.*

The one positive sign is the logprob judge on legal moves: exact lookahead fixed 5 decisions and broke none (p = 0.06). It did not carry over to the diverse pools. The planner's lookahead was again perfect (152/152).

### 4.5 Phase 5: reasoning off, the decisive test (12 states)

Turning reasoning off finally produced a gap. The direct answer fell from 12/12 to 8/12 while cost fell about 82 times ($0.0419 to $0.0005 for the 12 states) and latency about 27 times (833 s to 31 s). With 4 discordant states the gap itself is not statistically established (sign test p = 0.13), but it met our rule for continuing.

![Systems with reasoning off](docs/figures/fig2_reasoning_off_systems.png)

*Figure 2. Complete systems without lookahead. The pool ceiling is the number of states whose pool contains an optimal move. It limits systems C to F, not the direct answers A and B.*

| Pool | System | No lookahead | Exact | Lookahead, reasoning off | Lookahead, reasoning on |
|---|---|---|---|---|---|
| **Original** (random 4.2, ceiling 8) | C. Self-selection | 6 | 6 | 7 | 6 |
| | D. Jev | 2 | 4 | 4 | 4 |
| | E. Gemini | 6 | 5 | 4 | 4 |
| | F. Logprob | 4 | 5 | 5 | 4 |
| **Diverse** (random 3.2, ceiling 8) | C. Self-selection | 7 | 6 | 6 | 6 |
| | D. Jev | 3 | 3 | 3 | 3 |
| | E. Gemini | 4 | 5 | 5 | 5 |
| | F. Logprob | 2 | 1 | 1 | 1 |

*Table 2. Optimal decisions out of 12. For reference: A, direct with reasoning, 12; B, direct without reasoning, 8.*

**No system reached B.** Relative to B, the 32 combinations lost 1 to 7 states, so none recovered any net part of the gap. Two failures explain the arithmetic:

1. **Proposal failure.** For both prompts, 4 of 12 pools contained no optimal move. With the original prompt these were exactly the 4 states B got wrong; with the diverse prompt, 3 of those 4 plus one other. The planner mostly failed to propose what it also failed to choose. It also proposed illegal moves (16 of 48 and 10 of 48), which it never did with reasoning on.
2. **Selection failure.** Counting only pools with a real choice and an optimal move present, without lookahead: self-selection was right in 5/7 (original) and 7/8 (diverse), Jev in 1/7 and 3/8, Gemini in 5/7 and 4/8, logprob in 3/7 and 2/8. Random choice would average 3.2 in each case.

One recovery did occur: on state `devhard-011`, which B got wrong, self-selection and Jev chose correctly from the diverse pool. Losses elsewhere outweighed it.

Without reasoning, 67 of 70 predicted states were correct. The 3 errors fell in 2 cases, too few to analyse.

### 4.6 Cost of the complete systems

![Cost against accuracy](docs/figures/fig3_cost_vs_accuracy.png)

*Figure 3. Each dot is one complete system, including proposal and lookahead calls. Costs are list prices.*

Jev and Gemini are fast on their own, at about 0.7 s per call. The complete hybrid still has to pay for proposals first. Every hybrid cost from 1.8 to 19 times as much as B and took from about 1.6 to 8.9 times as long, with lower accuracy. In this test the direct non-reasoning answer was better on all three measures.

## 5. What the results mean

| Claim | Evidence here |
|---|---|
| Decision models improve the planner's accuracy | **Not supported.** With reasoning on there was nothing to improve. With reasoning off, no combination reached the planner's own direct answer. |
| Decision models make the planner cheaper at similar accuracy | **Not supported.** Hybrids cost more than the cheap baseline and were less accurate. |
| Selectors are sensitive to misleading lookahead | **Suggested**, clearest for Gemini. Exploratory, 20 states. |
| Planner-written lookahead is good enough to use | **Untested in any interesting sense.** Predicting one Blocksworld move is too easy to produce errors. |
| Hybrids of this kind do not work in general | **Not shown.** One small environment cannot show this. |

## 6. Limitations

- **Small samples.** 20 and 12 states, one sample per call. Only large effects would be visible, and most comparisons here cannot separate a small effect from none.
- **Development data only.** Prompts, pools and phases were chosen after seeing earlier results. No held-out confirmation was run.
- **One environment and one planner.** Blocksworld is widely known, has clean notation and easy next-state prediction. Results may differ elsewhere.
- **Static first moves.** We scored single decisions, not complete episodes.
- **Many comparisons, no correction.** Reported p-values are descriptive.
- **Imperfect baselines.** The logprob judge runs on another host and quantisation than the planner. In Phase 5, self-selection could write visible working before its answer, so it is not a one-token decision.
- **One truncated answer.** A Phase 5 self-selection call reached the provider's 8,192-token default and is counted as wrong.
- **Rejected calls.** Gemini's endpoint refuses one-option questions, so 48 Phase 4 calls on single-candidate pools failed. They are logged. In Phase 5 such pools were resolved without a call.
- **Probabilities are not calibrated confidence.** We did not measure calibration at a useful sample size.

## 7. Is it worth it?

**As a direction to keep investing in: no, not in this form.** The gap that a selector was meant to close did not exist with reasoning on. When we created one, the selectors made things worse. Running the 100 held-out states would only measure a negative result more precisely, because the main obstacles (a planner at ceiling, and optimal moves missing from the pool) are properties of the setup.

**As a research paper today: no.** The evidence is too small and too narrow for a general claim, and closely related papers already cover parts of the question with larger studies.

**As an open, honest negative result and a reusable test harness: yes.** The exact ground truth, corruption controls, end-to-end cost accounting, kept failures and complete raw records are useful to anyone testing a similar idea. The main lesson is cheap to reuse: **before adding a selector, check that the generator makes mistakes and that the right answer is among its proposals.**

It would be worth reopening only if all of these held:

1. an environment where a strong planner fails often *and* its proposals usually still contain a good action;
2. next-state prediction hard enough to produce natural errors;
3. at least two environments, two planners and repeated samples, with sample size set by a power calculation;
4. a frozen, preregistered protocol with real held-out data;
5. the cheap direct answer kept as the baseline to beat.

A small check of condition 1, before building anything else, would be the right first step.

## 8. Reproducibility

Every number above comes from the raw records in [`results/live`](results/live). These commands make no API calls:

```
pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce_study.py
python scripts/analyze_reasoning_off.py --live
python scripts/make_figures.py
```

`reproduce_study.py` writes [`docs/study_numbers.json`](docs/study_numbers.json). Live reruns need API keys ([`docs/RUNNING.md`](docs/RUNNING.md)) and will not reproduce answers exactly, because the models are not deterministic and hosted versions change.

**Resources.** OpenRouter spending counted $0.064 against a $0.90 stop limit, including $0.005 charged as estimates for 52 failed calls. The stored DeepSeek records cover 397 calls, 1.41 million completion tokens and 4.6 hours of request time, about $0.86 at list price. They ran under a subscription, which is not the same as free. Probe and smoke-test calls are not in that total.

**Corrections made during the project** are listed in the [research log](docs/research_notes.md). They include a scoring bug that compared predicted states as text, a cache key that omitted inference settings, and misstated cost ratios in the first Phase 5 report.

**AI assistance.** The code, analysis and text were prepared with Claude Code under the authors' direction. The results have not been independently replicated.

## References

1. Y. Yang, H. Tang, Y. Ma, X. Fan, W. Wang, J. Li, T. Yang. *Code Owns the Simulation, Jev Owns the Evaluation.* [arXiv:2610.01834](https://arxiv.org/abs/2610.01834), 2026.
2. N. Vats. *Good Judgment, Bad Advice: Decision-Model Controllers Raise Agent Cost Without Improving Success.* [arXiv:2610.24649](https://arxiv.org/abs/2610.24649), 2026.
3. T. Wu, W. Y. B. Lim. *REFLEX with Jev for Efficient Selective Control in LLM Agents.* [arXiv:2609.26532](https://arxiv.org/abs/2609.26532), 2026.
4. Y. Li, J. Wagle. *LLM-as-Jev: LLMs Are Already Jev-Style Decision Models: When and How to Fine-Tune Them.* [arXiv:2610.02076](https://arxiv.org/abs/2610.02076), 2026.
5. D. Rao, C. Callison-Burch. *Decision Models vs. LLMs as Rubric Judges: Cheaper, Faster, and Wrong in the Same Places.* [arXiv:2609.29769](https://arxiv.org/abs/2609.29769), 2026. Version 1, which we read, is titled *Jev vs. LLMs as Rubric Judges*.
6. Y. Zhou, A. Xu, Y. Zhou, J. Singh, J. Gui, S. Joty. *Variation in Verification: Understanding Verification Dynamics in Large Language Models.* [arXiv:2509.17995](https://arxiv.org/abs/2509.17995), 2025.
7. S. Hao et al. *Reasoning with Language Model is Planning with World Model.* EMNLP 2023. [doi:10.18653/v1/2023.emnlp-main.507](https://doi.org/10.18653/v1/2023.emnlp-main.507).
8. K. Valmeekam et al. *PlanBench: An Extensible Benchmark for Evaluating Large Language Models on Planning and Reasoning about Change.* NeurIPS 2023. [doi:10.52202/075280-1693](https://doi.org/10.52202/075280-1693).
