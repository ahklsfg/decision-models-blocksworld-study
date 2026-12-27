# Project report

**Can one-pass decision models choose actions for an LLM planner?**

| | |
|---|---|
| **Authors** | Ahmed Khaled ([ahklsfg](https://github.com/ahklsfg)) and Ahmed Yasser ([Homd11](https://github.com/Homd11)) |
| **Experiments** | 12 to 14 November 2026 |
| **Status** | Exploratory pilot on development data. Not peer reviewed or independently replicated |
| **AI assistance** | Code, analysis and text prepared with Claude Code under the authors' direction |

This report explains the whole project in one place: the idea, the system, each phase, the results and what they mean. [STUDY.md](../STUDY.md) is the shorter, paper-style version with related work and references.

## Contents

1. [Summary](#1-summary)
2. [Background](#2-background)
3. [Study design](#3-study-design)
4. [How the harness is built](#4-how-the-harness-is-built)
5. [What happened in each phase](#5-what-happened-in-each-phase)
6. [Final results](#6-final-results)
7. [Why the hybrids lost](#7-why-the-hybrids-lost)
8. [Two worked examples](#8-two-worked-examples)
9. [Cost and time](#9-cost-and-time)
10. [Mistakes found and corrected](#10-mistakes-found-and-corrected)
11. [Limitations](#11-limitations)
12. [Conclusions and next steps](#12-conclusions-and-next-steps)
13. [Reproducing the results](#13-reproducing-the-results)
14. [Glossary](#14-glossary)

## 1. Summary

A planner that reasons at length is accurate but slow. A decision model picks one option from a list in under a second. We asked whether combining them works: the LLM proposes moves and the decision model chooses.

**In this setting it did not.**

- With reasoning on, DeepSeek V4.1 Flash chose an optimal move in 12 of 12 hard states. There was nothing left to improve.
- With reasoning off, it fell to 8 of 12.
- We then tested 32 combinations of selector, prompt and lookahead. The best reached 7 of 12 and the worst 1 of 12.
- Every combination was less accurate, more expensive and slower than asking the non-reasoning planner directly.

The samples are small, so this does not show that such hybrids fail in general. The practical lesson is to check two things before adding a selector: that the generator makes mistakes, and that the right answer is among its proposals.

## 2. Background

### The two kinds of model

| | LLM planner | One-pass decision model |
|---|---|---|
| Input | A prompt | A state, a question and labelled options |
| Output | Text, often after long reasoning | One option, with a probability for each |
| Speed here | About 69 s per direct answer with reasoning on | About 0.7 s per call |

### Two claims that are easy to mix up

- **Capability:** the hybrid decides *better* than the same LLM alone.
- **Efficiency:** the hybrid keeps *most* of the accuracy for less total money and time.

The second claim is only fair if the proposal and lookahead calls are counted too. This project counts them.

### Why Blocksworld

Blocksworld has lettered blocks in stacks. A move takes one top block onto another stack or the table. It is small enough to solve exactly, so every move has a known quality and no human or model has to judge the answers. The price is that it is well known and simple, which limits how far the results carry.

## 3. Study design

![Study design](figures/architecture.svg)

### Scoring

A breadth-first solver gives the distance `d` from any state to the goal. The cost of a move is:

```
regret(state, move) = 1 + d(next state, goal) - d(state, goal)
```

A regret of 0 means the move is optimal. Moves are reversible, so regret is never above 2. Several moves can be optimal in the same state, and any of them counts as correct.

### Data

| Dataset | States | Blocks | Use |
|---|---|---|---|
| [`development.jsonl`](../data/development.jsonl) | 20 | 4 to 6 | Phases 1 to 3 |
| [`development_hard.jsonl`](../data/development_hard.jsonl) | 12 | 7 | Phases 3 to 5 |
| [`evaluation.jsonl`](../data/evaluation.jsonl) | 100 | 4 to 6 | Held out, never shown to any model |

Hard states need 8 or 9 moves. They were picked from properties of the exact solution, never from model answers. Each contains a **trap**: a move that builds part of the goal but must later be undone. In 6 of the 12, moving a block to the table is never optimal, which defeats the usual safe default.

### Models

| Role | Model |
|---|---|
| Planner, lookahead writer and self-selector | DeepSeek V4.1 Flash |
| Selector | Jev (`typesafe/jev-1.14`) |
| Selector | Gemini Decision 1 (`google/gemini-decision-1`) |
| Selector baseline | Logprob judge: DeepSeek V4.1 Flash without reasoning, read from its first output token |

### What was varied

| Factor | Settings |
|---|---|
| Candidate pool | Original prompt (up to 4 good moves), diverse prompt (exactly 4, no pre-filtering), or every legal move |
| Lookahead | None, exact, written by DeepSeek, 25/50/100% corrupted, or best and worst swapped |
| Reasoning | On or off |

The **swap** condition matters most for robustness. Random corruption often leaves the best-looking move unchanged. Swapping always makes the evidence point at a bad move.

## 4. How the harness is built

| Module | Responsibility |
|---|---|
| [`src/environments/`](../src/environments) | Rules, legal moves, exact solver and dataset generators |
| [`src/providers/`](../src/providers) | Model adapters behind two interfaces: `ChatBackend` (prompt to text) and `DecisionModel` (options to choice) |
| [`src/experiments/`](../src/experiments) | Proposal, lookahead, selection and analysis |
| [`src/utils/`](../src/utils) | Budget guard, resumable storage and answer parsing |
| [`scripts/`](../scripts) | Command-line entry points and the reproduction script |
| [`tests/`](../tests) | 93 offline tests |

### Design choices and their trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Experiment code only sees the two interfaces | A new model needs one adapter | Provider-specific features need extra work |
| Records are append-only JSONL, keyed by a hash of the prompt and every setting | Runs resume safely, and a changed setting never reuses an old answer | Any prompt or setting change means paying for new calls |
| Every OpenRouter request is checked against the budget before it is sent | One run cannot overspend quietly | The estimate is deliberately high, so a run can stop early |
| Live calls need both a config switch and a `--live` flag | No accidental spending | One more step for the user |
| Invalid moves are counted, never repaired | The planner's real error rate stays visible | Some pools end up smaller |

### Safeguards

- A test scans every prompt and payload for ground-truth hints.
- All selectors receive the same options, in the same order, with the same evidence.
- Random and best-possible baselines are computed exactly from each pool, not sampled.
- API errors are logged separately and are never counted as finished work.

## 5. What happened in each phase

| Phase | Question | Outcome |
|---|---|---|
| 1 | Does the pipeline work live? | No valid data. All 15 DeepSeek calls spent their token limit on reasoning. The batch was archived and the limits removed |
| 2 | Is there room to improve? (5 states) | No. The planner was right in 5/5, and all 13 proposed moves were optimal |
| 3 | Does lookahead quality matter? (20 states) | Misleading evidence did harm. Exact evidence did not help every selector |
| 4 | Do harder states help? (12 states) | The planner stayed perfect at 12/12. The one-pass selectors reached at most 5/12 on its diverse pools |
| 5 | What if reasoning is off? (12 states) | A gap appeared, 12/12 to 8/12, and no hybrid closed it |

### Phase 3 in detail

![Lookahead results](figures/lookahead.svg)

| Comparison | Jev | Gemini | Logprob judge |
|---|---|---|---|
| None to exact: fixed / broken | 0 / 3 (p = 0.25) | 6 / 1 (p = 0.13) | 4 / 2 (p = 0.69) |
| Exact to swapped: fixed / broken | 1 / 6 (p = 0.13) | 0 / 10 (p = 0.002) | 0 / 6 (p = 0.03) |

The p-values come from sign tests and are not corrected for multiple comparisons.

A control check also showed noise from formatting. In 16 states, two prompts differed only in the order the stacks were listed. Jev changed its pick in 6 of them, Gemini in 3 and the logprob judge in 1.

## 6. Final results

![Final results](figures/results.svg)

Optimal decisions out of 12, reasoning off:

| Pool | Selector | No lookahead | Exact | DeepSeek, reasoning off | DeepSeek, reasoning on |
|---|---|---|---|---|---|
| **Original** | DeepSeek | 6 | 6 | **7** | 6 |
| | Jev | 2 | 4 | 4 | 4 |
| | Gemini | 6 | 5 | 4 | 4 |
| | Logprob judge | 4 | 5 | 5 | 4 |
| **Diverse** | DeepSeek | **7** | 6 | 6 | 6 |
| | Jev | 3 | 3 | 3 | 3 |
| | Gemini | 4 | 5 | 5 | 5 |
| | Logprob judge | 2 | 1 | 1 | 1 |

The last two columns are lookahead written by DeepSeek. For reference, the direct answer scores **12** with reasoning and **8** without.

The drop from 12 to 8 rests on 4 states (sign test p = 0.13), so the gap itself is not statistically established. It met the rule we had written down for continuing.

## 7. Why the hybrids lost

### The right move was not proposed

In 4 of 12 states the pool held no optimal move, with either prompt. For the original prompt these were exactly the 4 states the direct answer got wrong. The planner mostly failed to propose what it also failed to choose.

Without reasoning it also proposed illegal moves: 16 of 48 with the original prompt and 10 of 48 with the diverse one. With reasoning on it proposed none.

### The right move was there, but not chosen

Counting only pools with a real choice and an optimal move present, without lookahead:

| Selector | Original prompt | Diverse prompt |
|---|---|---|
| DeepSeek | 5/7 | 7/8 |
| Gemini | 5/7 | 4/8 |
| Logprob judge | 3/7 | 2/8 |
| Jev | 1/7 | 3/8 |
| *Random, expected* | *3.2* | *3.2* |

### The cheap baseline had a habit

Without reasoning, the direct answer was a move to the table in 10 of 12 states. It was right on all 6 states where that can be optimal and wrong on 4 of the 6 where it never is.

## 8. Two worked examples

Both use the diverse prompt with reasoning off and no lookahead. Stacks are written bottom to top.

**A selection failure: `devhard-007`**

```
Current: [C] [E D B F A] [G]
Goal:    [C G A F E B D]
```

| Proposed move | Regret | Chosen by |
|---|---|---|
| `move G onto C` | **0** | DeepSeek, directly and as selector |
| `move A to table` | 1 | Jev |
| `move A onto G` | 2 | Gemini, logprob judge |

**A recovery: `devhard-011`**

```
Current: [D C F B A] [E] [G]
Goal:    [C B] [E G A D F]
```

| Proposed move | Regret | Chosen by |
|---|---|---|
| `move G onto E` | **0** | DeepSeek as selector, Jev |
| `move A to table` | 1 | DeepSeek directly |
| `move A onto E` | 2 | Logprob judge |
| `move A onto G` | 2 | Gemini |

The second case is what the hybrid was meant to do. It happened once in this setup, and losses elsewhere outweighed it.

## 9. Cost and time

![Cost against accuracy](figures/cost.svg)

| System | Optimal | List-price cost | Time for 12 states |
|---|---|---|---|
| Direct, reasoning on | 12/12 | $0.0419 | 833 s |
| Direct, reasoning off | 8/12 | $0.0005 | 31 s |
| DeepSeek selects, diverse prompt | 7/12 | $0.0052 | 158 s |
| Gemini selects, original prompt | 6/12 | $0.0010 | 53 s |
| Jev selects, diverse prompt | 3/12 | $0.0011 | 63 s |

The selector itself is fast. The hybrid is not, because it still pays for the proposals. Hybrids cost 1.8 to 19 times as much as the cheap direct answer and took 1.6 to 8.9 times as long.

**Whole project:** OpenRouter spending counted $0.064 against a $0.90 stop limit. The stored DeepSeek records cover 397 calls and 4.6 hours of request time, about $0.86 at list price. They ran under a subscription.

## 10. Mistakes found and corrected

| Problem | Fix |
|---|---|
| Token limits cut off every answer in Phase 1 | Limits removed, batch archived and not used as evidence |
| Predicted states were compared as text, so a different stack order counted as wrong | They are now compared as states |
| The cache key left out inference settings | It now covers the exact prompt and every setting |
| The first Phase 5 report understated hybrid cost and time | Recomputed from raw records and corrected |
| `reasoning_effort: "low"` was accepted but did not reduce reasoning | The study compares reasoning on and off instead |
| Gemini's endpoint rejects questions with one option (48 calls) | Single-option pools are now resolved without a call |

The dated history is in the [research log](research_notes.md).

## 11. Limitations

- **Small samples.** 20 and 12 states with one sample per call. Only large effects would show.
- **Development data only.** Later phases were designed after seeing earlier results.
- **One environment and one planner.** Other tasks may behave differently.
- **First moves only.** Complete multi-step episodes were not run.
- **Many comparisons without correction.** Treat p-values as descriptive.
- **Imperfect baselines.** The logprob judge ran on a different host from the planner. DeepSeek as selector could write out its working before answering.
- **Easy lookahead.** With reasoning on, DeepSeek predicted the next state correctly every time. Without it, 67 of 70 were correct. Natural prediction errors could not be studied.

## 12. Conclusions and next steps

| Claim | Verdict here |
|---|---|
| Decision models improve the planner's accuracy | Not supported |
| Decision models make it cheaper at similar accuracy | Not supported |
| Selectors are sensitive to misleading lookahead | Suggested, clearest for Gemini |
| Hybrids of this kind never work | Not shown |

**Why the held-out set was not used.** The stopping rule was written before Phase 5. Once the result was negative, running 100 more states would only have measured the same obstacles more precisely.

**What would justify reopening it:**

1. A task where a strong planner fails often but still proposes a good move.
2. Next-state prediction hard enough to produce natural errors.
3. At least two environments, two planners and repeated samples, sized by a power calculation.
4. A frozen, preregistered protocol with held-out data.
5. The cheap direct answer kept as the baseline to beat.

## 13. Reproducing the results

No API keys are needed:

```
pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce_study.py
python scripts/analyze_reasoning_off.py --live
```

| To check | Look in |
|---|---|
| Every headline number | [`docs/study_numbers.json`](study_numbers.json) |
| Cost, time and accuracy per system | [`systems.csv`](../results/live/dev_hard_reasoning_off/summaries/systems.csv) |
| Raw model answers | [`results/live/`](../results/live) |
| Exact prompts | [`prompts/`](../prompts) |
| Setup and live runs | [RUNNING.md](RUNNING.md) |

Live reruns will not match exactly, because the models are not deterministic and hosted versions change.

**Phase reports:** [Phase 2](phase2_dev_report.md) · [Phase 3](phase3_headroom_report.md) · [Phase 4](phase4_hard_pools_and_reasoning_control.md) · [Phase 5](phase5_reasoning_off_final.md) · [Protocol](experimental_protocol.md)

## 14. Glossary

| Term | Meaning |
|---|---|
| **Candidate pool** | The list of moves a selector can choose from |
| **Hybrid** | A system where one model proposes and another chooses |
| **Lookahead** | The predicted state after a move, shown next to it |
| **Logprob judge** | An ordinary LLM whose first-token probabilities are read as a choice |
| **Pool ceiling** | The number of states whose pool contains an optimal move. No selector can beat it |
| **Regret** | Extra moves caused by a choice compared with the best one |
| **Trap move** | A move that looks like progress but must later be undone |
