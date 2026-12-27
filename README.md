# Can one-pass decision models choose actions for an LLM planner?

An exploratory study in Blocksworld, with the test harness, raw model outputs and every result, including the failures.

**Short answer: not in this setting.** Across 32 combinations, letting a selector choose among DeepSeek V4.1 Flash's proposed moves never beat asking DeepSeek directly. The selectors were Jev, Gemini Decision 1, a logprob judge and DeepSeek itself.

**[Read the full study](STUDY.md)** · [Run the code](docs/RUNNING.md) · [Research log](docs/research_notes.md)

## The idea being tested

An LLM that reasons at length plans well but slowly. A decision model picks from a list of options in under a second, for a small fraction of a cent. So a hybrid looks attractive: let the LLM propose moves, and let the decision model choose.

![Study design: propose, look ahead, select, then score against an exact solver](docs/figures/architecture.svg)

| Step | What happens | What we varied |
|---|---|---|
| **1. Propose** | DeepSeek suggests up to 4 next moves | Two prompts, or skip this step and offer every legal move |
| **2. Look ahead** | Each move can be shown with the state it leads to | None, exact, written by DeepSeek, or deliberately corrupted |
| **3. Select** | A selector picks one move | Jev, Gemini, logprob judge, or DeepSeek itself |
| **Score** | An exact solver measures the damage | `regret` = extra moves the choice costs; 0 is optimal |

## One real example

State `devhard-007`, reasoning off, diverse prompt, no lookahead. Stacks are written bottom to top.

```
Current: [C] [E D B F A] [G]
Goal:    [C G A F E B D]
```

DeepSeek's legal proposals included the only optimal move:

| Proposed move | Regret | Chosen by |
|---|---|---|
| `move G onto C` | **0 (optimal)** | DeepSeek, both directly and as selector |
| `move A to table` | 1 | Jev |
| `move A onto G` | 2 | Gemini, logprob judge |

This case shows a selection failure. It is an illustration, not the evidence: on `devhard-011` the reverse happened, and Jev picked the optimal move that DeepSeek's direct answer had missed. The totals are below.

## Results (12 hard states)

![Complete systems with reasoning off](docs/figures/fig2_reasoning_off_systems.png)

| System | Optimal moves | List-price cost | Time |
|---|---|---|---|
| DeepSeek, reasoning on | 12/12 | $0.0419 | 833 s |
| DeepSeek, reasoning off | 8/12 | $0.0005 | 31 s |
| Best of 32 hybrid combinations | 7/12 | $0.0052 | 158 s |
| Best with an external selector (Gemini) | 6/12 | $0.0010 | 53 s |

**Why the hybrid lost:**

1. **No room to improve.** With reasoning on, the planner was already perfect on these states.
2. **The right move was often missing.** With reasoning off, 4 of 12 candidate pools contained no optimal move, so no selector could succeed there.
3. **Selectors missed it when it was there.** In pools with a real choice and an optimal move, Jev was right in 1 of 7 (original prompt) and 3 of 8 (diverse prompt).
4. **Wrong lookahead misled them.** In a separate 20-state test, swapping the predicted results of a best and a worst move broke 10 of Gemini's decisions and fixed none.

**The reusable lesson:** before adding a selector, check that the generator makes mistakes *and* that the right answer is among its proposals.

## How the study protects its numbers

| Risk | Safeguard |
|---|---|
| Subjective scoring | An exact breadth-first solver gives the true quality of every move |
| Answers leaking into prompts | A test scans prompts and payloads for regret, distances and optimal moves |
| Unfair comparison | Every selector sees the same options, order and evidence |
| Hidden costs | Hybrid cost and time include the proposal and lookahead calls |
| Stale cached answers | The cache key covers the exact prompt and every inference setting |
| Overspending | A budget guard checks each OpenRouter request before it is sent |
| Reporting only what worked | Failed and discarded runs are archived, and [corrections are logged](docs/research_notes.md) |

## What this does not show

- It does not show that such hybrids fail in general. There are 20 and 12 states, one environment, one planner and one sample per call.
- These are development data. The 100-state held-out set was never used.
- It is not peer reviewed or independently replicated. See the [full limitations](STUDY.md#6-limitations) and [our verdict on whether to continue](STUDY.md#7-is-it-worth-it).

## Check the numbers (no API keys needed)

```
pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce_study.py
```

The first Python command runs 93 offline tests. The second rebuilds the study's numbers from the raw records.

## Repository map

| Path | Contents |
|---|---|
| [`STUDY.md`](STUDY.md) | Method, results, limitations, verdict and references |
| [`src/environments/`](src/environments) | Blocksworld rules, exact solver, dataset generators |
| [`src/providers/`](src/providers) | Model adapters behind two small interfaces, plus offline mocks |
| [`src/experiments/`](src/experiments) | Proposal, lookahead, selection and analysis |
| [`src/utils/`](src/utils) | Budget guard, resumable storage, answer parsing |
| [`data/`](data), [`prompts/`](prompts) | Every state and every prompt |
| [`results/live/`](results/live) | Raw model outputs, spending ledger, failed and archived runs |
| [`docs/`](docs) | Protocol, report for each phase, dated research log |

## Authors

Ahmed Khaled ([ahklsfg](https://github.com/ahklsfg)) and Ahmed Yasser ([Homd11](https://github.com/Homd11)). Prepared with AI assistance (Claude Code).

## License

[MIT](LICENSE)
