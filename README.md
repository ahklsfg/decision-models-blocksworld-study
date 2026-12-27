<p align="center">
  <img src="docs/figures/banner.svg" width="100%" alt="Can a fast decision model choose moves for an LLM planner? An exploratory negative result in Blocksworld" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-exploratory%20pilot-fbbf24?style=flat-square&labelColor=0f1a2b" alt="Status: exploratory pilot" />
  <img src="https://img.shields.io/badge/offline%20tests-93-2dd4bf?style=flat-square&labelColor=0f1a2b" alt="93 offline tests" />
  <img src="https://img.shields.io/badge/API%20keys%20to%20reproduce-none-60a5fa?style=flat-square&labelColor=0f1a2b" alt="No API keys needed to reproduce" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-94a3b8?style=flat-square&labelColor=0f1a2b" alt="MIT license" /></a>
</p>

<p align="center">
  <a href="docs/REPORT.md"><b>Full report</b></a> &nbsp;·&nbsp;
  <a href="STUDY.md"><b>Paper-style study</b></a> &nbsp;·&nbsp;
  <a href="docs/RUNNING.md"><b>Run the code</b></a> &nbsp;·&nbsp;
  <a href="docs/research_notes.md"><b>Research log</b></a>
</p>

An LLM that reasons at length plans well but slowly. A decision model picks one option from a list in under a second. This project tests the obvious combination: **the LLM proposes moves, and the decision model chooses.**

> **It did not work here.** We tested 32 combinations on 12 hard states. Every one was less accurate, more expensive and slower than asking the same LLM directly with reasoning turned off.

## Results

![Optimal moves for each system](docs/figures/results.svg)

| System | Optimal moves | List-price cost | Time |
|:---|:---:|---:|---:|
| Direct answer, reasoning on | **12/12** | $0.0419 | 833 s |
| Direct answer, reasoning off | **8/12** | $0.0005 | 31 s |
| Best hybrid (DeepSeek selects) | 7/12 | $0.0052 | 158 s |
| Best with an external selector (Gemini) | 6/12 | $0.0010 | 53 s |

### Why the hybrids lost

1. **No room to improve.** With reasoning on, the planner was already perfect on these states.
2. **The right move was often missing.** With reasoning off, 4 of 12 candidate pools held no optimal move, so no selector could succeed there.
3. **Selectors missed it when it was there.** In pools with a real choice and an optimal move, Jev was right in 1 of 7 (original prompt) and 3 of 8 (diverse prompt).

**The reusable lesson:** before adding a selector, check that the generator makes mistakes *and* that the right answer is among its proposals.

## How it works

![Study design](docs/figures/architecture.svg)

An exact solver knows the true quality of every move, so no person or model has to judge the answers. Each move gets a **regret**: the number of extra moves it costs compared with the best choice.

### One real decision

This is the state in the banner (`devhard-007`, diverse prompt, reasoning off, no lookahead). DeepSeek proposed the best move, and all three external selectors passed it over.

| Proposed move | Regret | Chosen by |
|:---|:---:|:---|
| `move G onto C` | **0** | DeepSeek, directly and as selector |
| `move A to table` | 1 | Jev |
| `move A onto G` | 2 | Gemini, logprob judge |

It is an illustration, not the evidence. On `devhard-011` the reverse happened, and Jev recovered a move the direct answer had missed. [Both cases are in the report](docs/REPORT.md#8-two-worked-examples).

## Two more findings

**Misleading evidence is dangerous.** We showed selectors the predicted result of each move, then swapped the results of a best and a worst move. Gemini lost 10 correct decisions and gained none.

![Accuracy by lookahead condition](docs/figures/lookahead.svg)

**A fast selector does not make a fast system.** The hybrid still pays for the proposals.

![Cost against accuracy](docs/figures/cost.svg)

## What protects the numbers

| Risk | Safeguard |
|:---|:---|
| Subjective scoring | An exact breadth-first solver scores every move |
| Answers leaking into prompts | A test scans every prompt and payload for ground-truth hints |
| Unfair comparison | All selectors see the same options, order and evidence |
| Hidden costs | Hybrid totals include proposal and lookahead calls |
| Overspending | A budget guard checks each OpenRouter request before it is sent |
| Reporting only what worked | Failed runs are archived and [corrections are listed](docs/REPORT.md#10-mistakes-found-and-corrected) |

## What this does not show

- **Not a general verdict on hybrids.** There are 20 and 12 states, one environment, one planner and one sample per call.
- **Not a confirmed result.** These are development data, and the 100-state held-out set was never used.
- **Not peer reviewed** or independently replicated. See the [full limitations](docs/REPORT.md#11-limitations).

## Check it yourself

```bash
pip install -r requirements.txt
python -m pytest -q                  # 93 offline tests
python scripts/reproduce_study.py    # rebuilds the numbers from raw records
```

<details>
<summary><b>Repository map</b></summary>
<br>

| Path | Contents |
|:---|:---|
| [`docs/REPORT.md`](docs/REPORT.md) | The whole project explained in one place |
| [`STUDY.md`](STUDY.md) | Paper-style version with related work and references |
| [`src/environments/`](src/environments) | Blocksworld rules, exact solver and dataset generators |
| [`src/providers/`](src/providers) | Model adapters behind two small interfaces, plus offline mocks |
| [`src/experiments/`](src/experiments) | Proposal, lookahead, selection and analysis |
| [`src/utils/`](src/utils) | Budget guard, resumable storage and answer parsing |
| [`data/`](data), [`prompts/`](prompts) | Every state and every prompt |
| [`results/live/`](results/live) | Raw model outputs, spending ledger, failed and archived runs |
| [`docs/`](docs) | Protocol, phase reports and dated research log |

</details>

## Authors

**Ahmed Khaled** ([ahklsfg](https://github.com/ahklsfg)) and **Ahmed Yasser** ([Homd11](https://github.com/Homd11)). Prepared with AI assistance (Claude Code). Released under the [MIT license](LICENSE).
