# Can one-pass decision models choose actions for an LLM planner?

An exploratory study in Blocksworld, with code, raw model outputs and every result, including the failures.

**Short answer: not in this setting.** Letting Jev, Gemini Decision 1 or a logprob judge choose among DeepSeek V4.1 Flash's proposed moves never beat asking DeepSeek directly.

**[Read the study](STUDY.md)** · [Is it worth it?](STUDY.md#7-is-it-worth-it) · [Run the code](docs/RUNNING.md)

![Complete systems with reasoning off](docs/figures/fig2_reasoning_off_systems.png)

## Main results (12 hard states)

| System | Optimal moves | List-price cost | Time |
|---|---|---|---|
| DeepSeek, reasoning on | 12/12 | $0.0419 | 833 s |
| DeepSeek, reasoning off | 8/12 | $0.0005 | 31 s |
| Best of 32 hybrid combinations | 7/12 | $0.0052 | 158 s |
| Best with an external selector (Gemini) | 6/12 | $0.0010 | 53 s |

- With reasoning on, the planner was already perfect, so a selector had nothing to add.
- With reasoning off, the planner left the optimal move out of its proposals in 4 of 12 states, and the external selectors often missed it when it was there.
- Misleading lookahead hurt the selectors, most clearly Gemini.

## Is it worth it?

- **Keep investing in this form?** No.
- **Submit as a paper today?** No. The samples are small, and there is one environment and one planner.
- **Share as an honest negative result and a reusable test harness?** Yes.

This is a pilot on development data. The 100-state held-out set was never used, and nothing here shows that such hybrids fail in general.

## What is in here

| Path | Contents |
|---|---|
| [`STUDY.md`](STUDY.md) | The full study: method, results, limitations, verdict |
| [`docs/`](docs) | Report for each phase, protocol, dated research log, how to run |
| [`data/`](data) | Development, hard development and unused held-out states |
| [`prompts/`](prompts) | Every prompt |
| [`results/live/`](results/live) | Raw model outputs, spending ledger, failed and archived runs |
| [`src/`](src), [`scripts/`](scripts), [`tests/`](tests) | Harness, analysis and 93 offline tests |

## Check the numbers (no API keys needed)

```
pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce_study.py
```

## Authors

Ahmed Khaled ([ahklsfg](https://github.com/ahklsfg)) and Ahmed Yasser ([Homd11](https://github.com/Homd11)). Prepared with AI assistance (Claude Code).

## License

[MIT](LICENSE)
