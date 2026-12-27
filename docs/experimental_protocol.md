# Experimental protocol (pilot v1)

Status: exploratory. Nothing here supports a confirmatory claim.

## Question

Can a one-pass decision model select good next actions for an LLM planner when
its evidence is lookahead written by that LLM, and how does it compare with a
conventional LLM evaluator given identical options and evidence?

## Unit of analysis

One decision state per planning instance (state, goal). 20 development and 100
held-out states, 4 to 6 blocks, generated from seed 42. Each state has at least
one optimal and one suboptimal legal move, an optimal solution of at least 2
moves, and at most 12 legal moves. Difficulty mix by optimal length: 30% easy
(2-3), 40% medium (4-5), 30% hard (6+). One state per instance keeps items
independent, so a plain paired bootstrap over tasks is appropriate.

Ground truth: `regret(s, a) = 1 + d(next, goal) - d(s, goal)` from exact BFS.
Any zero-regret action is correct.

## Conditions

Pools: `llm` (generator's valid distinct candidates, up to 4) and `legal`
(complete legal set; diagnostic that removes the generation bottleneck).

Evidence shown with each option:

| Name | Content |
|---|---|
| none | action only |
| exact | true successor state |
| llm | generator's predicted successor, shown uncorrected |
| corrupt25/50/100 | that share of options shows a real successor of a different move |
| swap | successors of one optimal and one worst option exchanged |

Evaluators: `llm`, `jev`, optional `logprob`. Baselines: direct generation,
random (exact expectation), oracle (pool ceiling).

## Changes made to the original specification, and why

1. **`swap` condition added.** Random corruption frequently leaves the
   apparently best option unchanged, so it cannot separate "robust" from
   "evidence happened to be harmless". `swap` always points the evidence at a
   bad move. `followed_misleading_rate` is the direct measure of whether an
   evaluator follows wrong evidence.
2. **Random and oracle baselines are computed exactly** from each pool instead
   of sampled, removing noise.
3. **One state per instance**, so no clustering correction is needed.
4. **3-block instances excluded.** They are near-trivial and would inflate
   Outcome A (no headroom). If direct accuracy on dev is above roughly 90%,
   raise the sizes in `scripts/generate_dataset.py` before touching eval.
5. **Legal-set diagnostic capped at 12 legal moves** to keep single-letter
   labels. This excludes very flat states (many blocks on the table).
6. **Budget check uses max(estimate, worst billed request)**, because an
   estimate that is too low would otherwise allow slow overspend.
7. **Extra candidates beyond 4 are counted and ignored**, not used.

## Known limitations to state in any write-up

- Blocksworld is widely known; models may have seen it. Results may not
  transfer to domains without a clean state notation.
- One-step lookahead only. Regret is bounded by 2 because moves are
  reversible, so "mean regret" has a narrow range; accuracy is the main metric.
- The `llm` evaluator and the generator are the same model in the first run,
  so "self-selection" and "conventional evaluator" coincide.
- Jev receives rules and state as `state` and each option as a criterion
  description; the LLM receives one prompt. The information is identical, the
  packaging is not.
- With about 100 states, only differences of roughly 15 points or more in
  accuracy will be distinguishable from noise.
- Corruption replaces a successor with another real successor, which a careful
  evaluator can detect by simulating the move. That is intended: it measures
  detection versus trust.

## Freeze rule

Prompts, dataset, and evaluator settings are fixed after the development
phase. Any prompt edit bumps `PROMPT_VERSION`. Held-out results are never used
to tune anything.

## Mapping to decision criteria

| Outcome | Where to look |
|---|---|
| A little headroom | `direct.csv` accuracy near 1; `candidates.csv` oracle near direct |
| B poor generation | `oracle_accuracy_all_tasks` low, `invalid_action_rate` high |
| C selection advantage | `paired.csv` evaluator rows, pool `llm` and `legal`, lookahead `none` |
| D no specialization | jev vs logprob and jev vs llm intervals include 0 |
| E evidence quality matters | `lookahead_vs_none`, `corrupt_vs_exact`, `followed_misleading_rate` |
| F no transfer | `closed_loop.csv` vs static accuracy |
| G nothing | all of the above flat |
