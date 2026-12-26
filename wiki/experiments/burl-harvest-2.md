---
title: Burl harvest-2 + run-4 — first STaR self-sharpening test
kind: experiment
first_seen: 2026-04-26
last_updated: 2026-12-26
status: complete
---

## What

A 2000-decision [[burl]] harvest collected on fresh seeds from [corpus_train_chunk_4100-4199.pt](https://huggingface.co/datasets/jasonyandell/texas-42-joint-world-corpus/blob/main/corpus_train_chunk_4100-4199.pt) (gus corpus, bulk data on HF — see [[huggingface-assets]]) with the [[burl-star-run3]] **run-3c adapter** in the rollout loop (the [[preserve-thoughts]] winner from iter-1). Same `D_required_first` variant, same batched harness from [[burl-2000-harvest]], `--turn-cap 12` (bumped from cap=8 used in harvest-1, per the FORCED_COMMIT diagnosis). Output: `scratch/belief_trajectory_rollout/harvest_batched_20260426_031338/`.

Followed by **run-4 train**: filter-only SFT on the harvest-2 strict pool with the same recipe as run-3c (rank=8, lr=3e-5, 1 epoch, preserve-thoughts ON). Adapter: `scratch/belief_trajectory_rollout/star/adapters/run4_20260426_163325/`.

Followed by **run-4 eval**: the first 180 held-out decisions, `gi=0..179`, batched k=6 like base's second run, `--turn-cap 12`, `max_tokens=8192`, folded with base@180 and run-3c@180 in `STAR_EVAL_REPORT_2026-04-26.md` §"Run-4 fold".

## Why

The first [[star]] **self-sharpening** test for Burl: does run-3c rolling out generate a meaningfully different corpus than base-Burl rolling out, and does training on that sharper corpus produce a better adapter? This is the iter-1 → iter-2 question the project has been pointing at since [[iter-without-regression]].

If filter-only iter-2 closes the regret gap further, the simple loop "harvest → SFT → harvest with new adapter → SFT" is a viable curriculum. If iter-2 plateaus or regresses, the next move is changing the loss target ([[r1-rationalization]] on `BURL_BREAKS_CONSENSUS`, FORCED_COMMIT-as-negative).

## Headline result — neither round of training made Burl play measurably better

**The harvest is essentially indistinguishable from harvest-1 at the bucket level.** Strict pool moved 1062 → 1075 (+13 decisions, +1.2%). What did change: row count moved 2686 → 3893 (+45%) because run-3c is a chattier rollout (~3.16 → ~3.62 rows/decision). FORCED_COMMIT went 10.9% → 9.2%, with 12 turns instead of 8.

**It is also the largest test of run-3c.** Base gave up 1.80 [1.62, 2.00] a decision in harvest-1; run-3c gave up 2.05 [1.84, 2.27] in harvest-2: +0.25 [−0.03, +0.54]. The deals are equally hard (the [[gus]] policy head gives up 0.527 and 0.528).

**Run-4 is not measurably different from base:** −0.17 [−0.83, +0.54] against base's run in the same batches of six, +0.36 [−0.55, +1.29] against base's first run.

So filter-only training gave no gain in the first round, and there was nothing for the second to compound. [Script](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07/blob/main/belief_trajectory_rollout/star/did_the_adapter_play_better.py) and [full output](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07/blob/main/belief_trajectory_rollout/star/did_the_adapter_play_better.txt).

## Bucket comparison (harvest-1 vs harvest-2, n=2000 each)

| Bucket                      | harvest-1 (n) | harvest-2 (n) | Δ (dec) | Class |
|-----------------------------|--------------:|--------------:|--------:|-------|
| ALL_AGREE_CORRECT           |          860  |          873  |    +13  | gold (trivial) |
| BURL_ALONE_FIXES            |           14  |           13  |     −1  | gold (sharp) |
| BOTH_FIX                    |           52  |           37  |    −15  | gold |
| BURL_INDEPENDENT_RIGHT      |           88  |          103  |    +15  | gold (sharp) |
| BURL_FOLLOWS_PI_RIGHT       |           48  |           49  |     +1  | gold |
| **STRICT POOL TOTAL**       |     **1062**  |     **1075**  |   **+13** | — |
| → non-trivial gold          |          202  |          202  |      0  | — |
| BURL_BREAKS_CONSENSUS       |          299  |          295  |     −4  | loss (sharp [[r1-rationalization]]) |
| BURL_INDEPENDENT_WRONG      |          148  |          165  |    +17  | loss |
| ALL_AGREE_WRONG             |          100  |          110  |    +10  | loss |
| BURL_PARROTS_PI_WRONG       |           57  |           50  |     −7  | loss |
| QMEAN_ALONE_FIXES           |           37  |           31  |     −6  | loss |
| BURL_PARROTS_QMEAN_WRONG    |           41  |           45  |     +4  | loss |
| BURL_DRIFTS_FROM_PI         |           37  |           46  |     +9  | loss |
| FORCED_COMMIT               |          219  |          183  |    −36  | guarded (cap=12 win) |
| ILLEGAL (attempted `gi<2000`) |          0  |            0  |      0  | none |

**Correction:** the earlier `ILLEGAL=800` read was a denominator artifact, not a harvest-yield regression. Both harvest-1 and harvest-2 were launched with `--limit 2000` against 2800-row corpus chunks. `tag_corpus.py` iterated all 2800 per-decision rows and filled rows `global_idx=2000..2799` as placeholder `ILLEGAL` because those decisions were never attempted and therefore had no `trace_summary.json`. On the actual attempted range (`global_idx < 2000`), both harvests have 2000 decision dirs, 2000 trace summaries, and 0 ILLEGAL rows. The one harvest-2 quarantine entry was an orphan-wave sentinel at `gi=594..599`; those six traces are present after resume.

The non-trivial gold count is **identical at 202 rows** — the structural distribution of "where Burl is sharper than the bot consensus" is essentially fixed by the seed pool, not by the rollout policy. Same goes for `BURL_BREAKS_CONSENSUS` (299 → 295). Run-3c-as-rollout did not preferentially surface the kinds of decisions that filter-only training cares about.

## Run-4 result — three-way paired n=180

Eval: `scratch/belief_trajectory_rollout/star/eval/run4_eval_n180_cap12_run4_20260426_163325_20260426_181558/`. Wall 45.6 min batched. Rescored via `burl.eval.star_eval_report` against the K=200 belief-sampled E[Q] oracle ([[regret-eval]]).

| Metric                  | base@180 | run-3c@180 | run-4@180 |
|-------------------------|---------:|-----------:|----------:|
| decisions at a time     |     6    |      1     |     6     |
| turns allowed           |     8    |      8     |    12     |
| k1_pass (Δ ≥ 0)         |   60.6%  |    69.4%   |   62.8%   |
| match_oracle            |   55.6%  |    63.3%   |   58.9%   |
| match_bot               |   58.9%  |    65.6%   |   58.3%   |
| mean_signed_delta       |  −3.045  |   −1.829   |  −2.880   |
| mean_oracle_regret      |   3.13   |    1.92    |   2.97    |
| forced_commit_rate      |   11.1%  |    33.9%   |   9.4%    |
| thought_block_rate      |     —    |    ~95%    |   92.8%   |

The run-3c column is not a like for like: it played one decision at a time, and the harness made a third of its moves ([[burl-star-run3]]). Base and run-4 differ only in the adapter and the turns.

- run-4 vs base: 39 better, 24 worse, 117 same; −0.17 [−0.83, +0.54]
- run-4 vs run-3c: 27 better, 43 worse, 110 same; +1.05 [+0.22, +1.99], and +0.82 [−0.09, +1.88] where the model chose both times

## Reading

1. **Play quality**: no measurable change from base in either round.
2. **Commit discipline**: run-4 is forced on 9.4% of decisions. That is the turn cap: run-3c with the same 12 turns is forced on 9.2% ([[commit-discipline-collapse]]).

Filter-only SFT on a corpus of this shape stays at base's play quality, whichever policy generated the rollouts.

The "[[iter-without-regression]]" milestone holds at the *behavioral* level: no new pathology, thought-block emission held at 92.8%, schema clean.

## What this implies for next steps

With no gain from filter-only training to build on, the next lever is **the loss target**:

1. **[[r1-rationalization]] on `BURL_BREAKS_CONSENSUS` (n=295 in harvest-2, 299 in harvest-1)**: condition the model on the oracle answer and learn the *reasoning* that gets there. The sharpest STaR-shaped target the project has.
2. **FORCED_COMMIT-as-negative**: include FC decisions in training with a negative signal (counterfactual: the bot would not have forced). With 12 turns allowed there is little left for it to mend.
3. **Ratchet curriculum to trick 5**: harvest D_trick5_first to get away from the trick-0 bias of the current corpus.
4. **Fix/promote the corpus tagger's denominator handling** so future summaries count the harvested GI set, not every row in the source per-decision file.

None of these four ran before the family went dormant on 2026-05-07. The null this
page documents was the last word on filter-only STaR for Burl; the project pivoted to
a perf-sprint, then [[burl-chat]]/[[burl-lab]]/[[burl-microscope]], then
[[jud]] rather than changing the loss target as recommended here.

## Caveat

Only ~4000 total decisions across two harvests. Zeb plateaued only after hundreds of thousands of games. The null here may not carry over once the loss target changes. The simple "harvest → SFT → re-harvest → SFT" loop shows no gain at this scale.

## Open questions

- Does run-3c-rolled-out at trick 5 / trick 0 produce different bucket distributions, or is the harvest-2 distribution-parity a property of the seed pool independent of rollout policy?
- Does the corpus tagger need an explicit `--limit` / `--decisions` argument, or should it infer the harvested GI set from existing `decision_*` dirs?
- Should R1-rationalization on the 295 BBC rows start from base, now that neither adapter plays measurably better than it?

## Pointers

- Harvest dir: `scratch/belief_trajectory_rollout/harvest_batched_20260426_031338/`
- Harvest summary: `…/HARVEST_SUMMARY.md`
- Run-4 adapter: `scratch/belief_trajectory_rollout/star/adapters/run4_20260426_163325/`
- Run-4 eval: `scratch/belief_trajectory_rollout/star/eval/run4_eval_n180_cap12_run4_20260426_163325_20260426_181558/`
- Run-4 rescore JSON: `…/star_rescore.json`
- Three-way fold writeup: `scratch/belief_trajectory_rollout/star/STAR_EVAL_REPORT_2026-04-26.md` §"Run-4 fold"

## Links

[[burl]] [[star]] [[burl-2000-harvest]] [[burl-star-run3]] [[preserve-thoughts]] [[commit-discipline-collapse]] [[regret-eval]] [[learned-by-playing]] [[iter-without-regression]] [[r1-rationalization]] [[batched-eval-resilience]] [[batched-harvest-resilience]]
