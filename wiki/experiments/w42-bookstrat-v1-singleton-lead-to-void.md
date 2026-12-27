---
title: W42 BookStrat v1 — lead a singleton, then trump, against Lens(ev)
kind: experiment
status: complete
first_seen: 2026-06-06
last_updated: 2026-12-27
---

## Question

Does "lead a lone off-suit domino to make a void, then trump that suit" gain points when it is played as a plan of
several steps? [[w42-bookval-v1-wave2-void-creation]] had tested only the first step.

## Method

Run on 2026-06-06. The first and only build of [[book-strategy-player]]: one strategy, falling back to `Lens("ev")`
([[w42-lens-v1-utility-head-to-head]]), against plain `Lens("ev")`. 500 deals, each played from both sides (1,000
hands), 10 sampled worlds a decision, every bid 30. With no strategies loaded, the player made the same move as the
baseline at every decision of 100 hands.

## Result

**No difference could be shown: −0.58 points a hand [−1.43, +0.27]**, resampling the 500 deals.

| what happened to the plan | hands | mean margin | ± 95% |
|---|---|---|---|
| never recognized | 765 | −0.76 | 1.63 |
| led the singleton, no chance to trump | 191 | +1.28 | 3.52 |
| led it and trumped | 38 | −5.74 | 7.14 |
| led it, missed the chance | 6 | −4.00 | 12.8 |

The plan started in 235 hands of 1,000 and finished in 38. No row differs from zero. The rows are also sorted by
what happened after the lead, so they cannot say whether the lead was a good idea.

## What it does not show

- It is not a verdict on the book. The baseline's values come from the oracle, which sees all four hands
  ([[the-wall]]), and the other seats play by them too.
- The plan as coded trumps a trick partner is already winning. That is a flaw of the encoding.
- The interval still allows a loss of 1.4 points a hand or a gain of 0.3.

## Record

This page, the code and the rows sat uncommitted in one worktree until 2026-12-27, so the wiki said the player was
never built. All of it is on branch `pins/book-strategy-player-2026-06` (`5621c71c`): the package in
`w42/book_strategy_player/` (its 241 tests pass), the run in `w42/book_strategy_player_v1_singleton/`. The June write-up gave
[−1.95, +0.86], which treats the two sides of a deal as unrelated hands. The match was not rerun.
