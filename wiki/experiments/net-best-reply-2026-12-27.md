---
title: "Is the net's own tile the best answer to the net? Trick 3, exact"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## Summary

**Against the net, the net's own tile is a best one 59% of the time** where the choice matters: 0.586 [0.509, 0.663] of 157 live positions,
against 0.286 [0.263, 0.309] for a legal tile picked at random. On average it gives up 1.7 points in a hundred.

## The question

[[exact-hands-2026-12-27]] solved a few positions exactly with Zeb's field net in the other three seats. The net's own tile was sometimes
not the best one. Those deals were picked, not drawn, so they give no rate. This page draws a sample.

## Registration (committed before any of these deals was solved)

- **Deals.** `pour_make_s1001_n512_d5000`, deals 1000 to 1299, those with a pip suit for trumps, with the pour's own declaration. S0 bids 30. All
  four seats play the net (`zeb/net/margin_d250k_h128x64.fnet`) until S0 is to play with five tiles left. One position a deal.
- **Value.** S0's tile is worth the deals its side wins under S0's best plan, the other three playing the net, over the deals
  that fit the plays. Exact: `exact_net --tiles 5 --budget 100000000 --tally`, at this commit.
- **Live positions.** Those where the legal tiles are not all worth the same. The rest are counted and left out.
- **Primary:** the share of live positions where the net's tile is a best one, with its 95% interval over deals.
- **Chance baseline:** a legal tile picked at random, on the same positions.
- **Second read:** what the net's tile gives up, best value less its own, on live positions: mean, median and worst.
- A position over the budget is reported as unsolved, never replaced.

**Scope.** The field net, not Zeb: Zeb plans, and uses this net for the others. The best plan knows exactly how the other seats play, so
a gap is what a perfect reader of the net gains, not a mistake against real players. Make or set at 30, a uniform prior,
no auction read.

## Results (all 300 deals solved; none skipped, none over the budget)

| | |
|---|---|
| live positions | 157 |
| left out: one legal tile | 80 |
| left out: several legal tiles, all worth the same | 63 |
| **the net's tile is a best one** | **0.586 [0.509, 0.663]** |
| a random legal tile is a best one | 0.286 [0.263, 0.309] |
| the net's tile gives up, mean | 0.0174 [0.0112, 0.0236] |
| the net's tile gives up, median and worst | 0 and 0.2423 |

- **Usually right or nearly.** In more than half the live positions it gives up nothing. The mean comes from a tail of larger gaps.
- **The worst is deal 1104** (twos trumps, S0's side ahead 11 to 1). The net plays the 5-2 and wins 33,056 of 94,408 deals; the 4-0 wins 55,933.
- The slowest position took 23.8 s on three threads of a crowded machine; the whole run took 304 CPU-seconds.

## What it does not show

- That Zeb errs at this rate. This is the field net alone, and Zeb plans on top of it.
- That the best tile is better against other players. It is the best answer to this net, known exactly.
- Anything about other tricks, seats, bids or declarations. S0 is always the bidder, at 30, in the pour's declaration.

Every deal's line: `~/code/shared/ecfc36f70fd009adc4dab936/net-best-reply-2026-12-27.txt`.
