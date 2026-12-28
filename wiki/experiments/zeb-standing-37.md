---
title: "Will they let Zeb play 37?"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-28
status: complete
---

## Before play, roster 0182

In [[zeb-early-36-2026-12-27]] N36, 37 stood 2022/2123 with two seats
left and 1893/1950 with one. Only 570 and 557 respectively made it.
The #170 pooled 35–37 rates (199/1142 and 952/2084) give far too much
credit for someone rescuing us. With two left even zero gets .8257 × .571
= .4715 against .3256 for passing. With one left the threshold is just .131.

Test one change in contested fallback bidding over 36 with one or two left.
Price 37 with pooled retention 3915/4073, leaving higher alternatives alone.
Predict fewer raises and more wins at 36. Repeat #0106 seeds and grader,
256 duplicate pairs per arm. Require strictly more than 93 wins against 36,
at least 266 against 39, 335 against 40 and 256 against current Zeb, each
out of 512. This tests a response fit on the same opponent and deals.

## Results, roster 0292

All four gates passed. The grader checked completion, sides, hand seeds and
dealt tiles for 256 pairs per arm (2,048 games). Intervals resample whole
pairs 10,000 times with seed 61. Current means the pre-change bidder.

| Opponent | Wins / 512 | Gate | 95% win interval |
| --- | ---: | ---: | ---: |
| 36 opener | 260 | >93 | 46.48–55.08% |
| 39 opener | 266 | ≥266 | 48.05–56.05% |
| 40 opener | 335 | ≥335 | 61.33–69.34% |
| Current Zeb | 259 | ≥256 | 49.41–51.95% |

Against 36, raises fell from 4392/4474 to 1809/2279 opportunities.
Only 75 went to 37, down from 4073. Most now went to 38 (1666).
The paired gain was 167 games, or 32.62 percentage points (95% interval
28.12–37.11). Mean mark margin improved from −3.139 to −0.408 per game.

The 39 and 40 win counts matched their baselines exactly. The head-to-head
interval includes parity. Test fresh deals and different opponents before
generalizing the gain against the opener used to fit the rule.

## Registered before play, roster 0307

Freeze tournament at aad3f165 and reuse 0292's pre/post binaries. Play
256 marks7 duplicate pairs per arm, swapping sides. Match old and new
against the same adaptive Demon with bait_bid 36 and separately 35,
FaceoffSpec seeds 0x30700024 and 0x30700023 respectively. Play new
against old at 0x30700048. Check completion, sides, hand seeds and tiles
and exclude overlap with 0106/0292. Bootstrap pair means 10,000 times
(seed 61, percentile 95%). Predict positive paired win gain at 36
(lower bound above zero), no directional prediction at 35 or head to
head. Report both paired differences and direct win rate against 50%.

## Fresh deals, roster 0307

The registered prediction passed. Against 36, Zeb gained 138 wins in
512 games, but still lost more than it won. The adaptive Demon saw Zeb
raise on 2,068 of 2,512 early opportunities over 36, down from 4,410 of
4,495. Of the 444 passes, 426 left the opponents playing 36 and Zeb set
them 261 times.

| Opponent | Old wins | New wins | Win gain in percentage points (95% CI) | Change in mean mark margin per game (95% CI) |
|---|---:|---:|---:|---:|
| Demon opening 36 | 91 | 229 | +26.95 [22.46, 31.45] | +2.262 [1.945, 2.574] |
| Demon opening 35 | 111 | 111 | 0 [0, 0] | 0 [0, 0] |

At 35 every pair had the same win count and margin under both versions.
The zero-width interval describes that sample. Directly against old Zeb,
new Zeb won 258/512, 50.39% [49.02%, 51.76%], with mean mark margin
+0.025 [−0.059, +0.109]. The gain repeated on fresh deals against 36.
Neither other comparison establishes a broader advantage.

All 1,280 pairs passed the registered checks through the cpu-slot run
and grader. The 9,111 distinct hand seeds were disjoint from the 13,391
in the earlier sample. Local records are in ~/code/local/zeb-0307/.
