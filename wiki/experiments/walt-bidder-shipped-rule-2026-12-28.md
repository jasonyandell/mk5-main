---
title: Walt's forecast in the rule Zeb ships, against the bidder Zeb ships (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Registration

Written before any scored game, at 3b3df5e5 (`waltbid` with the new tokens; its default is unchanged). In [[walt-bidder-shipped-zeb-2026-12-28]] Walt's bidder on one fixed cutoff came out level with
the bidder Zeb ships, which also prices the match score, may bid two marks (84), and overcalls an opponent when that beats passing. Here
Walt gets the same rule, so the main difference left is whose forecast goes into it.

- **A** `waltbid:k1,n160,m8,c0.7,met,over,contested+walt:k1,n160,m8`
- **B** `zeb:n160,met,over,cal,contested+walt:k1,n160,m8`

Walt plays every seat. Two differences besides the forecast remain: A's cutoff is 0.70 and B's is 0.80, and A has no calibration.

**No calibration for Walt.** Zeb's `cal` shrinks his forecast when an opponent holds the bid, and was fitted on his forecast. Before choosing we asked
whether Walt's needs one. The saved games of the three earlier matches hold 1,201 distinct point contracts bought over an opponent with
Walt playing every seat. Walt's raw forecast for the same hand, trumps and bid averages 0.602, and 0.595 of them made. The fitted
line, logit(made) = a + b · logit(forecast), has a −0.002 [−0.155, +0.158] and b 0.924 [0.793, 1.097] (400 resamples of whole deals), so "no change" (0, 1)
is inside both, and A takes no `cal`. Zeb's bidder picked 830 of those contracts, and Walt's hand-only rule never went under his cutoff, so
low forecasts are seen only on hands Zeb chose.

**The cutoff.** Chosen on old deals, base seeds 7400 to 7431 (64 pairs, 128 games each, marks capped at seven). At 0.70 this bidder led
the one Zeb ships by +0.594 [+0.086, +1.125] and won 70; at 0.80 it was −0.023 [−0.523, +0.453] and won 64. On the same deals 0.70 is
worth +0.617 [+0.016, +1.211] more. The better of two is chosen here, so its margin there is a flattering one and counts for nothing below.

**Games.** 64 fresh mirrored pairs, 128 games to seven marks: 32 shards of two pairs, base seeds 7500 to 7531, none used before in this
series. No interim look, no extension, no pooling with earlier matches. The report runs once, after all 32 shards are in.

- **Primary:** mean A minus B marks a game with each side's marks capped at seven, since a failed late mark bid runs the score past the end
  without changing who won. 10,000 resamples of whole pairs (Python `Random(370)`), 95% from sorted indices 249 and 9749. An edge for Walt
  only if the lower end is above zero, for Zeb only if the upper end is below, otherwise unresolved. Chance is zero.
- **Also reported, no claim:** the margin as the arena scores it; games won; contracts, mean bid and make rate by bidder; winning calls by
  who held the bid; each forecast against makes.

Expected: Walt ahead by about 0.3, more likely than not unresolved, since 64 pairs give an interval of about ±0.5.

**Saved prices.** The runner is 0385's. One unscored pair (base seed 7399, 24 hands, 14 of them A's contracts) was played plain, from an empty store, and again from the
full one: hands, games and snapshots came out byte for byte the same.

## Result

**Unresolved, by the width of a line.** Walt won **67/128** games. The registered margin, marks capped at seven, is **+0.469 marks a game
[0.000, +0.953]** (chance is zero). The rule asked for a lower end above zero, and it is exactly zero, so this is not an edge
for Walt. It leans his way: we expected +0.3 and unresolved.

As the arena scores it the margin is +0.703 [+0.195, +1.234]. That interval clears zero, but it was registered as no claim, and for this
reason: it counts 32 marks Walt's side and 2 Zeb's scored past seven, after the game was won.

Pairs up / level / down for Walt: 39 / 3 / 22.

| Bidder | Contracts | Mean bid | Made | Forced |
|---|---:|---:|---:|---:|
| Walt | 651 of 1,351 (48.2%) | 35.0 | 61.8% | 9 |
| Zeb | 700 (51.8%) | 40.6 | 55.6% | 16 |

With the overcalls Walt buys half the contracts; on his fixed cutoff he bought a quarter ([[walt-bidder-shipped-zeb-2026-12-28]], other deals).

| Winning call, forced ones left out | Walt | Zeb |
|---|---:|---:|
| Point bid, first to speak up | 250, 77.2% made | 149, 83.2% |
| Point bid over the other side | 370, 50.5% | 445, 46.5% |
| Mark bid | 22, 86.4% | 90, 52.2% |

## Forecast at the winning call

Mean own forecast before any calibration → share made, forced contracts left out. The lower end belongs to the bin.

| Forecast | Walt | Zeb |
|---|---|---|
| under .70 | 333, .452 → .480 | 443, .440 → .406 |
| .70 to .75 | 176, .720 → .773 | 20, .724 → .700 |
| .75 to .80 | 82, .767 → .744 | 18, .774 → .722 |
| .80 to .85 | 28, .822 → .714 | 117, .818 → .795 |
| .85 to .90 | 13, .865 → .923 | 55, .869 → .873 |
| .90 to .95 | 4, .917 → 1.000 | 15, .925 → .933 |
| .95 through 1 | 6, .964 → 1.000 | 16, .970 → 1.000 |
| Overall | 642, .598 → .621 | 684, .580 → .553 |

## What this does not show

- That Walt's bidder beats the one Zeb ships. The old deals that chose the cutoff also leaned his way, but they chose it, so the two may not
  be added together.
- That Walt's forecast is the better one. The cutoffs differ (0.70 and 0.80), and on the old deals the cutoff alone was worth 0.6 marks.
  Zeb's shipped rule at 0.70 has not been tried.
- Anything with Zeb playing the hands, or about what Walt's forecast costs in time.

## Run notes

The registration is 205a3e7d, before any scored game. All 32 shards were in before the report ran on them, and it ran once; the script had been
tried on the old deals first. It counts every margin twice, from the score sheet and rebuilt from the hands, and the two agree.
Mirrored games opened on the same deal in 48 of 64 pairs. The match took 41 minutes on two to ten cores of a crowded Mac.

Games, hands, snapshots, forecasts, moves and scripts are on the shared Mac at `~/code/shared/walt-bidder-0394/`, with SHA256SUMS. They
are not on Hugging Face yet: this Mac has no login there.
