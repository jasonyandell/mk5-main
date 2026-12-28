---
title: Walt's forecast in the rule Zeb ships, against the bidder Zeb ships (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: registered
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
