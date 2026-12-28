---
title: Walt's and Zeb's forecasts in one bidding rule, both at cutoff 0.70 (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: active
---

## Registration

Written before any scored game, at 676028b2; no player code changes for this match. In [[walt-bidder-shipped-rule-2026-12-28]] Walt's
forecast sat in the rule Zeb ships (match pricing, the mark bid, overcalls) and leaned ahead of the bidder Zeb ships, unresolved. The
cutoffs differed there, 0.70 against 0.80, and on old deals the cutoff alone was worth 0.6 marks to Walt. Here both use 0.70.

- **A** `waltbid:k1,n160,m8,c0.7,met,over,contested+walt:k1,n160,m8`
- **B** `zeb:n160,c0.7,met,over,cal,contested+walt:k1,n160,m8`

Walt plays every seat. One difference besides the forecast remains: B keeps `cal`, the calibration over an opponent's bid that was fitted
on Zeb's forecast. Walt's was found to need none, so each forecast goes in as it is meant to be used. B at 0.70 is not the bidder Zeb
ships, and 0.70 was chosen for Walt, not for Zeb.

**Games.** 64 fresh mirrored pairs, 128 games to seven marks: 32 shards of two pairs, base seeds 7600 to 7631, none used before in this
series. No interim look, no extension, no pooling with earlier matches. The report runs once, after all 32 shards are in.

- **Primary:** mean A minus B marks a game with each side's marks capped at seven. 10,000 resamples of whole pairs (Python
  `Random(370)`), 95% from sorted indices 249 and 9749. An edge for Walt only if the lower end is above zero, for Zeb only if the upper
  end is below, otherwise unresolved. Chance is zero.
- **Also reported, no claim:** the margin as the arena scores it; games won; contracts, mean bid and make rate by bidder; winning calls by
  who held the bid; each forecast against makes.

Expected: Walt ahead by about 0.3, more likely than not unresolved, since 64 pairs give an interval of about ±0.5.

**Runner.** 0394's, with saved forecasts and moves, which it had shown to change no byte of the output. Only B's cutoff is new. One
unscored pair of games (base seed 7399) is run first to see that it starts and finishes.
