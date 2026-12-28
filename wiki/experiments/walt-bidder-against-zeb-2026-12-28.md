---
title: Walt's bidder against Zeb's, with Walt playing every seat (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: running
---

## Registration

Written before any scored game, at 910be530. [[walt-bidder-registered-2026-12-27]] tested Walt's
bidder against the heuristic only. Here the other bidder is Zeb's, at the same 160 worlds and the same rule: bid the
highest target some pip trump makes with probability at least 0.8, else pass. Only the forecast behind the rule
differs. Walt's plans against a random field, Zeb's against his field net. Walt (`k1,n160,m8`) plays all four seats.

- **A** `waltbid:k1,n160,m8,c0.8+walt:k1,n160,m8`
- **B** `zeb:n160,c0.8+walt:k1,n160,m8`. This is Zeb's hand-only rule, not the `met,over,cal,contested` bidder he ships.

64 mirrored pairs, 128 games to seven marks, `arena.cli` with `--emit-snapshots` through `scripts/cpu-slot`: 32 shards
of two pairs (`--n-games 4`), base seeds 3460 to 3491. All 32 finish before the report is run. No interim look, no
extension, no pooling with earlier seeds. A shard cut by the five-minute cap resumes on the same seed from saved
moves. A saved move is keyed by its whole position, and one trial pair (seed 9990, not scored) came out byte for byte
the same with the cache and without. That pair was seen: Walt won both games.

**Primary:** mean A minus B final marks a game. 10,000 resamples of 64 whole pairs (Python `Random(346)`), 95% from
sorted indices 249 and 9749. An edge for Walt only if the lower end is above zero, for Zeb only if the upper end is
below, otherwise unresolved. Chance is zero. Expected: within half a mark of zero, leaning to Zeb.

**Also reported:** games won, each side's contract share, mean bid, make rate and forced contracts, and each side's own
forecast at its winning call against makes, in bins of 0.05 from 0.80, forced 30s left out. Descriptive: each side's
calls priced by the other's forecast.
