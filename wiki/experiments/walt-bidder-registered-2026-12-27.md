---
title: Does Walt's bidding edge survive 64 fresh mirrored pairs? (#254)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

## Registration

Freeze at 9975a78f before play. Repeat [[walt-bidder-2026-11-02]] with
`python -u -m arena.cli --team-a waltbid:k1,n160,m8,c0.8+walt:k1,n160,m8 --team-b heuristic+walt:k1,n160,m8 --n-games 128 --base-seed 249 --emit-snapshots --out-dir scratch/block`
through scripts/cpu-slot. Arena defaults to seven marks. Finish all 64 swapped pairs,
no interim decisions, no pooling with seeds 1 and 2. Retry failures on identical coordinates.

Primary: mean A minus B final marks per game. Resample 64 whole pairs with replacement
10,000 times (Python Random seed 249), percentile 95% interval (sorted indices 249 and 9749).
Call an edge only if the lower endpoint exceeds zero, a loss if the upper is negative,
otherwise unresolved. Expect +0.5 to +0.9. Describe game share, each side's contract
share, mean bid and make rate including forced contracts. Exclude forced 30s from
calibration. Compare Walt's mean forecast at actual bid and trump to observed makes
by side, overall and below .80 then .05 bins through 1 (last inclusive).
