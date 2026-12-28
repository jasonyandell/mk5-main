---
title: Does Walt's bidding edge survive 64 fresh mirrored pairs? (#254)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

## Registration

Freeze at 9975a78f before play. Repeat [[walt-bidder-2026-11-02]] with
`python -u -m arena.cli --team-a waltbid:k1,n160,m8,c0.8+walt:k1,n160,m8 --team-b heuristic+walt:k1,n160,m8 --n-games 128 --base-seed 249 --emit-snapshots scratch/block/snapshots.json --out-dir scratch/block`
through scripts/cpu-slot. Arena defaults to seven marks. Finish all 64 swapped pairs,
no interim decisions, no pooling with seeds 1 and 2. Retry failures on identical coordinates.

Primary: mean A minus B final marks per game. Resample 64 whole pairs with replacement
10,000 times (Python Random seed 249), percentile 95% interval (sorted indices 249 and 9749).
Call an edge only if the lower endpoint exceeds zero, a loss if the upper is negative,
otherwise unresolved. Expect +0.5 to +0.9. Describe game share, each side's contract
share, mean bid and make rate including forced contracts. Exclude forced 30s from
calibration. Compare Walt's mean forecast at actual bid and trump to observed makes
by side, overall and below .80 then .05 bins through 1 (last inclusive).

## Result

Walt won **71/128** (55.5%, 38 and 33 in the two seats). The margin was
**+0.445 marks/game [−0.063, +0.961]**. The registered interval includes zero.
The point estimate fell below the desk's expected range. The pilot's pooled
+0.90 remains plausible, as does a small loss. The interval in the raw arena
summary resamples individual games. The interval here keeps seat swaps together.

| Bidder | Contracts / 1,403 hands | Mean bid | Made | Forced |
|---|---:|---:|---:|---:|
| Walt | 318 (22.7%) | 32.5 | 82.7% | 8 |
| Heuristic | 1,085 (77.3%) | 30.4 | 57.0% | 12 |

The registration was committed as 0466d9a4 (rebased to a348af3a). The command above
supplies the snapshot path omitted in the registration. Six threads, five-minute
CPU slots, same coordinates on restart. We cached forecasts by sorted hand and
play choices by identical input batch. The final run alone supplies all scores.
The analysis joins snapshots to hand records and computes missing heuristic
prices with the same Walt planner. Raw files and scripts live on the shared Mac
at `~/code/shared/walt-bidder-0249/`. Run the archived report.py from a directory
containing the archive as scratch. This tests 160 worlds against the heuristic.
Champion size and cutoff selection remain open.
Against Zeb's bidder, on fresh pairs, Walt's lost by half a mark a game: [[walt-bidder-against-zeb-2026-12-28]].

## Calibration at the winning call

Each cell gives calls, mean predicted probability and observed make share.
Bins include the lower endpoint. The 20 forced contracts are out.

| Forecast | Walt | Heuristic priced by Walt |
|---|---|---|
| Below .80 | 0 | 883, .513 → .510 |
| .80 to .85 | 199, .817 → .804 | 57, .818 → .789 |
| .85 to .90 | 82, .864 → .866 | 46, .874 → .826 |
| .90 to .95 | 25, .912 → .920 | 40, .924 → .950 |
| .95 through 1 | 4, .980 → 1.000 | 47, .974 → .915 |
| Overall | 310, .839 → .832 (258 made) | 1,073, .580 → .572 (614 made) |

Walt's own calls came within one percentage point of the forecast overall.
Only four reached the highest bin. The clearest repeat from the pilot is
how rarely Walt takes the contract and how often it then makes the bid.
