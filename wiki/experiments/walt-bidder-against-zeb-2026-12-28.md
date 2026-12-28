---
title: Walt's bidder against Zeb's, with Walt playing every seat (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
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

## Result

**Zeb's bidder is ahead.** Walt won **58/128** (45.3%; 30 and 28 in the two seats), a margin of
**−0.508 marks/game [−0.914, −0.102]**. The interval excludes zero, so by the registered rule this is an edge for Zeb.
Of the 64 pairs, Walt came out ahead in 20, level in 10 and behind in 34. We expected Zeb's side but less than
half a mark, so this is just past the guess.

| Bidder | Contracts / 1,399 hands | Mean bid | Made | Forced |
|---|---:|---:|---:|---:|
| Walt | 619 (44.2%) | 32.1 | 83.2% | 42 |
| Zeb | 780 (55.8%) | 32.2 | 80.5% | 48 |

They bid as high as each other and make about as many. Zeb takes five contracts for Walt's four.

## Calibration at the winning call

Calls, mean own forecast → share made. The lower end belongs to the bin. The 90 forced contracts are out.

| Forecast | Walt | Zeb |
|---|---|---|
| .80 to .85 | 386, .818 → .832 | 457, .818 → .803 |
| .85 to .90 | 146, .868 → .877 | 180, .866 → .800 |
| .90 to .95 | 36, .914 → .944 | 68, .917 → .956 |
| .95 through 1 | 9, .973 → 1.000 | 27, .979 → .963 |
| Overall | 577, .839 → .853 (492 made) | 732, .845 → .822 (602 made) |

Both forecasts are within about two points of the makes overall. Zeb's .85 to .90 bin runs 6.6 points hot, on 180 calls.

**Each side's calls, priced by the other (descriptive).** Walt puts Zeb's 732 calls at .782 on average, and they made
.822. He would have passed at 400 of them, by his own number under 0.8, and those made 315 (78.8%). Zeb puts Walt's
577 calls at .850 (.853 made), with 138 under 0.8 that made 109 (79.0%). So a likely reason for the margin is the
contracts Walt lets go: hands he prices just under the line that make nearly four times in five. This was not a
registered test, and the calls are selected by the auction. The test is a lower cutoff for Walt.
That test is [[walt-bidder-cutoff-2026-12-28]]: at 0.70 Walt's bidder comes out ahead of Zeb's.

## What this does not show

- One size (160 worlds), one cutoff, one Mac, straight pip trumps, and Walt playing every seat. Zeb's own play and the
  bidder he ships, with match equity and overcalls, were not here.
- [[walt-bidder-registered-2026-12-27]] had Walt at +0.445 [−0.063, +0.961] over the heuristic. The two margins come from
  different tables and do not add up to a rating.

## Run notes

The registration is commit cf623e03. After it, the shards went from two threads to one, and were restarted once to run
at the usual priority. Neither can change a move, since each depends only on its position. A process listing showed the
running marks of five unfinished shards about four minutes in. Nothing was changed on their account, and the report was
run once all 32 were in. The scripts are as they were at registration (sha256 of `play.py` 2ae7f4d0, `report.py`
9f733a0b). `fill.py`, for the cross prices, was written during the run.

Games, hands, snapshots, forecasts, moves and scripts are on the shared Mac at `~/code/shared/walt-bidder-0346/`, with
SHA256SUMS. They are not on Hugging Face yet: this Mac has no login there.
