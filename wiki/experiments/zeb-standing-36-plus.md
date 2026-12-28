---
title: "Pricing contested overcalls of 36+ as standing"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Motivation from roster 0307

In [[zeb-standing-37]] (`~/code/local/zeb-0307/games/`), special-casing `36 -> 37` raised Zeb's
wins against the 36-opening Demon from 91 to 229/512 on fresh deals, but left two structural leaks:

1. **35 -> 36 raises on hopeless hands.** In `N35`, facing an early 35 with one or two seats still
   to speak, Zeb raised to 36 on 4,752 of 4,965 turns (2,317/2,405 with one left, 2,435/2,560 with
   two) and passed only 15 times. Of those 4,752 raises, 4,567 stood (96.1%) and only 1,591 made
   (34.8%). Zeb won 111/512 games (21.7%, −2.57 marks/game).
2. **Non-monotone jumps to 38 over 36.** Pricing 37 at `keep = 3915/4073` (0.9612) while leaving
   `opp:1:38` and `opp:2:38` at 0.5735 made `keep(bid)` decrease from 37 to 38. Because
   `over_set = 0.571` exceeds `p_make` on weak hands, weak hands jumped over 37 to 38 to collect
   the larger rescue term `(1 - keep) * 0.571`. In `N36`, Zeb jumped to 38 on 1,875 of 2,512 early
   opportunities (831 with one left, 1,044 with two); 1,799 stood (95.9%) and only 580 made (32.2%).
   The same jump appeared even in `H` (Zeb vs Zeb): with one seat left over 36, Zeb jumped to 38
   69/129 times (63 stood, 21 made).

## The change

Replace the ad-hoc `38`, `41`, and `need == bid == 37` overrides in `arena/match_equity.py`,
`arena/zeb_bid.py`, and `zeb/match.js` with one monotone rule: in `ZEB_ODDS_CONTESTED` /
`CONTESTED_KEEP`, price every contested overcall of 36 or higher (`36..41`, band `"36"`) with
`keep = 1.0` when an opponent holds the high bid (`("opp", 1, "36"): 1.0`, `("opp", 2, "36"): 1.0`).
Bids of 30–34 (`"low"`) and 35 (`"high"`) are untouched, as are the frozen `#160` odds (`ZEB_ODDS`)
and uncontested (`holder == "none"`) turns.

Consequences:
- Over an opponent's 35 or higher (`need >= 36`), `take(bid, p_make) = p_make`, which is
  non-increasing in `bid`, so `overcall` never jumps over `need` on a weak hand.
- An overcall of 36+ must clear `pass_ours` on its own calibrated make probability (`> 0.3702` with
  one seat left, `> 0.3256` with two, `> 0.4420` last to speak) rather than counting on a rescue
  from behind. This addresses early 35, early 36, and the remaining early 39 leak
  ([[zeb-early-39-2026-12-27]] § Limits) uniformly.

## Registered before play, roster 0350

Baseline (`main`): native Zeb 0.4.1 contested with `origin/main`'s `zeb/match.js`
(sha256 `993965f79d0188b0410e3374b0a2006f36cefed755322c1ac3489ed3d6af3589`).
Candidate (`new`): same binary with updated `zeb/match.js`
(sha256 `ad38711a2acf9b8ad4a25841c6e5e9eb3b7929ace8d076dfe176ff06eb3fd3a4`).

Play 256 `marks7` duplicate pairs per arm (512 games per arm, swapping sides), all pairs completed
with no early stopping, through `scripts/cpu-slot`:

- **S35 / N35**: `main` and `new` against adaptive Demon (`bait_bid=35`), `FaceoffSpec` seed
  `0x35000023`.
- **S36 / N36**: `main` and `new` against adaptive Demon (`bait_bid=36`), `FaceoffSpec` seed
  `0x35000024`.
- **S39 / N39**: `main` and `new` against adaptive Demon (`bait_bid=39`), `FaceoffSpec` seed
  `0x35000027`.
- **S40 / N40**: `main` and `new` against adaptive Demon (`bait_bid=40`), `FaceoffSpec` seed
  `0x35000028`.
- **H**: `new` against `main`, `FaceoffSpec` seed `0x35000048`.

The grader verifies completion, sides, hand seeds, dealt tiles, and disjointness of all hand seeds
from 0106/0292 (`~/code/local/zeb-0182/`) and 0307 (`~/code/local/zeb-0307/`). Intervals are 95%
percentile bootstraps over whole pairs (10,000 resamples, seed 61).

**Merge gates (all five must hold):**
1. Strict win-rate gain vs Demon 35: lower bound of `N35 - S35` paired 95% CI > 0.
2. Strict win-rate gain vs Demon 36: lower bound of `N36 - S36` paired 95% CI > 0.
3. No regression vs Demon 39: `N39 - S39` paired 95% CI not wholly below 0.
4. No regression vs Demon 40: `N40 - S40` paired 95% CI not wholly below 0.
5. No regression vs current Zeb (`main`): `H` win-rate 95% CI not wholly below 50%.

Runner and grader live in `~/code/local/zeb-0350/`.

## Results (0422)

All 2,304 pairs completed. Two of 18,328 distinct hand seeds (1621026388 and 3146084413)
also occur among 22,502 prior seeds, in 0307 N36 pair 019 and 0350 H pair 012.
The registered grader stopped at disjointness. For diagnosis only, I replaced that assertion
in memory with a check for exactly two overlaps and retained every game and all other checks.

| Opponent | Baseline → candidate wins / 512 | Win gain in percentage points (95% interval) | Gate |
|---|---|---|---|
| 35 | 134 → 323 | +36.91 [31.84, 41.80] | pass |
| 36 | 234 → 306 | +14.06 [10.16, 18.16] | pass |
| 39 | 245 → 328 | +16.21 [12.30, 20.31] | pass |
| 40 | 324 → 325 | +0.20 [−0.59, 0.98] | pass |
| Current Zeb | 252 candidate wins | 49.22% win rate [47.27%, 51.17%] | pass |

The four Demon comparisons meet freshness. The direct match needs a fresh replication
before integration. Candidate ab7ea1b6 stays on roster/0350.

## Replacement registration (0423)

Before play, replace all H pairs with FaceoffSpec seed 0x42300048, using the same
0350 binaries, pair count, bootstrap order and five gates. Retain all eight Demon
arms. Reject any replacement hand seed found in any prior directory or any 0350
game including discarded H. Check the first 32 hands with redeal counts 0–7
before play and every actual hand afterward. Scripts and games in ~/code/local/zeb-0423/.

## Replacement result (0423)

All 256 pairs finished through cpu-slot. The 2,548 distinct replacement seeds
had zero overlap with the 40,828 distinct earlier seeds. The combined grade
verified 18,315 distinct seeds disjoint from the 22,502 pre-0350 seeds.
The candidate won 265/512 (51.76%, 95% interval 50.00–53.52%).
That passes the direct gate with the lower endpoint exactly at parity.
All four Demon rows above reproduced exactly. All five gates pass.
See ~/code/local/zeb-0423/results.txt and grade.py.
