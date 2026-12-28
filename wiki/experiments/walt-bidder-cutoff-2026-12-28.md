---
title: A lower cutoff for Walt's bidder, against Zeb's (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Registration

Written before any game at a new cutoff, at ab3fa651. In [[walt-bidder-against-zeb-2026-12-28]] Walt's bidder lost to
Zeb's by 0.508 marks a game, both calling at 0.8, and Walt would have passed many hands of Zeb's that made. Here Walt's
cutoff comes down and nothing else moves. The rule stays the same: the highest target some pip trump makes with
probability at least the cutoff, else pass. So a lower cutoff opens more hands and also bids some of them higher.

- **A** `waltbid:k1,n160,m8,cX+walt:k1,n160,m8`
- **B** `zeb:n160,c0.8+walt:k1,n160,m8`, as before: Zeb's hand-only rule, not the bidder he ships.

What the knob does, on the 5,028 hands Walt priced last time (no play): he calls on 15.9% at 0.80, 21.6% at 0.75, 28.0%
at 0.70 and 35.9% at 0.65. Zeb calls on 18.6% of his 4,906.

**Development.** X in 0.75, 0.70, 0.65 on the old 64 mirrored pairs (base seeds 3460 to 3491, two pairs each), where
0.80 is already played. The X with the largest mean margin is frozen; a tie goes to the higher X. All 96 shards finish
first. These games choose the cutoff and support no claim, since those seeds suggested the idea.

**Test.** The frozen X on 64 fresh pairs, 128 games to seven marks: 32 shards, base seeds 7300 to 7331. Walt at 0.80 plays
the same 64 pairs. No interim look, no extension, no pooling with development.

- **Primary:** mean A minus B marks a game at X. 10,000 resamples of whole pairs (Python `Random(370)`), 95% from sorted
  indices 249 and 9749. An edge for Walt only if the lower end is above zero, for Zeb only if the upper end is below,
  otherwise unresolved. Chance is zero.
- **Secondary:** the margin at X minus the margin at 0.80, pair by pair, same bootstrap. The lower cutoff helps only if
  the lower end is above zero.

Also reported: games won, contract share, mean bid, make rate, and each side's own forecast at its call against makes.
Expected: X gains about 0.3 on 0.80 and stays level with Zeb or a little behind, with the primary unresolved.

The runner is the last page's, with saved moves. Two shards at 0.80 replayed from the saved moves came out byte for byte.

## Development, and what is frozen

64 old pairs, 128 games a row; each row shares its deals with the others. These numbers chose the cutoff and prove nothing.

| Walt's cutoff | Marks a game over Zeb at 0.80 | Games won | Walt's contracts | Walt made | Zeb made |
|---|---:|---:|---:|---:|---:|
| 0.80 (last page) | −0.508 [−0.930, −0.102] | 58 | 44.2% | 83.2% | 80.5% |
| 0.75 | +0.172 [−0.258, +0.609] | 64 | 52.9% | 78.9% | 80.8% |
| **0.70** | **+0.781 [+0.414, +1.148]** | 78 | 62.0% | 75.5% | 82.4% |
| 0.65 | +0.758 [+0.305, +1.211] | 77 | 68.6% | 69.8% | 82.4% |

**0.70 is frozen** by the rule above; 0.65 is as good for all these games can tell. The 0.80 row's interval differs from the last
page's in the third decimal because the bootstrap seed is new.

**One match added, before any fresh game.** Zeb stays at 0.80 in the test, so a win for Walt at 0.70 may only say that 0.80
is too timid for anybody. So also: **both bidders at 0.70**, `waltbid:k1,n160,m8,c0.7` against `zeb:n160,c0.7`, on 128 fresh pairs
(64 shards, base seeds 7300 to 7363, the test's 64 pairs and 64 more), same measure and bootstrap. Which forecast is better at
one shared cutoff is resolved only if the interval excludes zero. 0.70 was chosen for Walt and not for Zeb, so if
it favors anybody it favors Walt. Expected: level. The primary and secondary are unchanged.

## Result

**At 0.70 Walt's bidder beats Zeb's at 0.80.** On 64 fresh pairs he won **77/128** games, a margin of **+0.586 marks a game
[+0.102, +1.062]** (chance is zero). The interval excludes zero, so by the registered rule this is an edge for Walt.
**The lower cutoff is what did it:** on the same deals 0.70 is worth **+0.961 [+0.398, +1.531]** more than 0.80.
The gain is three times our guess of 0.3, and we expected the primary to be unresolved.

| Fresh games | Marks a game, Walt over Zeb | Walt won | Pairs up / level / down |
|---|---:|---:|---:|
| **Walt 0.70, Zeb 0.80** (primary) | **+0.586 [+0.102, +1.062]** | 77/128 | 35 / 9 / 20 |
| Walt 0.80, Zeb 0.80, same deals | −0.375 [−0.766, +0.023] | 62/128 | 21 / 12 / 31 |
| **Both at 0.70** (added match) | **+0.375 [+0.078, +0.680]** | 146/256 | 61 / 23 / 44 |

**Zeb does not catch up by coming down too.** With both at 0.70 Walt is still ahead, so his win is not only that 0.80 is too
timid for anybody. We expected level. No other cutoff was tried for Zeb, and 0.70 was picked for Walt, so this does not say who
is better when each has his own best cutoff.

| Match | Bidder | Contracts | Mean bid | Made | Forced |
|---|---|---:|---:|---:|---:|
| Walt 0.70, Zeb 0.80 | Walt | 871 of 1,417 (61.5%) | 32.4 | 74.4% | 11 |
| | Zeb | 546 (38.5%) | 32.7 | 82.1% | 12 |
| Walt 0.80, Zeb 0.80 | Walt | 657 of 1,440 (45.6%) | 32.0 | 82.5% | 51 |
| | Zeb | 783 (54.4%) | 32.5 | 80.3% | 34 |
| Both at 0.70 | Walt | 1,315 of 2,878 (45.7%) | 32.7 | 77.9% | 5 |
| | Zeb | 1,563 (54.3%) | 33.2 | 70.4% | 7 |

## Calibration at the winning call

Calls, mean own forecast → share made, forced contracts left out. The lower end belongs to the bin.

| Forecast | Walt 0.70 v Zeb 0.80 | Zeb 0.80 v Walt 0.70 | Walt, both 0.70 | Zeb, both 0.70 |
|---|---|---|---|---|
| .70 to .75 | 497, .718 → .674 | | 736, .718 → .726 | 932, .719 → .675 |
| .75 to .80 | 215, .768 → .847 | | 357, .768 → .832 | 365, .766 → .690 |
| .80 to .85 | 97, .818 → .825 | 331, .819 → .792 | 143, .818 → .839 | 146, .818 → .795 |
| .85 to .90 | 31, .870 → .871 | 139, .868 → .856 | 48, .866 → .938 | 58, .868 → .828 |
| .90 to .95 | 16, .917 → .875 | 41, .918 → .951 | 16, .916 → .938 | 31, .920 → .935 |
| .95 through 1 | 4, .963 → 1.000 | 23, .974 → .957 | 10, .966 → 1.000 | 24, .974 → 1.000 |
| Overall | 860, .752 → .747 | 534, .846 → .828 | 1,310, .752 → .779 | 1,556, .753 → .706 |

At 0.70 Walt makes about what he expects. Zeb falls 4.7 points short, and 7.6 short on the hands he puts between .75 and .80. That
fits the added match: near the line, his number is the less honest one. It is a description of calls the auction selected,
not a registered test.

## What this does not show

- That 0.70 is the best cutoff. In development 0.65 did as well, and nothing below it was tried.
- Anything about the bidder Zeb ships (`met,over,cal,contested`), which prices the match and has no fixed cutoff, or about
  Zeb's own play. Walt played every seat, on one Mac, at 160 worlds, straight pip trumps only.
- That the package or Plunge should change. `waltbid` still defaults to 0.8 in the arena.

The shipped bidder was tried next, in [[walt-bidder-shipped-zeb-2026-12-28]]: unresolved.

## Run notes

The registration is commit 9196e9d4, and the frozen cutoff and the added match are 10a9356b, before any fresh game. The
Mac was crowded, so the test ran across two shifts, resuming from saved moves after each five-minute cap. All 128 shards
(64 for the registered test, 64 for the added match) were in before the report was run, once. Partway through the added
match, main was merged into this worktree (4d187619). In `arena/` that touched `engine.py`, where games can now be
picked by index, and `responding.py`, which neither bidder uses. Nothing on these games' path changed. After the
report, `cross.py` rebuilt every margin and win count from the hands alone, and they agree. It also finds that mirrored games start
on different deals only where one side's auction passed out and was dealt again (checked on the 0.70 development games).

Games, hands, snapshots, forecasts, moves and scripts are on the shared Mac at `~/code/shared/walt-bidder-0370/`, with
SHA256SUMS. They are not on Hugging Face yet: this Mac has no login there.
