---
title: A lower cutoff for Walt's bidder, against Zeb's (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: open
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
