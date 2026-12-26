---
title: "April's Gus verdicts on a clean deck, and whether the belief ceiling is a ceiling"
kind: experiment
first_seen: 2026-12-26
last_updated: 2026-12-26
status: active
---

Issue #58: every Gus number from April was scored on `corpus_eval_20.pt`, 20 games whose stored worlds were
18.34% invalid and which held two games of a declaration we no longer have. Only the belief ceiling was
measured again ([[otis-phase-r]]). This page re-scores the players, and asks a second question about the ceiling.

**The ceiling question.** [[belief-bayes-ceiling]] says no reader of the game can name the holder of a hidden
domino more than about 39% of the time (40.1% on the clean deck), because "the oracle's worlds ARE the
posterior". The sampler draws worlds uniformly from the deals the rules allow. It uses the voids and the hand
sizes, and ignores which legal domino each player chose. So the number is what a reader of the *rules* scores.
If plays carry news about hands, a reader of the *plays* can score more, and the lever was never dead.

Players here are April's (E[Q] teacher, Gus students). The values are the oracle era's clairvoyant ones:
a measuring stick, never a seat's value ([[strategy-fusion-fence]]).

## Pre-registration

Written 2026-12-26 before any score below was computed. The commit time is the seal.

**Decks.**
- **A**, April: `corpus_eval_20.pt`, HF `texas-42-joint-world-corpus@7777e29a`. 20 games.
- **B**, clean: `corpus_eval_20.pt`, HF `texas-42-joint-world-corpus-v2@65a4e4c2`. Same 20 deals, clean worlds.
- **F**, fresh: 200 games, seeds 905000-905199, inside the reserved held-out range and used by nothing before.
  Same teacher and recipe as B, poured on this Mac with the repaired sampler, refereed by
  `scripts/referee_worlds.py`. A file with one invalid world is thrown away.
- **W**, weighted: the ten `corpus_v2_train_*_9d.pt` files. 100 deals by 9 declarations, 200 worlds a decision,
  with the recorded play-likelihood weights (last four plays, clairvoyant softmax at 0.1, 10% uniform).

**Measures.** Regret and match as in `gus/eval/eval_regret.py`. Belief top-1 as in `gus/eval/belief_ceiling.py`:
of the dominoes a player cannot see, the share whose holder is named. Chance is one in three. *Rules-only* is the
argmax of the unweighted worlds, which is the published ceiling. Intervals are 95%, by bootstrap over deals
(10,000 draws), because decisions in one deal are not independent. Comparisons are paired on the same decisions.

**Predictions.**
1. **The instrument.** A gives 76.071% match, 0.551 regret and 39.184%, and B gives 40.119%, to the last digit
   published. If not, nothing below is read until it is explained.
2. **Plays carry news.** On W, weighting the worlds by the last four plays names at least 1.0 point more hidden
   dominoes than rules-only, with the interval above zero. *Fails* if the interval reaches zero: then this
   cheap reading does not show the ceiling to be breakable, and I say that.
3. **Gus never learned to read plays.** On F, the v3 belief head scores between 0 and 3 points *below* rules-only.
   *Fails* if its interval is above zero (Gus reads plays, and beat the ceiling himself) or wholly below -3.
4. **April's verdicts on F.**
   a. The consistency loss helps: v3 has lower regret than v2 at 10,000 games, interval above zero.
   b. More games help: v2's regret falls at each step, 1,000, 2,000, 3,000, 10,000.
   c. A bigger net does not: 7.4M against 3.4M, at 2,000 and at 3,000 games, both intervals cover zero.
   d. 0.551 was lucky. Every adapter was chosen by its score on A, so v3's regret on F is higher: my guess is
      0.70, and I expect 0.55 to 0.90.
5. **The second opinion shrinks.** The gate of 2026-04-23 (ask the Q head's mean over 200 worlds when it disagrees
   and the top probability is under 0.5) was tuned on A, where it cut regret by 0.127. On F it cuts it by 0.00 to 0.10.

Not tested here: LAMIR-1, the blunder detector, and the drama atlas.

**Addendum, registered after predictions 1 and 2 were scored and before any score on F.** Prediction 1 held.
Prediction 2 failed (below). Its reader was a poor one, for reasons that were there to see beforehand: the recorded
weights judge a play by the values of someone who sees all four hands, and they count the viewer's own plays as
evidence about what the viewer cannot see. So this is a second attempt, and it should be read as one.

6. **A fairer reader.** For each play a hidden seat has made, take the chance that Gus v3's own policy head makes
   it, holding that world's hand and seeing only what that seat saw, mixed with 5% uniform over its legal plays.
   Weight 200 worlds a decision by the product. On F it names more hidden dominoes than rules-only (which keeps
   every stored world, about 2,700), interval above zero. My guess is +1.5 points, and I expect +0.5 to +4.
   *Fails* if the interval reaches zero. Then two honest readers have failed to beat the number, and the page's
   advice stands even if its word "ceiling" does not.

7. **The learned router** (registered after predictions 3 to 6 were scored, before any score of it). The 2026-04-25 page
   calls its learned router "the convincing version" of the gate, because it was trained on 100 other games. Trained the
   same way and cut at the same 5% of decisions, it should return to about 0.434 on A (0.40 to 0.47: the library and
   the read filter have moved since). On F it saves less than 0.06 points, half of April's 0.117. *Fails* if it saves
   0.06 or more: then the second opinion is real, and only the hand gate was a fit to twenty games.

## Results

**1. The instrument: holds.** Every published number came back to the last digit: 76.071%, 0.551, 39.184% on A;
40.119% on B.

**2. The recorded weights: fails.** On W (100 deals, 25,200 decisions, 264,600 hidden dominoes), rules-only names
40.405% and the weighted worlds 40.583%: +0.178 points [-0.113, +0.468].

**3. Gus never learned to read plays: holds.** On F rules-only names 40.816% [40.3, 41.3] and the v3 belief head 38.684%,
which is 2.133 points [1.417, 2.864] below. All thirteen adapters are below it, by 1.2 to 6.0 points.

**4. April's verdicts on F.** Regret in points, paired differences:

| | question | result | |
|---|---|---|---|
| a | consistency loss at 10,000 games (v2 − v3) | 0.234 [0.154, 0.313] | holds |
| b | more games: 1,000 → 2,000 → 3,000 → 10,000 | 0.203 [0.095, 0.310], 0.236 [0.122, 0.352], 0.569 [0.458, 0.680] | holds |
| c | a bigger net (7.4M − 3.4M) at 2,000 and 3,000 games | −0.062 [−0.165, 0.038], −0.001 [−0.097, 0.098] | holds: no gain shown |
| d | 0.551 was lucky | v3 is 0.562 [0.500, 0.626] | **wrong**: it was a fair number, and my guess of 0.70 is outside the interval |

v3 matches the best average on 73.3% [72.0, 74.5] of moves (published: 76.07%). The teacher itself matches on 90.4% and
loses 0.110 points, because it plays for the chance of making the bid and is graded here on points.

**5. The second opinion: gone.** The gate changes 7.8% of moves and saves −0.014 points [−0.043, 0.016]. In April it saved
0.127, on the twenty games it was tuned on. The point is outside the range I registered, on the far side.

**6. A fairer reader: holds.** It names 44.452% [43.7, 45.3]: **+3.636 points [+2.906, +4.374]** over rules-only.

The learned router is pending.

## Links

[[gus]] · [[belief-bayes-ceiling]] · [[otis-phase-r]] · [[world-sampler-mrv-audit]] · [[joint-world-tensor]] ·
[[consistency-regularizer]] · [[gus-scaling-ladder]] · [[strategy-fusion-fence]]
