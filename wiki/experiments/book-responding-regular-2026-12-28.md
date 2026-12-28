---
title: A regular who learns your bidding and answers it (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Summary

**Being predictable costs you, once the opponents learn your style and act on it.** Changing your bidding style from hand to hand, instead of
keeping one all game, is worth **+0.094 marks a game [+0.063, +0.124]** more against a regular who learns than against one with no memory
(6,200 game pairs). *Winning 42* says so on p. 56. This is the first time our arena has shown assumption A1 ([[book-assumptions]]).

- **He gains by knowing you:** +0.059 [+0.039, +0.080] a game when he learns a fixed style, +0.072 [+0.050, +0.094] when he is told it.
  One game is enough: his belief in the true style averages 0.80 after one hand and 0.97 after three.
- **He loses by thinking he knows you:** against a bidder who has no fixed style, learning costs him 0.034 [+0.010, +0.058] a game.
- **What he learns is the book's answer** (p. 56). With three trumps and little else over a standing 30, he raises the bidder who waits for four trumps, and
  passes the one who bids on anything, to set him.
- **It is small**, about one mark in eleven games, and it is the auction alone. It does not say our mixture of styles is a good way to bid: both
  styles lose about half a mark a game to the regular, whether kept or changed.

Data: `~/code/shared/ac5ccdf7bc9ac23c28b059d3/book-responding-regular-2026-12-28.tar.gz`; Hugging Face waits on a login.

## What was built

`arena/responding.py`. Everybody names his suit the same way (his best of four or more, else of three) and makes the least legal bid.

| who | when he bids |
|---|---|
| loose | any suit of three, up to ten points past its worth (42 less the count his offs expose) |
| sound | a suit of four, at its worth |
| the regular | any suit of three, at its worth; over an opponent's bid, his answer below |

**The answer.** 80,000 random deals were bid with one side in random styles. Wherever the other side faced a standing bid with a suit of three, the
hand was played twice: he raises, he passes. The marks were summed by his ceiling, his trumps, the size of the raise and the bidder's style
(24 situations, `arena/responding_answers.json`). He raises when the sum, weighted by his belief about the style, is above zero. With no memory he
weighs both styles alike, which is the best he can do without one.

**The memory** is Bayes on each finished hand, when all tiles are face up, allowing one random act in ten. It lasts one game. The arena now tells a
bidder which game he is in and shows him each hand before the next is bid.

**A style that taught nothing.** The first styles were #149's: how much count at risk a bidder accepts, ten points either way. The answers hardly moved
with them. On held-out deals the best answer without knowing the style was worth 0.029 and 0.028 marks a deal (two halves), and knowing it gave 0.028 and 0.026.
A standing 30 on a suit of three makes about as often whatever count was at risk; how many trumps he holds is what matters. So the styles were
changed to suit length before anything was registered. [[regulars-table-2026-10-14]] learned that same caution, which may be part of why it was a null;
its reader placed tiles and did not answer, so this does not settle it.

## Registration and one change

In `scenario/responding.py`, committed before any batch (7add2171): the arms, the effects below, I > 0 predicted, and 8,000 pairs an arm. The Mac was
crowded, so at 63 of 420 batches, with no effect read, the run was set to stop at 01:40 on the seeds then complete (7e1b2b35). That left seeds
9201-9262: 6,200 pairs an arm, 2,000 for the random belief. No batch failed.

## Results

Team A has the styles, team B the regulars. Every seat plays Zeb's plan on 16 worlds; games to 7 marks; each deal played from both sides.
Marks a game, 95% bootstrap over game pairs.

| effect | marks a game | share of games won |
|---|---|---|
| **I: what varying is worth against a learner, beyond no memory (primary)** | **+0.094 [+0.063, +0.124]** | +0.015 [+0.009, +0.022] |
| S: his gain from learning a fixed style | +0.059 [+0.039, +0.080] | +0.010 [+0.006, +0.014] |
| D: his loss from learning a style that is not there | +0.034 [+0.010, +0.058] | +0.005 [+0.000, +0.010] |
| B: his gain from knowing a fixed style outright | +0.072 [+0.050, +0.094] | +0.012 [+0.008, +0.017] |
| chance baseline: his gain from a random belief (2,000 pairs) | −0.021 [−0.076, +0.033] | +0.001 [−0.010, +0.011] |
| check: varying at a table with no memory | −0.016 [−0.080, +0.048] | −0.007 [−0.017, +0.004] |
| varied − fixed, both against the learner | +0.078 [+0.012, +0.141] | +0.009 [−0.002, +0.019] |

I = S + D. A wiser regular, one who doubts that you have a style at all, could avoid D. Nobody can avoid S but by not being learned. The calibration
said B would be about 0.07.

| team A's margin, marks a game | no memory | learned | known | random belief |
|---|---|---|---|---|
| fixed styles | −0.486 | −0.545 | −0.558 | −0.461 |
| varied styles | −0.501 | −0.467 | | |

Loose bidders made 0.48 of their contracts and sound ones about 0.68 (20 seeds, not registered).

## What it leaves out

- **Two styles we made up**, far enough apart to matter. Real players differ in more ways, and by less or more.
- **Only the auction.** The regular does not lead at an overbidder's tens (p. 48; tried since, [[book-lead-at-the-tens-2026-12-28]]), does not read a learned bid for tiles, and forgets when the game ends.
- **The score.** Page 56 also ties boldness to the match score. Nobody here looks at it.
- **He answers the standing bidder alone**, not the other opponent, and weighs only that bid. Raises to 32 and above share one answer. Nor does he ask whether
  his partner is still to bid, which decides the raise on two trumps ([[book-two-trump-raiser-2026-12-28]]);
  today's regular does, on answers fitted again ([[book-partners-turn-2026-12-28]]).
- **The varier does not choose.** He draws his style by a coin. Whether a player should vary, and how much, is a response to a response (A9).

## Links

[[book-authority]] · [[book-assumptions]] · [[regulars-table-2026-10-14]] · [[overbidders-2026-10-14]] ·
[[book-two-trumps-under-30-2026-12-27]] · [[strategy-fusion-fence]]
