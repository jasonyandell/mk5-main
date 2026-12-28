---
title: Does the regular gain by asking whose turn is next? (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Summary

**Looking at whose turn is next pays the regular, but very little: +0.38 marks per 1,000 deals [+0.07, +0.69]** when he knows the bidder's style (600,000
held-out deals, registered). With no memory it costs him: −0.70 [−1.26, −0.14].

- **Fitting his answers again is worth ten times more.** The new answers beat the old ones by +4.64 [+3.68, +5.61] marks per 1,000 deals, and +4.26 of that
  comes without the turn. That is about one mark in 18 games.
- **What the turn changes:** with three trumps over a *sound* bidder's 30, pass while your partner is still to bid (but for a ceiling of 32, where the fit
  is level). With two trumps too. With four trumps, raise at any turn.
- **What the new fit changes, mostly:** he no longer raises a *loose* bidder's 30 on three trumps and little at risk. He leaves him in.
- **It holds in whole games.** The regular who learns the style as he plays gains **+55.7 [+40.8, +70.4]** marks per 1,000 games with the new answers over the
  old, and wins 7.7 [4.8, 10.8] more of them (39,600 games, registered). The games do not say how much of it is the turn.

Data: `~/code/shared/c3548ff3c1bf0e731ab4af94/book-partners-turn-2026-12-28.tar.gz` (fits and deals), `~/code/shared/13191f0e452fbe4de71b2a9f/book-partners-turn-games-2026-12-28.tar.gz`
(games); Hugging Face waits on a login.

## The question

[[book-two-trump-raiser-2026-12-28]]: on two trumps over a sound opponent's 30, the regular's raise gains 0.20 marks once his partner has bid and loses 0.11 while
his partner is still to bid, because his partner would often have won the bid himself. The regular of [[book-responding-regular-2026-12-28]] has the same blind spot
on a suit of three, which he meets far more often. Does he gain by looking at the turn?

## What was built

- **The turn is in the situation.** `arena.responding.situation` now ends with whether his partner has had his turn. A pass counts as a turn.
- **The answers are fitted beside a partner who answers.** Before, the calibration's partner bid plainly and seldom went over a 30. Now both seats of his side bid by
  the answers, told each bidder's style (`scenario.responding probe --partner`), so the fit is made twice: beside a partner with the old answers, then beside one
  with the first fit's. A player whose partner has bid has no partner left to answer, so the second fit should move little there.
- **Fit deals:** first fit, seeds 10001-10040 of 4,000 deals, and 10051-10062 of 6,000 deals with a two-trump hand in it; second fit, seeds 10101-10180 and
  10201-10224, the same sizes. The second is the one used.

## Registration (committed before any held-out deal)

`scenario/partner_turn.py` at this commit. On fresh random deals the regulars' side bids by one of four arms, both partners alike, against a side with a style a seat:
**turn**, the fitted answers; **blind**, the same fit with both turns summed; **today**, the answers before this study; **coin**, *turn* told the wrong turn on
every other deal. Every seat plays Zeb's plan on 16 worlds. Where the arms end in one contract the difference is exactly zero and stays in the mean.

- **Primary:** *turn* - *blind*, styles known, marks per 1,000 deals, 95% bootstrap over deals. Predicted above zero. Wholly above: the turn pays. Wholly below:
  it costs. Otherwise a null with its interval.
- **Secondary, no threshold:** *turn* - *today* and *blind* - *today*; the same with no memory (flat); the choices on which *turn* and *blind* part, by turn and by
  whether *turn* raises or passes; and all of it on deals with a two-trump hand in them.
- **Chance baseline:** *coin* - *blind*.
- **Deals:** seeds 10301-10360 of 10,000 (600,000), and seeds 10401-10420 of 5,000 with a two-trump hand (100,000). Pilot, seed 10000, excluded: counts and times only.
  A batch that fails is run once more, then dropped and reported. No effect is read before all batches are in.
  *Amended at 07:18, before any registered batch ran:* the Mac is full, so the run stops at 07:45 at the batches then written, and those are the sample. The random
  deals go first.
- **Whole games only if they could show it.** If *turn* - *today* is wholly above zero and at least 2.6 marks per 1,000 deals (about 0.03 a game), the learner with each
  arm's answers plays games to 7 marks against fixed styles, registered below before it runs. Smaller than that, games would need more than this Mac has to give.

## Registration 2, whole games (committed before any of them)

*turn* - *today* passed the bar above (+4.64 marks per 1,000 deals, interval above zero), so the learner is seated: `partner_turn games`, belief learned in the
game, both seats of the other side in fixed styles, games to 7 marks, Zeb's plan on 16 worlds in every seat, *turn* and *today* on the same games. *blind* is not
seated: at 0.4 marks per 1,000 deals from *turn*, games could not tell them apart.

- **Primary 3:** *turn* - *today*, marks per 1,000 games, 95% bootstrap over games. Predicted above zero; the deals suggest 30 to 55.
- **Second read:** games won per 1,000.
- **Games:** seeds 10501-10632, 300 games each (39,600). Pilot, seed 10000, excluded: 0.37 s of CPU a game with three arms, 78 of 100 games differ in some arm.
  The run stops at 09:15 at the batches then written. A batch that fails is run once more, then dropped and reported. No effect is read before the run stops.

## Results on the held-out deals (all 80 batches, none dropped)

Marks per 1,000 deals, 95% bootstrap over deals; both partners bid by the arm.

| | random deals, style known | random deals, no memory | a two-trump hand, style known | a two-trump hand, no memory |
|---|---|---|---|---|
| **turn - blind (primary: first cell)** | **+0.38 [+0.07, +0.69]** | −0.70 [−1.26, −0.14] | +1.14 [+0.32, +1.98] | −1.84 [−2.62, −1.06] |
| turn - today | +4.64 [+3.68, +5.61] | +2.67 [+1.68, +3.71] | +7.72 [+6.16, +9.28] | +5.32 [+3.80, +6.86] |
| blind - today | +4.26 [+3.36, +5.20] | +3.37 [+2.42, +4.32] | +6.58 [+5.28, +7.88] | +7.16 [+5.80, +8.52] |
| coin - blind (chance baseline) | −4.20 [−4.72, −3.65] | −2.67 [−3.44, −1.91] | −0.40 [−1.48, +0.70] | +0.04 [−0.92, +1.00] |

- **Style known, *turn* and *blind* part on one kind of choice:** a sound bidder's 30, his partner still to bid. *Turn* passes. That gains +0.032 [+0.008, +0.059]
  marks a choice (7,141 choices), and +0.080 [+0.021, +0.137] on the deals with a two-trump hand (1,428).
- **With no memory they part on the other:** his partner has bid, and *turn* raises on two kinds of three-trump hand (a ceiling of 37 or 42). That loses 0.024
  [0.005, 0.043] a choice (17,370).

## Results in whole games (all 132 batches, none dropped, ended 08:30)

The learner's side with *turn* less the same games with *today*, 39,600 games to 7 marks, 95% bootstrap over games.

| per 1,000 games | *turn* - *today* |
|---|---|
| **marks (primary 3)** | **+55.7 [+40.8, +70.4]** |
| games won | +7.7 [+4.8, +10.8] |

The auctions differ somewhere in 28,781 games, and the marks in 13,307. *Turn* alone wins 2,015 games and *today* alone 1,709. The same answers twice would give
exactly zero. The gain is at the top of the range the deals suggested (30 to 55).

## How to read it

- **The blind spot was real and cheap.** On the second fit's deals, the commonest three-trump raise over a sound 30 (a ceiling under 32) gains 0.28 marks once his partner has bid and loses 0.03 while he is
  still to bid. The gap is as wide as on two trumps, but the early raise loses so little that passing instead saves little. The turn changes how much
  a raise is worth far more often than it changes whether to raise.
- **Where the rest came from** (counted afterwards on the fitting deals, not registered). Two answers to the loose bidder's 30, on three trumps with a ceiling of 32 or of 42,
  flipped from raise to pass; the 32 is nine tenths of the gain. The old fit had it at +0.009 marks a choice, the new one at −0.052. Two things differ
  between the fits, a partner who answers and four times the deals. The old fit's standard error there was 0.018, so its 80,000 deals could not tell raise from
  pass. Beside a partner who answers, the first fit said −0.021 (0.013) and the second −0.052 (0.009). Thin data is enough to explain the wrong answer; whether the
  partner moved it too is not settled, since we picked this cell for its change.
- **The no-memory loss is a warning about thin answers.** The two raises were fitted at a sum close to zero, beside a partner who knew the styles. Splitting
  by turn halves the deals behind every answer, and on those two it fitted noise, or the wrong partner. A regular with no memory does better on *blind*.
- **It fits the book,** whose 31 over a 30 is the last bidder's (pp. 21-22), after his partner has spoken.
- **The code now uses the turn,** for both suits of three and two trumps, at any belief.

**Scope.** Two made-up styles; Zeb in every seat; bidding does not look at the score. A2 is violated as ever ([[book-assumptions]]).

## Links

[[book-two-trump-raiser-2026-12-28]] · [[book-responding-regular-2026-12-28]] · [[book-authority]] · [[book-assumptions]] · [[strategy-fusion-fence]]
