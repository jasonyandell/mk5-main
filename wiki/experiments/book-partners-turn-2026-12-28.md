---
title: Does the regular gain by asking whose turn is next? (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: running
---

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

**Scope.** Two made-up styles; Zeb in every seat; bidding does not look at the score. A2 is violated as ever ([[book-assumptions]]).
