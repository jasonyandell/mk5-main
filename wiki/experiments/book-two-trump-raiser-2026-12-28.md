---
title: A regular who raises sound bidders on two trumps (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Summary

**Raise a sound bidder's 30 on two trumps once your partner has bid; if he is still to bid, pass.** On the raise's own hand the two cases differ by
**+0.315 marks [+0.165, +0.458]** (1,305 raises on fresh deals, registered). With his partner's turn past, the raise gains +0.202
[+0.106, +0.298]; with his partner to come, it loses 0.113 [0.004, 0.219].

- **The first registered question is not settled.** Allowed the raise at any turn, the learner gains +0.039 marks per 1,000 games [−0.018, +0.095]
  (1,920,000 games, 1,393 raises). The partner's turn was found in those games afterwards, then registered and tested on new ones.
- **Why.** With his partner to come, he takes the bid from his partner, not from the other side: had he passed, his partner would have won it 95% of
  the time.
- **The memory does its job.** He never raised an overbidder in 480,000 games, and his belief in *sound* averaged 0.99 when he raised.
- **It is tiny in a game,** because such a hand comes once in about 2,000 deals.

Data: `~/code/shared/eba93aeb355918c08b810ac1/book-two-trump-raiser-2026-12-28.tar.gz`; Hugging Face waits on a login.

## The question

[[book-two-trumps-sound-bidders-2026-12-28]] found, deal by deal, that Hand 26's kind of hand (two trumps, five or six doubles) should go over a sound
opponent's 30 with 31, and [[book-two-trumps-under-30-2026-12-27]] that it should leave an overbidder in. Nobody at our table could do both. Here the
regular of [[book-responding-regular-2026-12-28]], who learns a bidder's style during a game, gets that call. Does he gain by it over whole games?

## What was built

`RespondingBidder(belief, two=True)` in `arena/responding.py`. With no suit of three, on a hand our menu calls two trumps on at a price over 30 (556
hands), he answers an opponent's 30 with 31 or a pass, by his belief about that opponent. He never bids more than 31 on it, never goes over his partner,
and does not open on it, so nothing but this raise differs between him and the regular without it.

**His answers are fitted, as before.** 30,000 deals (`scenario.responding probe --two`, seeds 9801-9812), one plain seat dealt such a hand, one side
bidding in random styles; wherever he faced an opponent's 30, both choices were played out by Zeb's plan on 16 worlds. Raise - pass, in marks to
his side:

| the bidder at 30 | choices met | marks a choice |
|---|---|---|
| loose | 7,236 | −0.078 [−0.105, −0.051] |
| sound | 786 | +0.155 [+0.065, +0.245] |

So he raises the sound one, leaves the loose one in, and with no memory passes: nine in ten of the bidders he meets at 30 are loose. He needs a
belief in *sound* of about 0.80 (priced at 36) or 0.91 (priced at 31) before he raises.

**Whole games, mostly skipped.** He holds such a hand once in about 2,000 deals, so nearly every game is the same with the call and without it. Auctions
here do not depend on how earlier hands were played, and Zeb's plan answers a position the same way every time. So the study bids each game's 13
possible hands first. If he never raises on two trumps, the difference is exactly zero and the game is not played; otherwise it is played twice,
to 7 marks. The zeros stay in every mean. `scenario/tests/test_two_trump_raiser.py` checks this against whole games.

## Registration (committed before any registered game)

`scenario/two_trump_raiser.py` at this commit. Both seats of the other side bid in one fixed style, *sound* or *loose*. The regular's belief is flat
(no memory), learned in the game, or known. `always` knows the style and raises whatever it is. Each arm is paired with the regular of the same
belief without the call, on the same games. Every seat plays Zeb's plan on 16 worlds.

- **Primary:** the learner at the sound table, with the call - without it, marks per 1,000 games, 95% bootstrap over games. Predicted above zero.
  Wholly above: the call pays him. Wholly below: it costs. Otherwise: not settled, with its interval.
- **Secondary, no threshold:** the same for the other beliefs and at the loose table; the gain in each game he raises in; share of games won; both tables at half
  weight each, and there learned - always (what telling the styles apart is worth), learned - flat and known - learned.
- **Known in advance:** flat never raises, and known never raises the loose, so those cells are exactly zero. At the sound table always is known.
- **Chance baseline:** raising by a coin, whatever the style, gains half of what always does.
- **Games:** sound, seeds 9821-9868; loose, seeds 9871-9882; 40,000 games of the table's style a seed (1,920,000 and 480,000). A pilot (seed 9100, 6,000 games
  a table, excluded; only counts and times read) says about 1,600 raises by the learner at the sound table. A batch that fails is run once more,
  then dropped and reported. No effect is read before all batches are in.

**Scope.** Two made-up styles, both opponents alike. Zeb plays every seat, not the book's rules, so this is not the table 0321 measured. Bidding does not
look at the score. The size per game will be tiny because the hand is rare; the gain per raise says whether the call is right.
Violated as ever: A2 ([[book-assumptions]]).

## Registration 2 (committed before any of its games)

All 60 batches of the first run are in, none dropped, and its primary is **not settled**: +0.039 [−0.018, +0.095] marks per 1,000 games. Looking for the
reason, with no registration, we split the learner's 1,393 raises at the sound table by his partner's turn. On the raise's own hand: +0.141 [+0.046, +0.233]
marks when his partner had bid, −0.134 [−0.239, −0.028] when his partner was still to bid. It fits the book, whose example of a 31 over a 30 is the last
bidder's (pp. 21-22). It was found by looking, so it gets fresh deals.

- **The same players and the same code for them**, sound table only, seeds 9901-9948, 40,000 games a seed. Only the reads are new (`by_turn`).
- **Primary 2:** the learner's raises, marks on the raise's own hand, *partner has bid* - *partner still to bid*, 95% bootstrap over raises.
  Predicted above zero.
- **Second reads, no threshold:** each half by itself; the same in marks on the whole game; the known belief; and the first registration's primary on
  these games alone. The two runs are not pooled into a new test of the first primary.
- A failed batch is run once more, then dropped and reported. No effect is read before all batches are in.

## Results (all 108 batches; none dropped)

**Run 1, as registered.** With the call - without it, the same belief on the same games; 95% bootstrap over games.

| table, belief | games he raises in | marks per 1,000 games | marks a game he raises in | games won per 1,000 |
|---|---|---|---|---|
| **sound, learned (primary)** | 1,393 | **+0.039 [−0.018, +0.095]** | +0.054 [−0.024, +0.132] | +0.012 [−0.002, +0.025] |
| sound, known (and always) | 1,645 | +0.053 [−0.009, +0.114] | +0.061 [−0.010, +0.134] | +0.011 [−0.002, +0.025] |
| loose, always | 1,992 | −0.175 [−0.396, +0.046] | −0.042 [−0.095, +0.011] | −0.031 [−0.079, +0.015] |
| loose, learned | 0 | 0 | | 0 |
| flat at both, known at loose | 0 | 0 by construction | | 0 |

The chance baseline, a coin, is half of *always*: +0.026 at the sound table and −0.088 at the loose one. It was worked out, not played.

| both tables, half each | marks per 1,000 games |
|---|---|
| learned (and learned - flat) | +0.020 [−0.009, +0.048] |
| known | +0.026 [−0.004, +0.057] |
| always | −0.061 [−0.177, +0.053] |
| learned - always | +0.081 [−0.030, +0.188] |
| known - learned | +0.007 [−0.007, +0.021] |

**Run 2, as registered.** Sound table, the learner; 95% bootstrap over raises.

| marks | his partner has bid (793) | his partner still to bid (512) | difference |
|---|---|---|---|
| **on the raise's own hand (primary 2)** | +0.202 [+0.106, +0.298] | −0.113 [−0.219, −0.004] | **+0.315 [+0.165, +0.458]** |
| on the whole game | +0.163 [+0.045, +0.284] | −0.072 [−0.203, +0.057] | +0.235 [+0.057, +0.409] |
| own hand, style known (954 and 619) | +0.206 [+0.120, +0.294] | −0.123 [−0.223, −0.023] | +0.328 [+0.197, +0.457] |

The first primary on these games alone: +0.048 [−0.013, +0.110] marks per 1,000 games for the learner; +0.070 [+0.005, +0.136] with the style known.

## How to read it

- **The turn matters because of who else would raise.** In run 2 his partner, passed to, won the bid on 485 of 512 such hands and made 0.707 of those
  contracts. Where the two-trump hand took it from him and held it (368), it made 0.630. (Counted afterwards, not registered.) This is
  *not over his partner* from [[book-two-trumps-sound-bidders-2026-12-28]], one turn earlier. His partner is a regular too, and
  raises a sound bidder on nearly any suit of three; a shyer partner would leave him more room.
- **The answers were fitted to an easier table.** The calibration's +0.155 against sound bidders came with a partner who bids plainly
  and seldom goes over a 30. That is a likely reason the games gave less; it was not tested by itself.
- **The book already has it,** in part: its 31 over a 30 is the last bidder's (pp. 21-22), whose partner has always spoken.
- **Open:** the raise on a suit of three has the same blind spot, since its answers do not look at the turn either. Done since for both, fitted again beside
  a partner who answers: the turn alone is worth 0.4 marks per 1,000 deals ([[book-partners-turn-2026-12-28]]).

## Links

[[book-two-trumps-sound-bidders-2026-12-28]] · [[book-responding-regular-2026-12-28]] · [[book-two-trumps-under-30-2026-12-27]] · [[book-authority]] ·
[[book-assumptions]] · [[strategy-fusion-fence]]
