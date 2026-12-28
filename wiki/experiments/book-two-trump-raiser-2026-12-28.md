---
title: A regular who raises sound bidders on two trumps (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: active
---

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

## Links

[[book-two-trumps-sound-bidders-2026-12-28]] · [[book-responding-regular-2026-12-28]] · [[book-two-trumps-under-30-2026-12-27]] · [[book-authority]] ·
[[book-assumptions]] · [[strategy-fusion-fence]]
