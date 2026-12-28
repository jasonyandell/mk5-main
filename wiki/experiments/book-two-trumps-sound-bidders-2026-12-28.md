---
title: Hand 26's group over a sound bidder's bid (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Summary

**Against sound bidders the raise pays, by one step.** Over a standing bid, going on is worth +0.052 marks a deal [+0.019, +0.086] more than passing
(6,000 deals, the book's rules on the other side). With our overbidding bidders in those seats it was −0.137 [−0.169, −0.105]. Field-v3 agrees this
time: +0.138 [+0.085, +0.194] (2,500 deals).

- **It is the 31 over a 30 that pays**, 96% of these raises: the book's "only as high as necessary" (pp. 21-22).
- **Over an opponent, not over his partner.** Over the other side +0.183 [+0.140, +0.224]; over his own partner −0.234 [−0.283, −0.185].
- **Climbing to the top of his price does not pay.** Going on at 36 or 31, against leaving the holder in one under, is −0.242 [−0.275, −0.209].
  His own contract still makes 0.622 there; the holder pushed that high makes 0.412.
- **The standing contracts** make 0.540 [0.527, 0.552], the other side's 0.398 [0.383, 0.413]. With the overbidders these were 0.411 and 0.241.
- **The menu has not moved**, as registered: it stops two trumps at 30 at a table of overbidders, and cannot tell which table it is at.

Data: `~/code/shared/2c3bf048e8e8a62cf7bc6722/book-two-trumps-sound-bidders-2026-12-28.tar.gz`; Hugging Face waits on a login.

## The question

[[book-two-trumps-under-30-2026-12-27]] found that two trumps do better to pass than to go over a standing bid, by 0.137 marks a deal. The other
side's standing contracts made only 0.241 there: our bidders overbid, and p. 56 says such a bidder may be left in. Does the finding hold when the
three other seats bid soundly?

What the book says (pages checked for this study): Hand 26 is safe at 35 or 36 (p. 92), with no word on whether a bid stands before it. Bid only as
high as it takes to win; the last bidder goes over a 30 with 31 (pp. 21-22). Three trumps are enough for a sound bid (p. 14).

## Registration (committed before any registered deal)

`scenario/two_trump_bid.py batch --hands under --contest raise --bidders sound`, at this commit. The contest, arms and reads are the earlier study's.
He holds one of the 546 hands, drawn uniformly, and bids to his two-trump price. **The one change:** the other three seats, his partner's too, bid in
the *sound* style of `arena.responding`: a suit of four or more, up to 42 less the count its offs expose, always the least legal bid. The deal
is kept when he wins over a standing bid. His side plays the book's rules.

- **Primary:** go on - pass, in marks to his side (+1 or -1 a deal), paired by deal, 95% bootstrap over deals, the book's rules on the other side.
- **What each answer means.** Wholly above zero: the stop at 30 was a fact about overbidders, and the book's 35 or 36 stands against sound ones.
  Wholly below: he does better to pass here too. Otherwise: not settled, with its interval.
- **The menu does not move on this study**, whatever it says: `menu_choice` cannot tell who is bidding, and the tables it sits at overbid.
- **Second reads, no threshold:** go on at the price - pass one under; field-v3 on the other side; how often the standing contracts make, all, the
  other side's and his partner's; the splits by price, his bid, and whose bid he goes over; the change from the earlier study (unpaired).
- **Chance baseline:** his side throws its lowest tile.
- Seeds and deals, none used before: book 9701-9724, 250 each; field-v3 9731-9755, 100 each. A batch that exits with an error is run once more,
  then dropped and reported. Pilot, excluded: seed 1. No effect is read before all batches are in.

**Scope.** The sound style is stricter than the book's own sound player, who bids on three good trumps, and it never calls doubles. "Pass one under"
can push the holder past his worth, so the split where his worth reaches 35 is the fair one. Hands are the whole group: deals are resampled, hands
are not. Violated as ever: A1 and A2 ([[book-assumptions]]).

## Results (all 49 batches; none dropped)

Marks to his side; differences are paired by deal.

| | book's rules on the other side | deals | field-v3 on the other side | deals |
|---|---|---|---|---|
| **go on − pass (primary)** | **+0.052 [+0.019, +0.086]** | 6,000 | +0.138 [+0.085, +0.194] | 2,500 |
| five doubles | +0.051 [+0.018, +0.084] | 5,917 | +0.136 [+0.080, +0.191] | 2,455 |
| six doubles | +0.145 [−0.120, +0.410] | 83 | +0.267 [−0.133, +0.622] | 45 |
| at 31 | +0.065 [+0.031, +0.098] | 5,737 | +0.162 [+0.107, +0.218] | 2,389 |
| at 32 | −0.216 [−0.386, −0.054] | 259 | −0.393 [−0.635, −0.149] | 107 |
| over his partner | −0.234 [−0.283, −0.185] | 1,884 | −0.284 [−0.365, −0.200] | 839 |
| over the other side | +0.183 [+0.140, +0.224] | 4,116 | +0.352 [+0.282, +0.420] | 1,661 |
| priced at 36 | +0.057 [+0.020, +0.093] | 4,920 | +0.146 [+0.086, +0.207] | 2,048 |
| priced at 31 | +0.028 [−0.050, +0.104] | 1,080 | +0.102 [−0.026, +0.230] | 452 |
| go on at the price − pass, one under | −0.242 [−0.275, −0.209] | 6,000 | −0.160 [−0.216, −0.105] | 2,500 |
| the same, price 36, holder good for 35 | −0.304 [−0.365, −0.238] | 1,713 | −0.214 [−0.316, −0.110] | 709 |
| lowest tiles, go on − pass | −0.377 [−0.411, −0.343] | 6,000 | −0.362 [−0.414, −0.310] | 2,500 |

| share of contracts made | book's rules on the other side | field-v3 on the other side |
|---|---|---|
| his, going on | 0.706 [0.695, 0.717] | 0.644 [0.625, 0.662] |
| his, at the price | 0.622 [0.609, 0.634] | 0.567 [0.548, 0.586] |
| the standing contract, all | 0.540 [0.527, 0.552] | 0.620 [0.602, 0.639] |
| the other side's | 0.398 [0.383, 0.413] | 0.535 [0.511, 0.559] |
| his partner's | 0.850 [0.833, 0.865] | 0.790 [0.763, 0.818] |
| the holder's, one under the price | 0.412 [0.400, 0.425] | 0.484 [0.464, 0.504] |

**The change from the earlier study** (sound − overbidding bidders; two samples, not paired; normal intervals): go on − pass +0.189 [+0.143, +0.235]
with the book's rules on the other side, and +0.078 [−0.023, +0.180] with field-v3, which is not settled. Four raises at 33 a table are too few to read.
The splits had no threshold and were not corrected for their number.

## How to read it

- **The registered sentence said too much.** It had an answer above zero mean that the book's 35 or 36 stands against sound bidders. The primary
  tests the bid he actually makes, nearly always 31. It says he should compete. It does not say he should compete to 36.
- **What the 36 test is.** The holder is held to one under his price. An opponent there makes only 0.259, so he sets three in four, and his own contract
  at the price makes 0.619. The
  book's claim is that 35 or 36 makes most of the time (p. 92), and it does here: 0.607 [0.593, 0.620] at 36. Whether to go that high over a
  bidder already at 35 is a question p. 92 does not take up.
- **Even sound contracts make less against him:** 0.398, where the sound style makes about 0.68 over all deals ([[book-responding-regular-2026-12-28]],
  another player at the table). He holds five doubles.
- **Leaving his partner in** agrees with p. 98, whose example is a riskier hand than this one.
- **Since built:** a bidder who raises sound opponents, leaves overbidders in, and never goes over his partner with these hands
  ([[book-two-trump-raiser-2026-12-28]]). The raise pays once his partner has bid, and costs while his partner is still to bid.

## Links

[[book-two-trumps-under-30-2026-12-27]] · [[book-responding-regular-2026-12-28]] · [[book-authority]] · [[book-assumptions]]
