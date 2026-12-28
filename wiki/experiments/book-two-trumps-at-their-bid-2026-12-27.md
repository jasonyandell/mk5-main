---
title: Five doubles on two trumps, played at the bid (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

## Summary

**Played at the bid, the two trumps make 0.844 [0.833, 0.855] of their contracts** when he opens at the price (4,000 deals, the book's rules in every
seat): 0.832 at 36 and 0.909 at 31. That is the book's "most of the time" (p. 92). It is worth +0.688 marks a contract, level with doubles at 30
(+0.005 [−0.026, +0.038]).

**But over a standing bid he does better to pass.** Going on at 31 to 33 is worth 0.068 marks a deal less than passing [−0.106, −0.029], so by the rule
registered below **the menu now stops these 35 hands at 30**. It still calls the two trumps there.

- **Where the cost sits:** going over his own partner (−0.165) and bidding 32 (−0.484). Over the other side at large it is a tie (−0.023 [−0.072, +0.026]),
  because their contract, with five doubles against it, makes only 0.289. He need not outbid what he can set.
- **At the top of the price it is not close:** going on at 36 (or 31) against leaving the holder in one under, −0.356 [−0.397, −0.317].
- **Field-v3 on the other side cannot tell** at the natural bid, +0.012 [−0.072, +0.096], and agrees at the top, −0.356 [−0.442, −0.272].
- **What this leans on:** the bidders are ours. A table whose bids are sounder than 0.289 would make passing worth less.

Data: `~/code/shared/b1236fd286cbd74b5cdb65e2/book-two-trumps-at-their-bid-2026-12-27.tar.gz`; Hugging Face waits on a login.

## The question

[[book-doubles-at-30-2026-12-27]] moved 35 hands of five doubles, worth just 30 as doubles, to the book's two trumps, and let them bid to their
two-trump price: 36 on 30 hands, 31 on 5. It played them for 30 only. Do they hold up at the bid?

What the book says (pp. 91-94, read for this page): Hand 26, five doubles beside the two high fours and one off, the shape of all 35 hands here,
can safely bid 35 or 36 and makes it most of the time. Page 22: raise by no more than it takes when you speak last. Page 119: a hand good for
32 is good for 35. It says nothing here of going over your own partner.

In marks a bid of 36 pays the one mark that 30 pays, so playing at 36 can only cost against playing the same hand at 30. What a higher price buys
is the auction. So the page plays two contests, and the second one decides.

## Registration (committed before any registered deal)

`scenario/two_trump_bid.py` at this commit. He holds one of the 35 hands and wins the auction at a table of `MenuBidder`s. Marks are to his side,
+1 or -1 a deal; intervals are 95% bootstraps over deals; every comparison is paired by deal. His side plays the book's rules.

- **price:** he won at 30. Doubles at 30, two trumps at 30, two trumps at his price. **Primary for the job:** the make rate and marks per contract of
  two trumps at the price, and the difference in marks from doubles at 30, against the book's setters.
- **raise:** he won over a standing bid, at 31 to 33, since this table raises by one. He goes on, or he passes and the rest of the auction runs
  without him. **Primary for the menu:** go on - pass, in marks, against the book's rules on the other side.
- **The rule.** If go on - pass lies wholly below zero, the menu stops these hands at 30. Anything else: the menu stays.
- **Second reads, no threshold:** the top of the price, where he goes on at 36 (or 31) or leaves the holder in at 35 (or 30, or his own bid if
  higher), read above all on deals whose holder our menu prices at 35 or more, since only he would have bid it; both contests with field-v3 on the
  other side; splits by price, by his bid, and by whose bid he goes over. If the top read lies wholly below zero, 36 is too high and that is a job
  of its own.
- **Chance baseline:** his side throws its lowest tile, in doubles at 30, two trumps at the price, go on, and pass.
- Seeds and deals, none used before: price, book 7701-7716, 250 each; price, field-v3 7721-7730, 100 each; raise, book 7741-7756, 250 each;
  raise, field-v3 7761-7770, 100 each. A batch that exits with an error is run once more, then dropped and reported.

**Scope.** The 35 hands are the whole group, so deals are resampled and hands are not. The bidders are ours, and mild: none jumps, none bids to
the score. Violated as ever: A1 and A2 ([[book-assumptions]]).

## Results (all 52 batches; none dropped)

**He won at 30** (`price`). Share of contracts made, and marks a contract.

| contract | made, book setters | marks | made, field-v3 setters | marks |
|---|---|---|---|---|
| doubles at 30 | 0.841 [0.830, 0.852] | +0.682 [+0.659, +0.706] | 0.817 [0.794, 0.840] | +0.634 [+0.584, +0.682] |
| two trumps at 30 | 0.925 [0.916, 0.933] | +0.850 [+0.833, +0.866] | 0.862 [0.840, 0.883] | +0.724 [+0.680, +0.766] |
| **two trumps at the price (primary)** | **0.844 [0.833, 0.855]** | **+0.688 [+0.665, +0.711]** | 0.776 [0.750, 0.802] | +0.552 [+0.500, +0.602] |
| lowest tiles, doubles at 30 | 0.824 [0.811, 0.835] | +0.647 [+0.624, +0.670] | 0.781 [0.755, 0.806] | +0.562 [+0.510, +0.612] |
| lowest tiles, two trumps at the price | 0.165 [0.154, 0.176] | −0.670 [−0.693, −0.647] | 0.092 [0.075, 0.110] | −0.816 [−0.850, −0.778] |
| deals | 4,000 | | 1,000 | |

| marks, paired by deal | book setters | field-v3 setters |
|---|---|---|
| **two trumps at the price − doubles at 30** | **+0.005 [−0.026, +0.038]** | −0.082 [−0.156, −0.010] |
| the same, price 36 (30 hands) | −0.060 [−0.095, −0.025] | −0.162 [−0.240, −0.085] |
| the same, price 31 (5 hands) | +0.350 [+0.272, +0.428] | +0.373 [+0.173, +0.573] |
| two trumps at the price − two trumps at 30 | −0.162 [−0.178, −0.145] | −0.172 [−0.214, −0.132] |
| two trumps at 30 − doubles at 30 | +0.167 [+0.141, +0.194] | +0.090 [+0.024, +0.156] |

At 36 the two trumps make 0.832 against the book's setters and 0.761 against field-v3; at 31, 0.909 and 0.860. The last line repeats
[[book-doubles-at-30-2026-12-27]] on new deals.

**He had to go over a bid** (`raise`). Marks to his side; go on − pass is paired by deal.

| | book's rules on the other side | deals | field-v3 on the other side | deals |
|---|---|---|---|---|
| go on, made | 0.716 [0.702, 0.730] | 4,000 | 0.631 [0.600, 0.661] | 1,000 |
| **go on − pass (decides)** | **−0.068 [−0.106, −0.029]** | 4,000 | +0.012 [−0.072, +0.096] | 1,000 |
| at 31 | +0.004 [−0.039, +0.045] | 3,423 | +0.105 [+0.012, +0.200] | 840 |
| at 32 | −0.484 [−0.584, −0.380] | 558 | −0.497 [−0.706, −0.288] | 153 |
| over his partner | −0.165 [−0.226, −0.103] | 1,258 | −0.006 [−0.146, +0.127] | 316 |
| over the other side | −0.023 [−0.072, +0.026] | 2,742 | +0.021 [−0.088, +0.132] | 684 |
| go on at the price − pass, one under | −0.356 [−0.397, −0.317] | 4,000 | −0.356 [−0.442, −0.272] | 1,000 |
| the same, price 36, holder good for 35 | −0.431 [−0.501, −0.361] | 1,373 | −0.372 [−0.517, −0.221] | 317 |
| lowest tiles, go on − pass | −0.669 [−0.710, −0.629] | 4,000 | −0.612 [−0.694, −0.530] | 1,000 |

Nineteen deals went to 33 against the book's rules and seven against field-v3, too few to read. The splits had no threshold and were not corrected
for their number.

## What changed

- `menu_choice` and `menu.silas` stop the 35 hands at 30. Every other hand of four doubles or more calls and bids as before, and the two agree on
  every line. `Priced` in `scenario/two_trump_bid.py` is the menu as it was; the first `raise` batch replays byte for byte under it.
- **Raising to 31 is a tie, not a loss.** The rule was for the bid as a whole, so the menu stops at 30; the cost sits at 32 and over his own partner.
- **Not a verdict on the book's 35 or 36.** The book bids those to win an auction from bidders who bid soundly, in a game to 250 points. Played as
  an opening bid it holds up as p. 92 says. What our arena lacks is the bidder who must be outbid.
- **Tested since:** the 546 hands on two trumps because doubles price under 30 (Hand 26 is one) stop at 30 too
  ([[book-two-trumps-under-30-2026-12-27]]).

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-at-30-2026-12-27]] · [[book-doubles-two-trumps-2026-12-27]]
