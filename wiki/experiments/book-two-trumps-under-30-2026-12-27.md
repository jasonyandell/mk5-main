---
title: Hand 26's group at the bid (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-28
status: complete
---

## Summary

**Over a standing bid these hands do better to pass, against the book's rules on the other side:** going on is worth 0.137 marks a deal less
[−0.169, −0.105] (6,000 deals). By the rule registered below **the menu now stops them at 30**, Hand 26 among them.

**Field-v3 on the other side does not agree.** There going on − passing is +0.060 [−0.026, +0.146]: no difference shown, and the interval leaves out
−0.137. The rule named the book's table as the one that decides, so the menu moved; the stop is a fact about that table, not about Hand 26.

- **Why passing pays:** the other side's standing contracts make only 0.241 [0.228, 0.254] against five or six doubles. Played by field-v3 they
  make 0.390 [0.353, 0.426], and the gain from passing is gone. All of the cost is in going over the other side (−0.198); over his partner it is
  level (−0.008 [−0.061, +0.044]).
- **As an opening bid at the price** the two trumps make 0.715 [0.701, 0.729], worth +0.430 marks: 0.702 at 36, 0.768 at 31. At 30 they make 0.831.
- **What this leans on:** our bidders overbid, and the book itself says to leave such a bidder in (p. 56). Against sound bidders
  raising to 31 does pay ([[book-two-trumps-sound-bidders-2026-12-28]]).

Data: `~/code/shared/3fa09de4d529d4a49dfb5794/book-two-trumps-under-30-2026-12-27.tar.gz`; Hugging Face waits on a login.

## The question

Our menu calls two trumps on 546 hands because their doubles price under 30 as trumps. Hand 26 is one. [[book-two-trumps-at-their-bid-2026-12-27]]
stopped a neighbouring 35 hands at 30, since over a standing bid passing was worth more. Should this group stop there too?

| doubles he holds | two-trump price | hands |
|---|---|---|
| four, with two offs (Hand 27's shape) | 30 | 25 |
| five, with one off (Hand 26's shape) | 36 | 423 |
| five, with one off | 31 | 92 |
| six, with no off | 36 | 6 |

The four-double hands never raise, so the auction question is about the other 521.

What the book says (read for this page): Hand 26 can bid 35 or 36 (p. 92); Hand 27 no more than 30 (p. 94). A player known to overbid may be left
in, for the chance to set him (p. 56). A risky raise over your own partner's 30 is poor, and he is better helped (p. 98). A hand good for 32 is good
for 35 (p. 119). It does not say whether Hand 26 should go over a standing bid, or over its partner's. Six doubles and no off is not in its examples.

## Registration (committed before any registered deal)

`scenario/two_trump_bid.py --hands under`, at this commit: the first study's contests, arms and reads. He holds one of the 546 hands, drawn
uniformly, and wins the auction at a table of our bidders, where these hands bid to their two-trump price. Marks are to his side, +1 or -1 a deal;
intervals are 95% bootstraps over deals; every comparison is paired by deal. His side plays the book's rules.

- **raise** (decides the menu): he won over a standing bid. He goes on, or he passes and the rest of the auction runs without him.
  **Primary:** go on - pass, in marks, against the book's rules on the other side.
- **price:** he won at 30. Doubles at 30, two trumps at 30, two trumps at his price. **Primary:** the make rate and marks of two trumps at the price.
- **The rule.** If go on - pass lies wholly below zero, the menu stops the group at 30. Anything else: the menu stays.
- **Second reads, no threshold:** field-v3 on the other side, both contests; how often the standing contracts make; the top of the price, where he
  goes on at 36 (or 31) or leaves the holder in one under; splits by doubles held, price, his bid, and whose bid he goes over.
- **Chance baseline:** his side throws its lowest tile.
- Seeds and deals, none used before: raise, book 7801-7824, 250 each; raise, field-v3 7831-7840, 100 each; price, book 7851-7866, 250 each;
  price, field-v3 7871-7880, 100 each. A batch that exits with an error is run once more, then dropped and reported.

**Scope.** The bidders are ours: none jumps, none bids to the score. The hands are the whole group, so deals are resampled and hands are not.
Violated as ever: A1 and A2 ([[book-assumptions]]).

## Results (all 60 batches; none dropped)

One field-v3 batch (7831) first stopped before dealing, since the net was missing from the new worktree; it ran once the net was linked.

**He had to go over a bid** (`raise`). Marks to his side; differences are paired by deal.

| | book's rules on the other side | deals | field-v3 on the other side | deals |
|---|---|---|---|---|
| **go on − pass (decides)** | **−0.137 [−0.169, −0.105]** | 6,000 | +0.060 [−0.026, +0.146] | 1,000 |
| five doubles | −0.138 [−0.171, −0.106] | 5,923 | +0.063 [−0.024, +0.153] | 990 |
| six doubles | −0.052 [−0.312, +0.208] | 77 | −0.200 [−0.800, +0.400] | 10 |
| at 31 | −0.093 [−0.128, −0.059] | 5,101 | +0.111 [+0.018, +0.201] | 868 |
| at 32 | −0.374 [−0.456, −0.290] | 855 | −0.270 [−0.524, +0.000] | 126 |
| over his partner | −0.008 [−0.061, +0.044] | 1,935 | +0.231 [+0.083, +0.372] | 312 |
| over the other side | −0.198 [−0.239, −0.159] | 4,065 | −0.017 [−0.128, +0.090] | 688 |
| priced at 36 | −0.146 [−0.181, −0.110] | 5,074 | +0.065 [−0.031, +0.158] | 837 |
| priced at 31 | −0.089 [−0.171, −0.006] | 926 | +0.037 [−0.184, +0.258] | 163 |
| go on at the price − pass, one under | −0.340 [−0.372, −0.308] | 6,000 | −0.132 [−0.220, −0.046] | 1,000 |
| the same, price 36, holder good for 35 | −0.384 [−0.444, −0.323] | 1,846 | −0.280 [−0.430, −0.131] | 321 |
| lowest tiles, go on − pass | −0.592 [−0.626, −0.559] | 6,000 | −0.508 [−0.588, −0.426] | 1,000 |

| share of contracts made | book's rules on the other side | field-v3 on the other side |
|---|---|---|
| his, going on | 0.694 [0.682, 0.705] | 0.629 [0.599, 0.660] |
| the standing contract, all | 0.411 [0.399, 0.424] | 0.447 [0.417, 0.478] |
| the other side's | 0.241 [0.228, 0.254] | 0.390 [0.353, 0.426] |
| his partner's | 0.769 [0.750, 0.787] | 0.574 [0.519, 0.628] |

Four-double hands are priced at 30 and never raise. Bids of 33 are too few to read (44 and 6 deals).

**He won at 30** (`price`).

| contract | made, book setters | marks | made, field-v3 setters | marks |
|---|---|---|---|---|
| doubles at 30 | 0.779 [0.766, 0.791] | +0.557 | 0.596 [0.566, 0.626] | +0.192 |
| two trumps at 30 | 0.831 [0.819, 0.842] | +0.661 | 0.759 [0.733, 0.786] | +0.518 |
| **two trumps at the price (primary)** | **0.715 [0.701, 0.729]** | **+0.430 [+0.402, +0.459]** | 0.653 [0.623, 0.682] | +0.306 |
| the same, four doubles (30) | 0.780 [0.722, 0.834] | +0.561 | 0.604 [0.472, 0.736] | +0.208 |
| the same, five doubles (36 or 31) | 0.712 [0.697, 0.726] | +0.424 | 0.654 [0.624, 0.685] | +0.308 |
| lowest tiles, two trumps at the price | 0.271 [0.257, 0.284] | −0.459 | 0.191 [0.167, 0.216] | −0.618 |
| deals | 4,000 | | 1,000 | |

Six doubles came up 21 and 10 times, too few to read. Two trumps at 30 lead doubles at 30 by +0.104 [+0.071, +0.137] marks against the book's
setters and +0.326 [+0.248, +0.406] against field-v3, so the call itself stands.

The splits had no threshold and were not corrected for their number.

## What changed

- `menu_choice` and `menu.silas` stop two trumps at 30 on every hand: 521 hands moved, 429 from 36 and 92 from 31. No declaration changed.
- **The cost sits elsewhere than in the first study.** The 35 hands lost by going over their own partner (−0.165); these lose by going over the
  other side. We have not looked into why.
- **Tested since:** with sound bidders in the other seats, going on beats passing by +0.052 [+0.019, +0.086], at 31 and over the other side only
  ([[book-two-trumps-sound-bidders-2026-12-28]]).

## Links

[[book-authority]] · [[book-assumptions]] · [[book-two-trumps-at-their-bid-2026-12-27]] · [[book-doubles-two-trumps-2026-12-27]]
