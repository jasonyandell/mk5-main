---
title: Hand 26's group at the bid (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: registered
---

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

## Links

[[book-authority]] · [[book-assumptions]] · [[book-two-trumps-at-their-bid-2026-12-27]] · [[book-doubles-two-trumps-2026-12-27]]
