---
title: Hand 26's group over a sound bidder's bid (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: registered
---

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

## Links

[[book-two-trumps-under-30-2026-12-27]] · [[book-responding-regular-2026-12-28]] · [[book-authority]] · [[book-assumptions]]
