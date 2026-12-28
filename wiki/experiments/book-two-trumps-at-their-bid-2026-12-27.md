---
title: Five doubles on two trumps, played at the bid (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: registered
---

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

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-at-30-2026-12-27]] · [[book-doubles-two-trumps-2026-12-27]]
