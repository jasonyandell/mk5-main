---
title: A table that declares doubles, played by the book (#245, #201, 2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

## The question

Two rules of the bidder's were repaired from Winning 42's p. 77: an off's guard is its double or
the top tile left in its suit (44f9a7f1), and he wins the trump trick whose loss sets him (d8298129).
On Hand 23 they are worth 25 makes in 100 ([[book-line-play-out-2026-10-22]]). At tables where nobody
declares doubles they are worth 0.00 to +0.02 marks a game ([[no-plan-2026-10-14]],
[[crisis-read-reprice-2026-10-14]]). Chapter 9 is about doubles as trumps. So: seat a table that
declares them.

## The table

`scenario/doubles_table.py`. All four seats bid by `MenuBidder`, the book's full menu, at 0-0, the
shaker rotating. A deal is kept when the auction ends in doubles as trumps (about one in 126). The
contract is then played once per arm. The arms change the declaring side only:

- **new**: the book's rules as they stand, the lowest legal tile where none fires, no planner.
- **old**: the same with the bidder's rules of 64ecc6cf, before both repairs.
- **pip**: the rules as they stand, calling the bidder's best pip trump at the same bid.
- **lowest**: the lowest legal tile, both partners. The chance baseline.

**Who sits opposite.** #201 found that Zeb on Lem's field-v3 net sees doubles and plays them badly.
The setters are therefore the book's own rules, the defence the chapter describes, in the primary
reads. Field-v3 setters are a second table, a check that the reads are not peculiar to ours.

**The engine check, before any registered deal.** Today's engine playing the old rules reproduced
step C's October runs, and playing the new rules December's, tile for tile: 100 deals of each of
Hands 23, 24 and 25, 600 of 600.

## Registration (committed before any registered deal)

- Book setters: seeds 7001-7024, 500 deals each, 12,000 deals. Field-v3 setters: seeds 7101-7140,
  40 each, 1,600 deals. A batch that fails is dropped and reported. The pilot (seed 9990) was read
  for its bids and cost only.
- Measure: share of contracts made, paired by deal, 95% bootstrap over deals.
- **Primary 1, our encoding:** new − old > 0 against the book's setters. Expected +0.01 to +0.05.
- **Primary 2, the book's claim** (p. 75: with many doubles and such offs, doubles are the better
  trump): new − pip > 0 against the book's setters.
- Chance: new − lowest.
- Splits, the chapter's own: how many of the 6-6 and 5-5 he holds (p. 76 against p. 78), four
  doubles or five and more (p. 75), and the bid. No threshold on any.

**Scope.** Which hands declare doubles is `menu_choice`'s gate, our reading of the chapter, and it
prices no trump losers (#230). `MenuBidder` goes only as high as the auction makes it, so the bids are
mostly 30 and 31. The pip suit is our pick. Primary 2 tests the chapter through all three. Violated
as ever: A1 and A2 ([[book-assumptions]]). A10 is held.

**The framing review.** A fresh-context reader read Chapter 9 and the draft. From it: the doubles-count
split, the gate named as ours, and the claim scoped to the bids. It thought Hand 23 has no 3-3. The
page image shows one, so our diagram stands.
