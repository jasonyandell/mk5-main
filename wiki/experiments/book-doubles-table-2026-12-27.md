---
title: A table that declares doubles, played by the book (#245, #201, 2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

## Summary

**Our table cannot yet test the chapter's claim, because our menu leaves out the chapter's best hands.** Found
after the run: `menu_choice` weighs doubles only beside a pip suit of three, so it calls them with exactly four
doubles, never with five or six, and passes 2,277 of the 4,410 five-double hands (#269). The same gate chose the
hands of #189 and #201 ([[ch9-at-the-table-2026-10-17]]); step C fixed the book's own hands and is not touched. On the 12,000 contracts it did call:

- **The p. 77 repairs help here, and very little:** +0.006 [+0.004, +0.007] of contracts made. Above zero as
  registered, below the +0.01 to +0.05 expected.
- **On these hands our book player makes the pip suit more often than doubles:** 0.738 against 0.658, new − pip
  −0.080 [−0.091, −0.069]. Registered above zero: a miss, scoped to our gate, our pip pick and our encoding.
- **It turns on the two top doubles, the chapter's own cut.** With the 6-6 and 5-5 doubles make 0.055 [0.039, 0.072] more;
  with neither, 0.300 [0.272, 0.328] fewer. Against field-v3 setters the order is the same, but the first is below zero too.

Data: `~/code/shared/ad7b4cee923ccb062c0bb7b4/book-doubles-table-2026-12-27.tar.gz`; Hugging Face waits on a login.

## The question

Two rules of the bidder's were repaired from Winning 42's p. 77: an off's guard is its double or
the top tile left in its suit (44f9a7f1), and he wins the trump trick whose loss sets him (d8298129).
On Hand 23 they are worth 25 makes in 100 ([[book-line-play-out-2026-10-22]]). At tables where nobody
declares doubles they are worth 0.00 to +0.02 marks a game ([[no-plan-2026-10-14]],
[[crisis-read-reprice-2026-10-14]]). Chapter 9 is about doubles as trumps. So: seat a table that
declares them.

## The table

`scenario/doubles_table.py` as of 325fc8ed (later versions drop the old arm). All four seats bid by `MenuBidder`, the book's full menu, at 0-0, the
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

## Results (64 of 64 batches, none dropped)

Share of contracts made, paired by deal, 95% bootstrap.

| read | book setters (12,000) | field-v3 setters (1,600) |
|---|---|---|
| new, the rules as they stand | 0.658 [0.649, 0.666] | 0.499 [0.474, 0.523] |
| old, before the p. 77 repairs | 0.652 [0.643, 0.660] | 0.493 [0.469, 0.518] |
| pip, his best pip trump | 0.738 [0.729, 0.745] | 0.644 [0.621, 0.668] |
| lowest tile, the chance baseline | 0.499 [0.490, 0.508] | 0.350 [0.327, 0.373] |
| **primary 1: new − old** | **+0.006 [+0.004, +0.007]** | +0.006 [+0.001, +0.011] |
| **primary 2: new − pip** | **−0.080 [−0.091, −0.069]** | −0.145 [−0.175, −0.115] |
| new − lowest | +0.158 [+0.150, +0.167] | +0.149 [+0.124, +0.173] |

The repairs change the play on 4.1% of deals: 85 sets become makes, 16 makes become sets. In points a hand, new − old is
+0.15 [+0.13, +0.18].

New − pip by the registered splits:

| he holds | book setters | field-v3 setters |
|---|---|---|
| both the 6-6 and 5-5 | +0.055 [+0.039, +0.072] (3,366) | −0.071 [−0.123, −0.020] (454) |
| one of them | −0.084 [−0.099, −0.069] (6,683) | −0.146 [−0.187, −0.104] (883) |
| neither | −0.300 [−0.328, −0.272] (1,951) | −0.270 [−0.342, −0.198] (263) |

By bid, against the book's setters: −0.046 [−0.059, −0.032] at 30 (7,434), −0.137 [−0.157, −0.117] at 31 (3,841), −0.123
[−0.172, −0.075] at 32 (705); 20 more were bid 33. The split by four doubles or five is empty: every hand held four.

## Reading it, under [[book-authority]]

- **The empty split is the finding.** The chapter's bidder holds four or five doubles (p. 75). Ours was never
  allowed five. A hand of our own making, 6-6 5-5 4-4 3-3 2-2 with the 6-5 and 4-1 risks 11 points by the book's surface count, and our menu passes it.
- **The other end of the gate is loose.** The book counts trump losers first (pp. 76-81). Our menu does not, and calls
  doubles with neither top double. `ch9_doubles_loss` holds that count, and no player reads it.
- **The two contracts are not equally well played.** Most of the encoded rules come from pip chapters. New − pip compares our
  encoding of one with our encoding of the other.
- **Against field-v3 even the top-double hands favour the pip suit.** So the +0.055 is scoped to setters who play
  the book's defence. Every arm makes fewer contracts against field-v3, on its own deals.
- **The repairs seldom come up here.** They change the play on 4 in 100 of this table's contracts. On the book's Hand 23
  they were worth 25 makes in 100.

**The restoring measurement (#269):** weigh doubles from four up with a high off, pip suit or none, price them by the
book's count, and play this table again on fresh seeds. Done the same day: [[book-doubles-gate-2026-12-27]].

## Links

[[book-authority]] · [[book-assumptions]] · [[ch9-at-the-table-2026-10-17]] · [[book-line-play-out-2026-10-22]] ·
[[no-plan-2026-10-14]] · [[w42]]
