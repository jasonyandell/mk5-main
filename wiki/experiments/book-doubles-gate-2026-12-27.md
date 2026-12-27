---
title: Doubles called as the book calls them, then played (#269, 2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: registered
---

## The gate

[[book-doubles-table-2026-12-27]] found that our menu never called doubles with five or six of them, and called them with neither
top double. The repaired `menu_choice` weighs doubles from four up when he has no pip suit of three, or when the best one leaves a high
off. It calls them when the hand, its line played out, loses 12 points or less (`ch9_doubles_loss`), and bids 42 less that loss. A hand
with neither the 6-6 nor a high off still goes to no trump first (p. 80).

**This is not the price #269 asked for.** The issue said to set the book's surface count against the pip suit's. On that count Hands 23
and 24 lose 22 and 23 points in doubles against 16 and 17 in their pip suits, and the book calls doubles on both: it plays the line
out first (pp. 76-79). The new count takes three safe offs from those lines: a tile with everything above it in hand, a six behind the
6-5, and the 6-4 when another off draws the 6-5 and he holds the 6-6.

| hand | our count in doubles | the book |
|---|---|---|
| 23 | 11 | bids 31 in doubles |
| 24 | 12 | bids 30 in doubles |
| 25 | 18 | counts 13 or more, calls no trump |
| 26 | 23 | counts 17 and a trick, calls fours |
| 27 | 35 | would not bid it in doubles, calls fours |

These five hands shaped the rule, so they do not test it.

| doubles held | hands | old menu calls doubles | new menu |
|---|---|---|---|
| 4 | 46,550 | 3,524 | 1,721 |
| 5 | 4,410 | 0 | 530 |
| 6 | 147 | 0 | 88 |

`menu.silas` gives the same three calls and the same declaration on all 51,108 hands of four doubles or more.

**The framing review.** A fresh-context reader read Chapter 9, Hands 26 and 27 and the code, before any registered deal. Two of its points
changed the rule: the high off is asked for only beside a pip suit (p. 78 says "usually"), and a missing 6-6 costs a five besides the
trick (p. 80 fears 5 to 10). Three stand as our reading, not the book's words:

- An off is priced by the suit it leads. The book's surface tallies also count its low side.
- A held 6-5 draws the 6-4 whatever else is lost. The book shows that for a low six only.
- Doubles need a hand that makes 30 with no partner help. The book would go further, to 35 on Hand 24, with it.

The menu has no two-trump call, so it still passes Hand 26, where the book bids 35 on two fours.

## Registration (committed before any registered deal)

- `scenario/doubles_table.py`: all four seats bid by the new menu at 0-0, a deal is kept when the auction ends in doubles, and the contract is
  played once in doubles, once in the bidder's best pip suit at the same bid, once by lowest tiles in doubles.
- Book setters: seeds 7201-7224, 500 deals each. Field-v3 setters: seeds 7301-7340, 40 each. A failed batch is dropped and reported. The
  pilot (seed 9991, 110 deals, on the draft rule) was read for bids, shapes and cost only.
- Measure: share of contracts made, paired by deal, 95% bootstrap over deals.
- **Primary:** doubles − pip > 0 against the book's setters. The chance baseline is doubles − lowest.
- **Second read, registered because the pilot's shapes call for it:** the same, where his pip suit has three trumps or more. In most of
  the pilot's hands it had two or fewer, and a two-trump hand has a line of its own (pp. 91-93) that our rules do not play. The primary
  mixes those hands in, so it can pass on a weak alternative. This read cannot.
- Splits, no threshold: four doubles, five, six; how many of the 6-6 and 5-5; the bid.

**Scope.** The price assumes the book's line, and our rules leave it on Hands 23 and 24 (#245). The chapter does not say doubles beat pip
suits, only that they do on such hands; the five-double hands it works out go elsewhere (Hands 25, 26). Violated as ever: A1 and A2
([[book-assumptions]]).

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-table-2026-12-27]] · [[ch9-at-the-table-2026-10-17]] ·
[[book-line-play-out-2026-10-22]] · [[w42]]
