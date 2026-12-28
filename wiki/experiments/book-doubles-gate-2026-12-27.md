---
title: Doubles called as the book calls them, then played (#269, 2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

## Summary

**The menu now calls doubles as the chapter does, five and six of them included, and the hands it calls make their bid 85 times in 100**
(0.847 [0.841, 0.854], 11,500 contracts, the book's rules in every seat). Under the old gate it was 66, on that menu's own hands.

- **Primary, as registered:** doubles − pip is +0.190 [+0.180, +0.200] of contracts made. Above zero.
- **Most of that comes from hands with no pip suit to call.** In 69% of the deals his best pip suit had two trumps or fewer, and our rules
  have no line for a two-trump hand. There even the lowest tile, played in doubles, does well: over all deals it makes 0.671 against
  the pip arm's 0.657. So the primary says these are doubles hands, not how well our rules play them.
- **Against a real pip suit, three trumps, it is level:** +0.004 [−0.010, +0.019], 3,604 deals. The old gate's hands, all of this kind, read
  −0.080 [−0.091, −0.069] on other deals. A tie is not agreement.
- **Field-v3 setters:** +0.162 [+0.133, +0.192] over all, but −0.077 [−0.124, −0.030] against a pip suit of three (469 deals).

Data: `~/code/shared/28b13431e7549b4dc04b449a/book-doubles-gate-2026-12-27.tar.gz`; Hugging Face waits on a login.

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

The menu this study played had no two-trump call and passed Hand 26, where the book bids 35 on two fours. The call and its line were
added later the same day; the replay with them is [[book-doubles-two-trumps-2026-12-27]].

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

## Results (62 of 64 batches)

Two batches were dropped, book seed 7217 and field-v3 seed 7339: a book rule asked about a belief with no worlds left and the engine stopped
(#270). Share of contracts made, paired by deal, 95% bootstrap.

| read | book setters (11,500) | field-v3 setters (1,560) |
|---|---|---|
| doubles | 0.847 [0.841, 0.854] | 0.702 [0.679, 0.724] |
| pip, his best pip trump | 0.657 [0.648, 0.666] | 0.540 [0.515, 0.565] |
| lowest tile in doubles, the chance baseline | 0.671 [0.662, 0.680] | 0.546 [0.522, 0.571] |
| **primary: doubles − pip** | **+0.190 [+0.180, +0.200]** | +0.162 [+0.133, +0.192] |
| **doubles − pip, a pip suit of three** | **+0.004 [−0.010, +0.019]** (3,604) | −0.077 [−0.124, −0.030] (469) |
| doubles − lowest | +0.176 [+0.167, +0.185] | +0.156 [+0.130, +0.181] |

Doubles − pip against the book's setters, by the registered splits:

| split | | |
|---|---|---|
| doubles held | four +0.160 [+0.148, +0.172] (8,332) | five +0.269 [+0.249, +0.290] (2,628) |
| | six +0.258 [+0.219, +0.298] (534) | seven: 6 deals |
| top doubles | 6-6 and 5-5 +0.211 [+0.199, +0.222] (8,656) | one of them +0.128 [+0.107, +0.148] (2,844) |
| his pip suit | two trumps +0.237 [+0.224, +0.251] (7,023) | one +0.578 [+0.541, +0.615] (860) |
| bid | 30 +0.196 [+0.185, +0.208] (9,294) | 31 +0.155 [+0.131, +0.180] (1,900) |

## Reading it, under [[book-authority]]

- **The gap in our menu was real.** Five and six doubles make 28% of the hands it now calls, and the old menu called none of them.
- **The pip arm is a weak rival on most deals, by our own doing.** It is ranked by exposure, so with no suit of three it sometimes names a
  suit shorter than his longest, and it plays two trumps without the book's two-trump line (pp. 91-93). Hand 26 is the book's warning
  that such a hand can be the better call. Encoding that line is what would make this a contest.
- **Where he has a suit of three, our tools see no edge for doubles.** The book calls doubles on two such hands for a line of play, and our rules
  leave that line (#245). How often they follow it here was not measured.
- **Field-v3 still plays doubles badly as a setter** (#201), and doubles still trail a suit of three against it.
- The old and new gates were read on different deals chosen by different menus, so their difference has no paired interval.

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-table-2026-12-27]] · [[ch9-at-the-table-2026-10-17]] ·
[[book-line-play-out-2026-10-22]] · [[w42]]
