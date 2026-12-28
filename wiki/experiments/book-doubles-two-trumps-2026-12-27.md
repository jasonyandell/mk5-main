---
title: Doubles or two trumps, on hands that fit both (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

## Summary

**On hands our menu prices at exactly 30 in doubles and that also fit the book's two trumps, the two trumps make more of their contracts:** 0.913
against 0.866. Doubles − two trumps is −0.047 [−0.061, −0.033] (4,000 deals, the book's rules in every seat). That was the primary, and it sides
with what the book says of Hand 26.

- **Under 30, Hand 26's own group:** −0.060 [−0.079, −0.042]. Our menu calls two trumps there, and the table agrees.
- **Over 30:** +0.070 [+0.050, +0.088]. Doubles are the better call, as our menu has it.
- **So the book's count sorts these hands well.** The one mistake is at 30, where the menu calls doubles and never weighs the two trumps.
- **Field-v3 setters:** −0.179 [−0.220, −0.138] under 30, −0.009 [−0.043, +0.025] at 30 (cannot tell), +0.040 [−0.015, +0.092] over 30 (cannot tell).
- **Whole table, new rival:** doubles − pip +0.160 [+0.146, +0.174]. Against a suit of three it is level again, +0.006 [−0.014, +0.026].

Data: `~/code/shared/dc397a6265b3b833329d7544/book-doubles-two-trumps-2026-12-27.tar.gz`; Hugging Face waits on a login.

## The question

[[book-doubles-gate-2026-12-27]] weighed doubles against the bidder's best pip trump, but on a hand with no suit of three the pip arm picked
its suit by exposure and had no line for two trumps. The book has both (pp. 91-96, Hands 26 and 27), and says of Hand 26, five
doubles and two fours, that there the two trumps make the stronger bid (p. 94). The archive lacks p. 90, with that hand's diagram; its seven
tiles are read off the play on pp. 91-93. Our menu now calls and plays them. It calls two trumps where doubles
are priced under 30 and never weighs them against a doubles bid of 30 or more. This page plays that contest.

## Registration (committed before any registered deal)

- `scenario/doubles_table.py`, all four seats bidding by the menu at 0-0. Each kept contract is played four times at the auction's bid: in doubles
  and in the pip rival by the book's rules, and in each by lowest tiles. The rival is the book's two trumps where the hand fits them
  (`two_trump_choice`), else a suit of three, else his best of any length.
- **Three groups of hands that fit two trumps**, by the price our menu gives them in doubles: under 30 (546 hands, Hand 26 among
  them; the menu calls two trumps), at 30 (40 hands), over 30 (172 hands; at 30 and over the menu calls doubles). His hand is drawn
  uniformly from the group, the other three from the rest; the deal is kept when he wins the auction.
- **The whole table again**, random deals whose auction ends in doubles, as on the gate page, with the new rival.
- Measure: share of contracts made, paired by deal, 95% bootstrap over deals. The groups are every such hand, not a sample
  of hands, so deals are what is resampled.
- **Primary:** doubles − two trumps over the whole at-30 group (doubles priced at 30, whatever the auction's bid), the book's setters. An interval below zero sides with two trumps, above zero with doubles, and
  one that covers zero says our table cannot tell them apart.
- **Second reads, no threshold:** the same under 30 (where the book speaks, on Hand 26) and over 30; doubles − pip on the whole table; every read
  against field-v3 setters. Splits: rival, doubles held, bid, bid over the two-trump price.
- **Chance baselines:** each declaration played by lowest tiles. They say how much of a difference is the declaration and how much the play; they
  do not decide the primary.
- Seeds and deals: book setters, table 7401-7424, at 7431-7446, under 7451-7466, over 7471-7478, 250 deals each; field-v3 setters, table 7501-7510, at
  7511-7520, under 7521-7530, over 7531-7534, 100 each. A batch that exits with an error is
  run once more, then dropped and reported. The pilots (seeds 9992, 9993) were read
  for cost only.

**Scope.** Contracts are the ones our menu's auctions reach, mostly at 30, where the book bids Hand 26 at 35 or 36. Doubles on a hand under 30
are a call our menu would not make; that arm is there because the book names that comparison. The book weighs
bids and we weigh one contract at one bid, so the size of the bid each hand supports is not measured, nor are the match score or the partner help
the book adds to a doubles bid (pp. 79, 81). `menu_choice` charges doubles for a missing 6-6 or 5-5; its two-trump price leaves out the setter
with three trumps (p. 93), but the play meets him. Violated as ever: A1 and A2 ([[book-assumptions]]).

## Results (all 98 batches; none dropped)

Share of contracts made, 95% bootstrap over deals.

| group, setters | doubles | pip rival | **doubles − rival** | lowest tiles, doubles | lowest tiles, rival | deals |
|---|---|---|---|---|---|---|
| **at 30, book (primary)** | 0.866 | 0.913 | **−0.047 [−0.061, −0.033]** | 0.840 | 0.473 | 4,000 |
| at 30, field-v3 | 0.809 | 0.818 | −0.009 [−0.043, +0.025] | 0.771 | 0.301 | 1,000 |
| under 30, book | 0.725 | 0.785 | −0.060 [−0.079, −0.042] | 0.599 | 0.464 | 4,000 |
| under 30, field-v3 | 0.546 | 0.725 | −0.179 [−0.220, −0.138] | 0.411 | 0.286 | 1,000 |
| over 30, book | 0.910 | 0.841 | +0.070 [+0.050, +0.088] | 0.800 | 0.488 | 2,000 |
| over 30, field-v3 | 0.802 | 0.762 | +0.040 [−0.015, +0.092] | 0.708 | 0.275 | 400 |
| whole table, book | 0.842 | 0.683 | +0.160 [+0.146, +0.174] | 0.664 | 0.444 | 6,000 |
| whole table, field-v3 | 0.737 | 0.560 | +0.177 [+0.138, +0.215] | 0.532 | 0.314 | 1,000 |

The whole table against the book's setters, by the rival:

| rival | doubles − rival | deals |
|---|---|---|
| two trumps, doubles priced at 30 | −0.069 [−0.194, +0.042] | 72 |
| two trumps, doubles priced over 30 | +0.066 [+0.029, +0.104] | 579 |
| a suit of three or more | +0.006 [−0.014, +0.026] | 1,901 |
| neither | +0.265 [+0.245, +0.284] | 3,448 |

At 30, by doubles held, book setters: five −0.073 [−0.089, −0.058] (3,273; 35 hands), four +0.070 [+0.041, +0.100] (727; 5 hands). Against field-v3:
five −0.076 [−0.112, −0.041], four +0.280 [+0.201, +0.365]. This split was named for all groups, with no threshold; that it matters is seen
after the fact. The remaining splits are in the archive's `two-trumps.json`.

## Reading it, under [[book-authority]]

- **The two-trump call pays through its play.** Lowest tiles make under half of these contracts in two trumps and most of them in doubles. The
  book's line is worth +0.439 [+0.422, +0.456] over lowest tiles at 30 in two trumps, and +0.026 [+0.018, +0.035] in doubles.
- **The likely repair:** at a doubles price of 30, call the two trumps with five doubles. The four-double hands are only five, and lean the
  other way. The repair wants fresh seeds, since the split suggested it. (Done the same day: it held, and the menu changed,
  [[book-doubles-at-30-2026-12-27]]. "Our menu" on this page is the one before.)
- **It is a small corner.** 72 of 6,000 doubles contracts were hands of this kind.
- **Most of the whole-table edge is hands with neither.** With no suit of three and no two-trump line, the rival is a suit nobody would choose.
- The gate page's +0.190 came from other deals, before the two-trump call and its play, so its distance from +0.160 has no paired interval.

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-gate-2026-12-27]] · [[w42]]
