---
title: Doubles or two trumps, on hands that fit both (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: registered
---

## Summary

Registered, not yet played.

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

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-gate-2026-12-27]] · [[w42]]
