---
title: Five doubles priced at 30, two trumps instead (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: running
---

## Summary

Registered, not yet run.

## The question

[[book-doubles-two-trumps-2026-12-27]] played 40 hands that our menu prices at exactly 30 in doubles and that also fit the book's two trumps.
The two trumps made more of them. The split by doubles held (35 hands of five, 5 hands of four) pointed opposite ways, and was read after the
fact. This page plays the same contest on fresh seeds, to decide one line of `menu_choice` and `menu.silas`.

What the book says (Chapters 9 and 11, read whole before this was sealed): it gives no rule by the count of doubles. It looks at which doubles
and which offs. Its own five-double hand without the 6-6 goes to two trumps, for 35 or 36, because the 6-6 costs doubles the first trick (pp. 91-93).
Its four-double hand on two trumps is worth 30 at most (pp. 94-96). All 35 hands here lack the 6-6 too, and hold the 6-5 and 5-5. So "five" is
our gate for its reason, not its words.

## Registration (committed before any registered deal)

- `scenario/doubles_table.py batch --hands at`, unchanged, at this commit: the menu as it stands bids the auction, so every contract is at 30.
- **Primary:** doubles − two trumps, share of contracts made, on the deals whose bidder holds five doubles; the book's setters; paired by deal, 95%
  bootstrap over deals.
- **The rule.** Interval below zero: the menu calls the two trumps on a five-double hand priced at 30 in doubles. Anything else: the menu stays.
  The four-double hands stay in doubles either way.
- **Second reads, no threshold:** the same on four doubles; both against field-v3 setters; and, because the menu would also let such a hand bid to
  its two-trump price (36 on 29 of the 35 hands, 31 on 6), how often the two trumps take that many points in these games. They are played for 30, so
  that last read is a guide and no more.
- **Chance baseline:** both declarations played by lowest tiles.
- Seeds and deals: book setters 7601-7616, 250 deals each; field-v3 setters 7621-7630, 100 each. No seed was used before. A batch that exits with
  an error is run once more, then dropped and reported.

**Scope.** The 35 hands are the whole group, so deals are resampled and hands are not. The hands were chosen because an earlier run on the same hands
favoured the call; the seeds are new and the hands are not. Violated as ever: A1 and A2 ([[book-assumptions]]).

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-two-trumps-2026-12-27]] · [[book-doubles-gate-2026-12-27]]
