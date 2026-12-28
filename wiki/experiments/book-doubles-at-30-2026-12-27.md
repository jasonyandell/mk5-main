---
title: Five doubles priced at 30, two trumps instead (2026-12-27)
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

## Summary

**It holds on fresh seeds.** On five-double hands priced at exactly 30 in doubles, the book's two trumps make 0.927 of their contracts and doubles
0.833: doubles − two trumps −0.093 [−0.109, −0.078] (3,292 deals, the book's rules in every seat). Lowest tiles make 0.449 in the two trumps and
0.821 in doubles.

- **The menu changed.** `menu_choice` and `menu.silas` now call the two trumps on those 35 hands, and on no others.
- **Four doubles stay in doubles:** +0.056 [+0.025, +0.086] (708 deals, 5 hands).
- **Field-v3 setters agree on both:** −0.058 [−0.093, −0.022] with five, +0.292 [+0.211, +0.373] with four.

Data: `~/code/shared/74d063528ced10ad7f5596ba/book-doubles-at-30-2026-12-27.tar.gz`; Hugging Face waits on a login.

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
  its two-trump price (36 on 30 of the 35 hands, 31 on 5), how often the two trumps take that many points in these games. They are played for 30, so
  that last read is a guide and no more.
- **Chance baseline:** both declarations played by lowest tiles.
- Seeds and deals: book setters 7601-7616, 250 deals each; field-v3 setters 7621-7630, 100 each. No seed was used before. A batch that exits with
  an error is run once more, then dropped and reported.

**Scope.** The 35 hands are the whole group, so deals are resampled and hands are not. The hands were chosen because an earlier run on the same hands
favoured the call; the seeds are new and the hands are not. Violated as ever: A1 and A2 ([[book-assumptions]]).

## Results (all 26 batches; none dropped)

Share of contracts made, every bid 30, 95% bootstrap over deals.

| hands, setters | doubles | two trumps | **doubles − two trumps** | lowest tiles, doubles | lowest tiles, two trumps | deals |
|---|---|---|---|---|---|---|
| **five doubles, book (primary)** | 0.833 | 0.927 | **−0.093 [−0.109, −0.078]** | 0.821 [0.808, 0.834] | 0.449 [0.432, 0.466] | 3,292 |
| five doubles, field-v3 | 0.796 | 0.854 | −0.058 [−0.093, −0.022] | 0.761 [0.731, 0.790] | 0.292 [0.261, 0.324] | 815 |
| four doubles, book | 0.932 | 0.876 | +0.056 [+0.025, +0.086] | 0.847 [0.821, 0.873] | 0.477 [0.441, 0.514] | 708 |
| four doubles, field-v3 | 0.876 | 0.584 | +0.292 [+0.211, +0.373] | 0.773 [0.708, 0.832] | 0.308 [0.243, 0.378] | 185 |

How often five doubles on two trumps, played for 30, take the points of their own price:

| price | book setters | field-v3 setters |
|---|---|---|
| 36 (30 hands) | 0.838 [0.824, 0.851] | 0.763 [0.732, 0.795] |
| 31 (5 hands) | 0.894 [0.866, 0.920] | 0.890 [0.831, 0.941] |

## What changed

- With five doubles, a doubles price of exactly 30 and two trumps to call, the menu calls the two trumps and may bid to their price. The
  other 51,073 hands of four doubles or more call and bid as before, and the Python and the Silas agree on every line.
- **The higher bid was played later the same day** ([[book-two-trumps-at-their-bid-2026-12-27]]): over a standing bid, passing was worth more marks,
  so the menu now stops these hands at 30. (That page also corrected this one's hand counts: 30 at 36 and 5 at 31, not 29 and 6.)
- The edge comes through the book's play. A player who throws his lowest tile should call doubles.

## Links

[[book-authority]] · [[book-assumptions]] · [[book-doubles-two-trumps-2026-12-27]] · [[book-doubles-gate-2026-12-27]]
