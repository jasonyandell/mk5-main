---
title: Thirty without partner help (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: active
---

## The question

*Winning 42* bids two of its Chapter 9 hands at 30 and says neither needs partner help: Hand 24 with doubles as trumps (p. 79) and Hand 25 with no trumps (p. 81). With help it
would go to 35. [[book-line-play-out-2026-10-22]] tried to test that with a partner barred from playing count. He hoarded it and lost it to the setters, so he did harm (#245).

## A partner who gives no help

A fresh-context reader read Chapter 9 whole, and the pages on bidding and on the partner. Help in the book is a trick the partner wins or count he gives. A bid without help
leaves the partner out of the sum. No page prices count he is forced to lose, and none says how such a partner plays. "Cinch" is a very likely bid, not a certain one: the
certain hand is the lay-down (p. 67). So the partners below are our reading, not the book's words.

A bid is lost by what the setters win. The partner can change that in two ways: he takes a trick a setter was winning, or his count falls on a setter's trick.

- **quiet (primary):** does neither where the rules let him. His count goes only on a trick the bidder is sure to win (p. 37). On lead he keeps his trumps (p. 39).
- **random:** any legal tile. He knows nothing, and helps or harms by chance.
- **book:** the book's own rules: a partner who helps.
- **hoard:** October's partner.

The rest is October's table: the bidder leads the book's narrated line, he follows by the book's rules, and the setters play the book's rules. The 21 other tiles are dealt
uniformly. The deals are fresh, 4,000 a hand, and each partner meets the same ones. Code: `scenario/no_help.py`.

## Registered before any result

1. **Hand 24, quiet:** makes 30 with a lower bound of at least 0.90, October's bar and our reading of "cinch".
2. **Hand 25, quiet:** set by anything other than the book's named run with an upper bound of at most 0.02. The run is read in the book's words, as October did after the fact: a
   setter plays the 6-4 on one of the bidder's offs from trick five on, and the other setter wins that trick.
3. **Help is for the 35 (secondary), each hand:** book less quiet is larger at 35 points than at 30, interval above zero.

Random and hoard are descriptive. The share of deals set where the partner neither took a setter's trick nor lost count is reported for every partner. If a primary misses, the
sets are read before anything is said: first the partner, then the line, then the setters. A miss is about our reading of "no help" or "cinch" ([[book-authority]]).
