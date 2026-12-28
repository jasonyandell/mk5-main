---
title: Thirty without partner help (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Summary

*Winning 42* says Hands 24 and 25 make 30 without partner help. With a partner who truly gives none:

- **Hand 24 holds.** Doubles as trumps make 30 in 0.943 [0.936, 0.950] of deals; registered bar, a lower bound of 0.90. A partner who plays any legal tile leaves it at 0.901
  [0.891, 0.909]. October's 0.855 was the partner's harm.
- **Hand 25 misses its registered bar, and the partner is not why.** It makes 0.793 [0.780, 0.805], the same as with the book's own partner. Sets by anything other than the
  book's named run are 0.042 [0.036, 0.048] of deals, bar 0.02. The run itself comes in 0.166 [0.154, 0.177].
- **Partner help adds little; partner harm costs a lot.** On Hand 24 the book's partner adds 0.004 of a make at 30 and 0.019 at 35. A partner who plays any tile costs 0.047 and 0.145.

Scope: two hands, uniform deals, setters who play the book's rules, no reading of the auction.

## The question

*Winning 42* bids two of its Chapter 9 hands at 30 and says neither needs partner help: Hand 24 with doubles as trumps (p. 79) and Hand 25 with no trumps (p. 81). With help it
would go to 35. [[book-line-play-out-2026-10-22]] tried to test that with a partner barred from playing count. He hoarded it and lost it to the setters, so he did harm (#245).

## A partner who gives no help

A fresh-context reader read Chapter 9 whole, and the pages on bidding and on the partner. Help in the book is a trick the partner wins or count he gives. A bid without help
leaves the partner out of the sum. No page prices count he is forced to lose, and none says how such a partner plays. "Cinch" is a very likely bid, not a certain one: the
certain hand is the lay-down (p. 67). So the partners below are our reading, not the book's words.

A bid is lost by what the setters win. The partner can change that in two ways: he takes a trick a setter was winning, or his count falls on a setter's trick.

- **quiet (primary):** does neither where the rules let him. His count goes only on a trick the bidder is sure to win (p. 37). On lead he keeps his trumps (p. 40).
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

## Results

| hand | partner | makes 30 | makes 35 | tricks he took from a setter, a deal | his count lost, points a deal |
|---|---|---|---|---|---|
| 24 | **quiet** | **0.943 [0.936, 0.950]** | 0.739 [0.725, 0.752] | 0.18 | 0.59 |
| 24 | random | 0.901 [0.891, 0.909] | 0.613 [0.598, 0.628] | 0.16 | 1.55 |
| 24 | book | 0.948 [0.940, 0.954] | 0.758 [0.745, 0.771] | 0.23 | 0.56 |
| 24 | hoard | 0.866 [0.855, 0.876] | 0.559 [0.544, 0.575] | 0.21 | 2.38 |
| 25 | **quiet** | 0.793 [0.780, 0.805] | 0.621 [0.606, 0.636] | 0.15 | 0.00 |
| 25 | random | 0.665 [0.650, 0.680] | 0.522 [0.507, 0.538] | 0.08 | 1.01 |
| 25 | book | 0.794 [0.781, 0.806] | 0.621 [0.606, 0.636] | 0.15 | 0.00 |
| 25 | hoard | 0.600 [0.585, 0.615] | 0.451 [0.436, 0.467] | 0.13 | 2.62 |

On the same deals:

| difference | hand | at 30 | at 35 |
|---|---|---|---|
| book − quiet | 24 | +0.004 [+0.001, +0.008] | +0.019 [+0.010, +0.028] |
| book − random | 24 | +0.047 [+0.039, +0.055] | +0.145 [+0.129, +0.161] |
| book − quiet | 25 | +0.001 [−0.000, +0.001] | +0.001 [−0.000, +0.001] |
| book − random | 25 | +0.129 [+0.117, +0.141] | +0.099 [+0.085, +0.113] |

**Registered readings.**

1. **Hand 24, quiet: hit.** In 145 of its 227 sets (0.036 of deals) the partner took no setter's trick and lost no count. 173 of the 227 lose the 5-1, most of them
   with another off as well, and the count the setters take with them is mostly not the partner's: he lost count in 46.
2. **Hand 25, quiet: miss**, 0.042 [0.036, 0.048] against 0.02.
3. **Help is for the 35.** Hand 24: +0.015 [+0.006, +0.023], a hit, though small. Hand 25: 0, a miss: the book's partner and the quiet one played to the same result in nearly every deal.

## Reading Hand 25's miss

Of 828 sets, 662 are the named run. The other 166, sorted after the read:

- **76: the partner had to win.** In 72 of them he was forced, following suit, to take the bidder's 5-0 at trick six with a higher five; in 4 he took a setter's trick, forced too. His last
  tile then led into the 6-4 a setter had kept, and the bidder's 2-1 fell under it. The partner had no choice.
- **36: a setter wins trick six and his side's 6-4 takes the last trick itself.**
- **54: 15 count lost without the 6-4**, which had gone on a trick of ours (the partner's own in 41). The book's partner has 53 such sets. That is 0.0135 [0.010, 0.018] of deals.

The first two groups are the 6-4 kept late, as p. 82 warns, but winning the trick itself, where the page asks for the other setter to win it. **The registration said "as October did", and
that was wrong:** October's after-the-fact count let the 6-4 win its own trick. Counted October's way, the sets by anything else are the 0.0135, near October's 0.015 on other deals. That is
inside 0.02, but it is not the wording registered here, so the miss stands.

What the page leaves open is how often the 6-4 stays back. It calls the odds low, and our setters keep the 6-4 because p. 82 also tells setters to save their count. That was
October's finding, and it repeats here on fresh deals.

## What is ours, not the book's

- The quiet partner puts count on tricks the bidder is sure to win. The book would call that help. In a sum of what the bidder can lose it changes nothing except that the count
  cannot be lost later. No partner here gives none at all without doing harm. The random one, who does some of both by chance, makes 0.901 on Hand 24, whose lower bound of
  0.891 is just under the bar.
- 0.90 for "cinch" is our number, and so is "from trick five on" for the 6-4 kept late.

Data, under `~/code/shared/`, not on Hugging Face: every play in `cac33928fd35f8399d5858cc/`, the read in `7346b138bae497e09ac87f1f/`, the sorting scripts in
`eb05a76e9a1503011ae5a364/` and `12cce39e8bc18573ed2c58cb/`.
