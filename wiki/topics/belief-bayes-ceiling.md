---
title: Belief from the rules alone (the old "Bayes ceiling")
kind: topic
first_seen: 2026-04-22
last_updated: 2026-12-26
status: complete
---

## The finding

A player who reads only the rules names the holder of a hidden domino about 40% of the time. The rules say who is
void in what and how many dominoes each seat still holds, and every deal that fits is equally likely. That is a line,
and it is not a ceiling: **a reader of the plays names 44.5% where the rules name 40.8%, +3.6 points [+2.9, +4.4]**
over 200 fresh deals ([[gus-clean-deck-2026-12-26]]).

The slug is April's, when the line was taken for the most any belief could score, because "the oracle's worlds ARE the
posterior" (548d32a). They are the posterior of a player who saw the voids and not the choices: the sampler draws
uniformly over the deals the rules allow. The true posterior weighs each deal by how likely the table was to play it
that way ([[belief-policy-value-algebra]]).

| reader | deck | names the holder |
|---|---|---:|
| chance | any | 33.3% |
| the rules | April's 20 games, 18% of stored worlds invalid | 39.184% |
| the rules | the same 20 deals, clean ([[otis-phase-r]] R2) | 40.119% |
| the rules | 200 fresh deals | 40.816% [40.3, 41.3] |
| Gus v3's belief head | 200 fresh deals | 38.684% [38.1, 39.3] |
| the plays, through Gus v3's policy | 200 fresh deals | **44.452%** [43.7, 45.3] |

`gus/eval/clean_deck.py` measures all of these on any joint-world deck. `gus/eval/belief_ceiling.py` prints the
rules-only line for each decision of a hand.

## Reading it

- **Below the line, a head is not yet reading the rules.** All thirteen of April's adapters are below it on fresh
  deals, v3 by 2.1 points. On April's own 20 games v3 named exactly as many dominoes as the line does: a
  coincidence, and it looked like a limit.
- **Above it, a head is reading plays.** That takes a good model of how this table plays. With a poor one the gain is
  zero.
- **The news grows with the hand**: 0.6 points in trick 1, 5.3 in trick 4, 12.8 in trick 7.
- **Every deck has its own line.** Compare a head with the line of the deck it was scored on.

## What it is worth

Naming dominoes is not marks. Zeb, reading plays through a softened model of the table, gained +0.37 marks a game
[+0.24, +0.51] ([[reads-plays-soft-2026-10-14]]). In the oracle era's arena, belief-weighted play was a null (#25), in
a room [[champion-design-review]] calls information-blind.

Two separate obstacles sit downstream. The [[belief-propagation-gap]] is a head that ignores the belief it is given.
[[belief-co-train]] is a belief made sharper in shape without the play improving.

## Links

[[gus-clean-deck-2026-12-26]] · [[belief-policy-value-algebra]] · [[convention-aware-blueprint-search]] ·
[[belief-propagation-gap]] · [[belief-co-train]] · [[lamir1-ceiling]] · [[otis-phase-r]] · [[gus]] · [[jud]]
