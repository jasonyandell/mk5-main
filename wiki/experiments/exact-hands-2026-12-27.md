---
title: "Exact play against seats that read their own hand: Zeb's net, from trick 2"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## Question

[[exact-trick1-2026-12-27]] solved trick 1 for seats that rank tiles by what the table can see. No real
player is like that: a player looks at its own hand. Can the exact player sit down with seats that answer
"what would you do here?" from their own hand, such as Zeb's field net or the book's policies?

**Yes. From trick 2 on it takes seconds to minutes, and one opening lead is solved.** That lead cost about 1.4 CPU-hours, against
minutes for seats that play by the table alone. Comparing leads needs the other six, which are not done.

## The idea: the belief is three lists

A seat's play depends on its own hand and what the table has seen, never on another hidden hand. So a play by one seat
strikes hands from that seat's list and no other's. The exact posterior is always "one hand from each of three lists,
no tile shared", every such deal equally likely. The policy is asked once per hand on a list, not once per
deal: with five tricks to go, 3,003 hands stand for 756,756 deals.

After each play the lists are joined: the mass is the number of disjoint triples, and a hand in no triple is
dropped. For each hand in the shortest list, compare the second list's length with the number of ways to
split the remaining tiles between the other seats. When splits win, pack the pool into consecutive bits
and look up both halves by mask. Otherwise scan the second list and binary-search the third for the
complement. At the opening this takes 3,432 splits per hand instead of 116,280 comparisons. The full
join test counts 399,072,960 deals and keeps every hand in all three lists.

If the policy does not care in what order past tricks were played, histories that reach the same state are solved
once, keyed by the whole state. Zeb's net qualifies: it sees the tiles gone, the open trick, the
suits shown out and the points. A Silas policy may read the order, so it is never merged.

The value is the information-state optimum: a sum over what the viewer cannot tell apart, then a maximum over
its own tiles. Nothing looks inside a deal ([[strategy-fusion-fence]]).

Code: `silas/src/player/hands.rs`. A seat model is a `Reader`; `Models` wraps any deterministic
`SeatModel`, and `scenario/core/src/reader.rs` wraps the net. Driver: `scenario/core/examples/exact_net.rs`.

## Checks (Rust only)

- **Listing every deal** (`silas/tests/common/brute.rs`, shared only with the tests): up to 150 seeded endgames, two to
  four tricks left, against a test policy that reads its own hand, the tiles gone and the voids shown.
  Every value and every mass equal, with and without the memory, on one thread and three.
- **The net itself** (`scenario/core/tests/net_reader.rs`): the same, up to 60 endgames, with a second brute force on the
  planner's own `Rec` and `FieldNet::decide`.
- **Public orders are the special case**: up to eight positions with four to six tricks left give the mask solver's values.
- **The book's policies** (`pounce`, `follow-low`): the values of the older player that lists worlds and carries
  rationals.

## Results: Zeb's net in the other three seats

The seven deals of the trick-1 page, S0 bidding 30. All four seats, S0 included, play the net up to S0's turn, so the
record is one the model makes. The value is the number of deals S0's side wins under its best plan.

| deal | S0's tiles | deals possible, of all the voids allow | best tile | the net's own tile | states | wall |
|---|---|---|---|---|---|---|
| 0 | 6 | 747,904 of 5,717,712 | 5-1, 0.2454 | 5-1 | 16.7 M | 21.5 s |
| 5 | 6 | 409,570 of 1,681,680 | 1-1, 0.9388 | 1-1 | 27.7 M | 38.0 s |
| 39 | 6 | 1,024,191 of 3,699,696 | 2-1, 0.1848 | 1-1, 0.1776 | 51.9 M | 66.1 s |
| 1 | 6 | 12,412,092 of 17,153,136 | 6-3 or 6-5, 1.0000 | 4-0, 0.9920 | 72.0 M | 21.5 s, new code |
| 2 | 6 | 15,328 of 150,612 | already set, 21 points to 0 | | 0 | |
| 15 | 6 | 2,820,972 of 11,435,424 | 0-0, 0.6880 | 0-0 | 471.2 M | 121 s, new code |
| 0 | 5 | 426 of 41,580 | 4-0, 0.6643 | 4-0 | 6.0 k | 5 ms |
| 1 | 5 | 3,472 of 26,460 | all five, 1.0000 | 6-5, 1.0000 | 22 k | 49 ms |
| 2 | 5 | 240 of 6,930 | already set, 27 points to 0 | | 0 | |
| 5 | 5 | 1,290 of 25,872 | 4-3, 0.8558 | 2-0, 0.8310 | 54 k | 64 ms |
| 12 | 5 | 169,716 of 756,756 | 1-1, 0.9730 | 3-0, 0.9625 | 8.3 M | 8.4 s |
| 15 | 5 | 156,861 of 756,756 | 4-0, 0.6691 | 2-1, 0.5794 | 9.1 M | 7.7 s |
| 39 | 5 | 56,246 of 252,252 | 6-2, 0.2089 | 4-4, 0.1983 | 1.8 M | 1.7 s |

Two threads at six tiles, three at five, on a shared machine; wall is descriptive. "New code" rows ran on three or four threads
instead, after the changes under Trick 1. Deal 12 at six
tiles passed 300 s on three threads of a crowded machine. With four tiles left the slowest of the seven took 0.11 s.

- **What the others played says a lot.** In the table, the plays leave between 1% and 72% of the deals the voids allow.
- **The net's tile is not always the best answer to the net.** At these positions it gives up between nothing and nine points
  in a hundred. That is not a rate over deals: they are seven, not a sample. [[net-best-reply-2026-12-27]] draws one.

## Trick 1

Deal 0 (fours trumps), S0 to lead with nothing played: all 399,072,960 deals are possible. **Leading the 6-5 wins 73,015,568 of
them, 0.1830.** The net leads the 6-5 here too. It took 9.6 billion states and 4,940 CPU-seconds
(`cpu-slot`'s count, leaving out runs that hit the time cap), in 128 shares whose masses add up to every deal.

| the others play | the 6-5 on deal 0 wins |
|---|---|
| lowest tile ([[exact-trick1-2026-12-27]]) | 0.2268 |
| **Zeb's field net** | **0.1830** |
| feed partner, win cheap (same page) | 0.1602 |

One lead has no rival yet, so this does not say the 6-5 is best. The shares: `~/code/shared/251108ff056b6ee526778c5e/exact-net-deal0-lead-6-5.txt`.

Three changes made it affordable. No value moved: deal 0 at six tiles gives the same counts before and after.

| deal 0, six tiles | CPU seconds |
|---|---|
| before | 76.9 |
| the net in narrow integers, where its sums are proved to fit | 20.2 |
| the rows of its first layer summed ahead for one contract, dead units skipped | 11 to 15 |
| one deal left: searched directly, without lists | 10.5 |

- **The net was the cost.** About five samples in six fell inside it, one hand asked at a time. Zeb plays from the same
  code, so its own questions to the net are cheaper too, with the same answers. Zeb's clock was not measured.
- **Most states hold one deal** (about 70% on deal 0 at six tiles). The viewer then knows every hand and no choice is hidden from it.
- **A lead is opened once and solved in shares.** The belief splits at the viewer's next turn into parts that share
  nothing. Their wins and masses add, so a long solve is many short runs, each saved. Each thread takes its own share:
  with all threads on one share, late runs held four threads and used one to two cores. Four shares solved both ways gave the same counts.

## What it does not do

- **Rank the opening leads.** One of deal 0's seven is solved. The others run the same way, a share at a time.
- **Policies that mix.** A list holds one play per hand. A mixture needs a weight on each hand; the join would then add
  products. Refused for now, not approximated.
- **Zeb as shipped.** These seats play the field net, which is what Zeb imagines the others play. Zeb itself plans, and is far
  slower to ask.
- The deal prior is uniform and the auction is not read. The value is make-or-set for a bid of 30, not marks.
