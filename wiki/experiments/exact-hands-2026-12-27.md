---
title: "Exact play against seats that read their own hand: Zeb's net, from trick 2"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-28
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## Question

[[exact-trick1-2026-12-27]] solved trick 1 for seats that rank tiles by what the table can see. No real
player is like that: a player looks at its own hand. Can the exact player sit down with seats that answer
"what would you do here?" from their own hand, such as Zeb's field net or the book's policies?

**Yes. From trick 2 on it takes seconds to minutes, and all seven opening leads of one deal are solved.** A lead costs about half an hour
to two hours of one core, against minutes for seats that play by the table alone.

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
- **The book's policies**, one tile a hand (`pounce`, `follow-low`): the values of the older player that lists worlds and carries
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

Deal 0 (fours trumps), S0 to lead with nothing played: all 399,072,960 deals are possible. Every legal lead, exact, against three seats that
play the net:

| lead | deals won | share | against lowest tile | against feed partner, win cheap |
|---|---|---|---|---|
| **5-4** | 81,884,787 | **0.2052** | 0.2147 | 0.1424 |
| 4-0 | 77,355,194 | 0.1938 | 0.1637 | **0.1700** |
| 6-5 | 73,015,568 | 0.1830 | **0.2268** | 0.1602 |
| 2-1 | 65,448,539 | 0.1640 | 0.1845 | 0.1431 |
| 3-2 | 65,390,464 | 0.1639 | 0.2033 | 0.1428 |
| 5-0 | 62,010,231 | 0.1554 | 0.1918 | 0.1364 |
| 5-1 | 52,562,647 | 0.1317 | 0.1893 | 0.1401 |

The last two columns are from [[exact-trick1-2026-12-27]]; bold is the best in each column.

- **Three models of the others, three best leads.** One hand, one contract: 5-4 against the net, 6-5 against lowest tile, 4-0 against
  seats that feed partner.
- **The net does not lead its own best answer.** It leads the 6-5, third of seven, and gives up 8,869,219 deals, 2.2 points in a hundred.
- **Not knowing which model is right, the 6-5 risks least here:** at worst it gives up 2.2 points, the 5-4 2.8 and the 4-0 6.3.
- One deal shows that the best lead can move with the model. It does not say how often.

The masses of each lead's shares add up to every deal. The 6-5 took 9.6 billion states and 4,940 CPU-seconds (`cpu-slot`'s count, leaving
out runs that hit the time cap). The other six took 2.6 to 5.6 billion states and 1,700 to 7,100 thread-seconds each, on a busy machine.
Every share of every lead: `~/code/shared/83cc87ca45833852d652a8f1/exact-net-deal0-all-leads.txt`.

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

## Seats that mix

A seat may also play one of several tiles from the same hand, each with a known chance: any legal tile alike, or a book policy that
permits two. `silas/src/player/mixed.rs` (a `Mixer`; `Mixed` wraps seat models) solves that exactly too. Each hand on a list carries a
weight, the chance the seat would have played its part of the record from it, and a deal weighs the product of its three.

**Every count is whole.** A seat holding `k` tiles splits its play into a fixed number of equal draws, and a state is counted in deals
times all the draws still to come. Then the states after a play add up to the state before, nothing in the solve is larger than the root's
count, and one check at the start rules out overflow. Letting the number of draws depend on `k` (420 at seven tiles, then 60, 60, 12, 6, 2, 1)
makes equal chances fit in 128 bits even from trick 1.

- **Checked against the older player** that lists worlds and carries rationals: equal at every position tried with three or fewer tricks to go,
  for seats that mix differently, for both readings of the record, and for `pounce` permitting several tiles. Where no seat mixes, it
  gives the plain lists' counts with four tricks to go.
- **It is far dearer than one tile a hand.** Every tile a seat might play is now a branch, and weighted beliefs almost never meet between
  early tricks. As first built, three seats that play any legal tile alike took 16 s of one core on one seeded deal with four tricks to
  go; the net at four took at most 0.11 s. Driver: `silas/examples/exact_mixed.rs`.

### Five tricks to go (2026-12-28)

It now solves with five tricks to go. An easy deal takes seconds of one core, a hard one hours. Two things made that possible, and neither
moves a count (`silas/src/player/last.rs`):

- **Past the viewer's last choice, a deal's outcome does not depend on the belief.** With one tile left the viewer decides nothing, so what each deal
  comes to, in draws won, is worked out once for the table and serves every history that arrives there. The last choice is then the larger
  of two weighted sums. One choice earlier at most 1,680 deals are left, and carrying the deals costs less than keeping lists and joining them.
- **Beliefs do meet late.** When another seat leads with two tiles in each hand, weights in proportion are solved once. On seed 3
  below this cut the states entered from 5.7 million to 1.4 million.

Seats that play any legal tile alike, fours trumps unless it says otherwise, S0 bidding 30, the driver's seeded deals:

| tricks to go | seed | deals the voids allow | before | now |
|---|---|---|---|---|
| 4 | 2 | 7,350 | 6.6 CPU-s | 2.0 CPU-s |
| 4 | 3 | 23,100 | 15.8 CPU-s | 2.7 CPU-s |
| 4 | 3, seats leaning to their lowest tile | 23,100 | 69.7 s wall | 4.1 s wall |
| 5 | 2 | 7,350 | 10.8 CPU-s | 2.9 CPU-s |
| 5 | 1 | 83,160 | not timed | 35 CPU-s |
| 5 | 2, no trumps | 252,252 | past 240 s | 192 CPU-s |
| 5 | 4 | 41,580 | not timed | 153 CPU-s, in 5 shares |
| 5 | 5 | 72,072 | not timed | 2,816 CPU-s, in 12 shares |
| 5 | 6 | 59,976 | not timed | not finished: 8 of 60 shares took 1,240 CPU-s |
| 5 | 3 | 756,756 | not timed | not run whole: three shares of 1,000 took 5 to 11 CPU-s each |

- **The number of deals does not say what a position costs.** Deal 6 has fewer possible deals than deals 1 and 5 and is the dearer.
- **A finished answer:** on deal 5 the best tile is the 3-0, winning 0.1597; the worst, the 2-2, wins 0.1409. On deal 4 it is
  the 5-0 with 0.4861, the 4-0 last with 0.3331.
- **A long solve goes in shares** (`Solver::solve_share`; the driver's last argument, `K/N`). Their wins add up. Use many small ones: a large share fills
  its memory and slows down.
- **Six tricks were not tried.** From four to five the cost of seed 2, nearly settled, rose by half; seed 3's, going by its sampled shares, rose
  by thousands. Seats that play any legal tile are the widest case, though: a player that wavers between two tiles branches far less, and that is
  the more useful model.
- **Checks:** at seeded positions with two to four tricks to go, deal by deal gives the counts the lists give, for even and leaning seats, whole and in shares; the old
  player that carries rationals agrees at three or fewer. At five tricks the old code and the new agree on every tile of seed 2; on four
  other deals the old code passed a 240 s cap, so there is nothing to compare.

## What it does not do

- **Say how often the lead changes.** One deal's leads are ranked. A rate needs a drawn sample, and each deal costs several core-hours.
- **Mix from trick 1.** The counts fit in 128 bits, but five tricks to go already take up to hours of one core, and six were not tried.
- **Zeb as shipped.** These seats play the field net, which is what Zeb imagines the others play. Zeb itself plans, and is far
  slower to ask.
- The deal prior is uniform and the auction is not read. The value is make-or-set for a bid of 30, not marks.
