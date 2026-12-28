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

### Seats that waver between near ties (2026-12-28)

Seats that play any legal tile are nobody's play. A more useful model is Zeb's net when it cannot quite decide: each other seat plays any tile
the net scores within a margin of its best, all alike (`NetMixer`, `scenario/core/src/reader.rs`; `exact_net --margin M`). The margin says how
narrow the wavering is. On the net's own play of 5,000 deals, the three other seats (62,011 choices between two or more legal tiles):

| margin | choices that waver | tiles a choice allows |
|---|---|---|
| 2^17 | 0.140 | 1.16 |
| 2^18 | 0.246 | 1.30 |
| 2^20 | 0.519 | 1.78 |
| 2^22, which Zeb reads the other seats by | 0.769 | 2.43 |

So 2^17 and 2^18 are near ties. 2^20 and up is not narrow at all.

The deals and positions are those of the table above: S0 bids 30, and the record is the net's own play. One thread, CPU seconds, best tile and its value.

| tricks to go | deal | net alone | wavering, 2^17 | CPU | 2^18 | CPU | 2^20 | CPU |
|---|---|---|---|---|---|---|---|---|
| 5 | 0 | 4-0, 0.6643 | 4-0, 0.6430 | under 0.1 | 4-0, 0.6230 | 0.1 | 4-0, 0.4345 | 0.2 |
| 5 | 1 | all, 1 | all, 1 | 0.1 | all, 1 | 0.2 | all, 1 | 1.4 |
| 5 | 5 | 4-3, 0.8558 | 4-3, 0.8472 | 0.3 | 4-3, 0.8499 | 0.9 | 4-3, 0.9049 | 53 |
| 5 | 12 | 1-1, 0.9730 | 1-1, 0.9723 | 12.5 | 1-1, 0.9698 | 34 | past 280 s | |
| 5 | 15 | 4-0, 0.6691 | 4-0, 0.6621 | 18.5 | 4-0, 0.6510 | 51 | past 280 s | |
| 5 | 39 | 6-2, 0.2089 | 6-2, 0.1929 | 3.9 | 6-2, 0.1800 | 10.6 | 6-2, 0.1514 | 185 |
| 6 | 0 | 5-1, 0.2454 | 5-1, 0.2346 | 51 | 5-1, 0.2242 | 157, in 12 shares | | |
| 6 | 5 | 1-1, 0.9388 | 1-1, 0.9319 | 202 | | | | |
| 6 | 39 | 2-1, 0.1848 | 2-1, 0.1842 | 171 | | | | |

- **Near ties are solved with five tricks to go in seconds, and with six in minutes.** Every deal of the six tried at five; at six, deals 0, 5 and 39
  whole. Deals 1, 12 and 15 passed 280 s on one thread; shares would carry them further. One opening lead is solved below.
- **On these deals wavering changes the value and not the best tile.** That is six deals, not a rate. With four to go it can: deal 39's best
  goes from the 6-2 (0.1412 against the net alone) to the 4-2 (0.1603) at 2^22, where most choices waver.

- **The last two choices now serve seats that read the table.** The net looks at the voids and the points, so the voids stay in every key, an
  answer is good only at its own table, and a deal's outcome is worked out when some belief first holds that deal. Seats that read the *order* of
  past play (a Silas policy, today) still go on lists to the end.
- **That made it cheaper, not cheap.** Old code and new give the same counts: with four tricks to go at 2^22, 1.1, 2.2 and 3.5 times fewer
  instructions on deals 5, 39 and 12; with five to go at 2^20, 1.3 and 1.4 times fewer on deals 0 and 5. What sets the reach is how often the seats waver.
- **The net is most of what is left.** On deal 5 at 2^20, 61% of the hands it is asked about late were asked before at the same table; on two
  smaller solves, 21% and 30%. Remembering them was not built: the net is under half the time.
- **Checks:** at up to 30 seeded endgames for each of the margins 2^22 and 2^24, two to four tricks left, every value equals listing every deal by its weight
  (`scenario/core/tests/net_reader.rs`). At margin 0 the shares are the plain net's. A made-up seat whose play turns on everything the
  table shows gives what the lists give (`silas/tests/mixed.rs`); dropping the voids from the keys, or keeping an answer for the next table, turns that test red.

## What it does not do

- **Say how often the lead changes.** One deal's leads are ranked. A rate needs a drawn sample, and each deal costs several core-hours.
- **Let seats play any legal tile from trick 1.** The counts fit in 128 bits, but five tricks to go already take up to hours of one core, and six
  were not tried. Seats that waver between near ties do reach trick 1: one lead, below.
- **Zeb as shipped.** These seats play the field net, which is what Zeb imagines the others play. Zeb itself plans, and is far
  slower to ask.
- The deal prior is uniform and the auction is not read. The value is make-or-set for a bid of 30, not marks.

## One opening lead against near ties (rosters 0364, 0378, 0386)

Deal 0, fours, S0 bidding 30 and leading the net's 6-5, against three seats that play any tile the net scores within 2^17 of its best.
All 128 shares are solved. The value is exact:

| other three seats | value of leading the 6-5 | |
|---|---|---|
| the net alone | 73,015,568 / 399,072,960 | 0.18296 |
| wavering, 2^17 | 13,012,601,007,716,743 / 71,497,528,403,558,400 | 0.18200 |

- **Wavering costs this lead 0.00096, about a tenth of a point in a hundred.** S0 plays its best answer to each model after the lead.
- The follow-up below solves the 5-4 at the same margin.

**Rows:** `~/code/shared/455fc05f75d6b92892cfba19/sol386shares`. Each gives index, wins, **full root mass**, states and seconds. Sum the wins and divide once by
4119031868480540293201920000000000. The partition is by reply branches, so a share's wins divided by the root mass give only its contribution.

**Command:** the shipped `margin_d250k_h128x64.fnet` and the make pour of [[exact-trick1-2026-12-27]], through `scripts/cpu-slot`:
`exact_net NET POUR --deals 0 --tiles 7 --margin 131072 --lead 6-5 --shares 128 --threads N --seconds S --out FILE`. It skips the shares FILE already holds.

**Checks**
- All 128 indices occur once, every row has five fields, and every root mass is the same: the deals possible times 217,728,000^3, the draws of three seats.
- The 81 rows saved by the first two runs are unchanged in the final file.
- Share 2, solved again by the last build, gave the same wins and mass. It visited 42,883,507 states against 45,870,812, so states depend on the memory
  allowed (`--room`) and wins do not.
- At five tiles on deal 0 the 4-0's three shares in reverse order summed to 6,462,893,629,440 wins of 10,050,822,144,000, exactly the whole solve.

**Running a long one:** `--seconds` stops new starts and lets running shares finish, so leave the slowest share's time before the `cpu-slot` timeout.
On a busy machine, run one-thread jobs of one share each: a six-thread job waited behind a queue of them. Give each job its own `--out` file,
filled beforehand with the other 127 indices, and its part of the room (`--room 83333333` for one of six).

## The 5-4 keeps its lead over the 6-5 (2026-12-28, roster 0397)

On deal 0, fours, bid 30, the **5-4** makes **13315718212156903/64997753094144000 = 0.20486428** against the same three wavering seats.
Subtracting the 6-5 above gives **961581779797559/42057369649152000**, or 2.286 percentage points.
The gap against the deterministic net was about 2.22 points. The other five leads remain unsolved at this margin.

Repeat the command above with `--lead 5-4`, one thread per share as described above.
In `~/code/shared/c3aad496ad39c92ba02156e6/shares54` all 128 five-field rows have distinct indices covering 0 through 127
and the same full root mass 4119031868480540293201920000000000. Sum column two and divide once by that mass.

## The 4-0 falls between 5-4 and 6-5 (2026-12-28, roster 0430)

On deal 0, fours, bid 30, the **4-0** makes **147615586229059/763862482944000 = 0.19324890** at margin 131072.
The 5-4 beats it by **8304711623326709/714975284035584000**, or 1.16154 percentage points.
Four opening leads remain unsolved at this margin.

Repeat the same one-thread procedure with `--lead 4-0`. In `~/code/shared/accc62169b48ce55c0d0d7fa/shares40`,
each index 0 through 127 occurs once, with five fields and root mass 4119031868480540293201920000000000.
The winning masses sum to 795998386540090247351685120000000. Replaying share 0 reproduced its index, winning mass,
root mass and state count exactly.

## The 2-1 trails the 5-4 by 4.15 percentage points (2026-12-28, roster 0437)

On deal 0, fours, bid 30, the **2-1** makes **6490687650222251/39720849113088000 = 0.16340758** at margin 131072.
The 5-4 beats it by **5928104525945083/142995056807116800**, or 4.14567 percentage points.
The remaining leads are 3-2, 5-0 and 5-1.

Repeat the one-thread procedure with `--lead 2-1 --room 83333333`. In `~/code/shared/0a6a5d655366b3786e5ff2f1/shares21`,
all 128 rows have five fields, indices 0 through 127 once each and root mass 4119031868480540293201920000000000.
The winning masses sum to 673081011020211091760931840000000. Share 0 replayed with the same index, wins, mass
and 9,861,236 states.
