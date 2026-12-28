---
title: "Trick 1 solved exactly, under a declared public order"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-28
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## Question

[[trick1-ladder-2026-10-22]] left the bidder's opening lead 75–295‰ from proved on five of
seven leads, and named the memory for public histories as the wall. Can the lead be solved
outright: every legal tile's exact value, for a fixed model of how the other three play?

**Yes, for models of one kind.** All seven leads are solved, on a laptop CPU.

## The idea: the belief is three masks

A **public order** ranks the tiles using only what the table can see (the trick so far and the
contract). The seat plays its first legal tile in that ranking. The ladder's `Lowest` is one.

When a seat with a public order plays tile *t*, the viewer learns exactly this: the seat held
*t*, and held no legal tile ranked before it (and, if *t* is off suit, nothing in the suit).
Every part of that only crosses a seat off a tile's list of possible holders. So the exact
posterior, whatever has been played, is "every deal that respects one mask of possible tiles per
seat", all equally likely. Its mass is a short closed count. No world is listed.

Three things follow:

- **No 399,072,960-world loop.** The cost is in information states, not worlds.
- **Histories merge.** Between tricks the masks, the viewer's hand, the leader and the points taken
  are the whole state. They pack into 120 bits, so the table's key is the state itself, not a hash
  of it.
- **No bound is needed.** The answer is the information-state optimum: a sum over what cannot be
  told apart, then a maximum over the viewer's tiles. The ladder's clairvoyant upper side is gone.
  The only cut is that a branch cannot win more worlds than it holds.

Code: `silas/src/player/orders.rs`; driver `silas/examples/exact_root.rs`.

## Checks (Rust only)

- **A second construction** (`silas/tests/orders.rs`), written from the rules with nothing shared:
  list every deal, keep those whose seats would have played the record, group by what the viewer
  sees. On 150 seeded endgames (two to four tricks left; six declarations; three orders, alone and
  mixed across seats; both readings of the record) every tile's count and every mass are equal.
- **A third**: the horizon ladder at full horizon gives the same counts wherever its two laws apply.
- **At trick 1**, where nothing else can finish: every value lies inside the interval the Metal
  ladder recorded for that tile in October.
- A table of any size and any number of threads gives the same values.

## Results: the seven leads, every other seat `Lowest`

The ladder's own roots: S0 leads to trick 1 bidding 30, 399,072,960 worlds each. The value is the
share of worlds in which S0's side makes 30 under its best plan. Best first; the counts are exact and
printed here to four places.

| deal | every legal lead, exact | the ladder's pick at its top rung | Walt's recorded lead |
|---|---|---|---|
| 0 (P4) | 6-5 0.2268 · 5-4 0.2147 · 3-2 0.2033 · 5-0 0.1918 · 5-1 0.1893 · 2-1 0.1845 · 4-0 0.1637 | 6-5 | 4-0 |
| 1 (P6) | 2-2 1.0000 · 3-3 1.0000 · 5-5 1.0000 · 6-5 1.0000 · 6-6 1.0000 · 4-0 0.9902 · 6-3 0.9639 | 2-2 | 6-5 |
| 2 (P5) | 6-4 0.5005 · 3-3 0.5004 · 6-6 0.4933 · 5-3 0.4427 · 5-1 0.4161 · 2-0 0.3889 · 3-0 0.3570 | 6-4 | 6-4 |
| 5 (P2) | 6-4 0.9005 · 4-3 0.8930 · 4-2 0.8893 · 1-1 0.8886 · 2-2 0.8842 · 2-0 0.8810 · 3-2 0.8125 | 6-4 | 2-2 |
| 12 (P3) | 1-1 0.9582 · 3-3 0.9569 · 4-3 0.9569 · 6-6 0.9417 · 3-0 0.9412 · 4-4 0.9382 · 6-4 0.9208 | 4-3 | 3-0 |
| 15 (P0) | 0-0 0.8897 · 6-0 0.8897 · 5-3 0.8648 · 5-1 0.8374 · 2-1 0.8364 · 4-0 0.7808 · 2-0 0.7425 | 6-0 | 0-0 |
| 39 (P1) | 1-0 0.7864 · 2-1 0.7864 · 1-1 0.7841 · 6-2 0.7801 · 4-4 0.7233 · 4-2 0.7187 · 6-4 0.6799 | 2-1 | 1-0 |

- **The ladder's intervals hold.** All 49 values lie inside the k = 2 interval recorded for that tile.
- **One provisional pick was wrong.** On deal 12 the ladder's 4-3 is third. The best lead is 1-1, the
  law's own tile, by 553,015 worlds (1.4‰).
- **Half the ladder's apparent gains were not there.** It credited its pick with a better *guarantee*
  than the law's own tile by 10‰ or more on six leads. The exact gain is 42.2‰, 111.6‰ and 11.9‰
  on deals 0, 2 and 5, and zero on the other four, where the law's own tile is a best lead.
- **Exact ties are common:** five leads win every world on deal 1; 0-0 and 6-0 tie on deal 15, 1-0
  and 2-1 on deal 39.
- **Where the ladder's gap was wide, its lower side was the looser one** (#252). At k = 2, averaged over
  a lead's seven tiles, in ‰ of worlds:

  | deal | lower bound below exact | upper bound above exact |
  |---|---|---|
  | 0 | 31.7 | 40.5 |
  | 1 | 2.0 | 1.4 |
  | 2 | 52.2 | 57.8 |
  | 5 | 59.2 | 46.1 |
  | 12 | 75.2 | 45.1 |
  | 15 | 123.9 | 66.8 |
  | 39 | 195.9 | 114.5 |

## Results: change the model, and the lead changes

The point of the exact player is to vary the model of the others. `Table` is a second model: feed
partner when partner is winning, else win as cheaply as possible, else throw the least away. It is our own
invention, not a fit to anybody's play. The same deals, exact:

| deal | every legal lead, exact | Walt's recorded lead |
|---|---|---|
| 0 (P4) | 4-0 0.1700 · 6-5 0.1602 · 2-1 0.1431 · 3-2 0.1428 · 5-4 0.1424 · 5-1 0.1401 · 5-0 0.1364 | 4-0 |
| 1 (P6) | 6-5 0.9481 · 6-6 0.9481 · 2-2 0.9349 · 3-3 0.9347 · 4-0 0.9116 · 5-5 0.8383 · 6-3 0.6638 | 6-5 |
| 2 (P5) | 6-4 0.3114 · 5-1 0.2760 · 5-3 0.2721 · 3-3 0.2678 · 6-6 0.2560 · 2-0 0.2316 · 3-0 0.2187 | 6-4 |
| 5 (P2) | 2-2 0.7436 · 2-0 0.7343 · 1-1 0.7281 · 4-2 0.7254 · 4-3 0.6644 · 6-4 0.6591 · 3-2 0.5726 | 2-2 |
| 12 (P3) | 3-3 0.8726 · 1-1 0.8713 · 6-6 0.8658 · 3-0 0.8646 · 4-4 0.8556 · 4-3 0.8531 · 6-4 0.6612 | 3-0 |
| 15 (P0) | 0-0 0.8168 · 6-0 0.8168 · 5-3 0.7665 · 5-1 0.7428 · 2-1 0.6997 · 2-0 0.5590 · 4-0 0.4910 | 0-0 |
| 39 (P1) | 1-0 0.7198 · 2-1 0.7198 · 4-4 0.6994 · 1-1 0.6965 · 6-2 0.6837 · 4-2 0.6789 · 6-4 0.4626 | 1-0 |

- **The best lead moves on three of the seven.** The best lead against `Lowest`, played against `Table` instead:

  | deal | best against `Lowest` | best against `Table` | the first gives up, against `Table` |
  |---|---|---|---|
  | 0 | 6-5 | 4-0, the *worst* of seven against `Lowest` | 1.0 point in a hundred |
  | 1 | five leads, all certain | 6-5 or 6-6, two of those five; no lead is certain | none, if it is one of the two |
  | 2 | 6-4 | 6-4 | none |
  | 5 | 6-4 | 2-2, fifth against `Lowest` | 8.5, 33,739,463 deals |
  | 12 | 1-1 | 3-3 | 0.1, 515,072 deals |
  | 15 | 0-0 or 6-0 | 0-0 or 6-0 | none |
  | 39 | 1-0 or 2-1 | 1-0 or 2-1 | none |

- **The contract is harder** against seats that help each other, on all seven, although the bidder's partner helps too: 0.2268 falls to 0.1700 on
  deal 0, 0.5005 to 0.3114 on deal 2, 0.9005 to 0.7436 on deal 5.
- **The leads spread apart.** Between best and worst on deal 15 there are 14.7 points against `Lowest` and 32.6 against `Table`; on deal 12, 3.7 and 21.1.
- **Walt's recorded lead is a best lead on six of the seven** against `Table` (tied on deals 1, 15 and 39). On deal 12 its 3-0 is
  fourth and gives up 0.8 points. Against `Lowest` it is a best lead on four of the seven. Seven deals are an observation, not a rate; the drawn sample is [[lead-sample-2026-12-27]].

## Following the recorded lead (2026-12-28)

Each follower knows its own hand and the plays before its turn. `Root::FiberUniform` gives equal
weight to every deal consistent with those tiles and voids. The order governs future plays only.
This matters even on deal 2: the recorded prefix can contradict the declared order.

The denominator is the number of such worlds. Each cell gives every optimal tile and the exact
number of worlds won by **the viewer's side**. Seats 1 and 3 aim to set the contract, seat 2 to make it.
The three seats condition on different hands, so their fractions need not agree.

| Deal | Seat | Worlds | Lowest | Table |
|---|---|---:|---|---|
| 0 | 1 | 133,024,320 | 4-4 (106,591,025) | 4-4 (86,229,161) |
| 0 | 2 | 46,558,512 | 4-2, 4-3 (34,131,246) | 4-2, 4-3 (27,282,365) |
| 0 | 3 | 17,153,136 | 6-4 (16,084,382) | 6-4 (15,042,534) |
| 1 | 1 | 133,024,320 | 6-0 (96,259,192) | 6-0 (69,182,074) |
| 1 | 2 | 46,558,512 | 6-1 (31,928,024) | 6-1 (18,702,651) |
| 1 | 3 | 17,153,136 | 6-2 (11,860,347) | 6-2 (8,887,323) |
| 2 | 1 | 133,024,320 | 5-4, 5-5 (133,024,320) | 5-5 (133,024,320) |
| 2 | 2 | 13,741,728 | 6-0, 6-3 (0) | 6-0, 6-3 (0) |
| 2 | 3 | 7,399,392 | 6-1, 6-2 (7,399,392) | 6-1, 6-2 (7,399,392) |
| 5 | 1 | 133,024,320 | 6-0 (98,991,080) | 6-3 (90,405,887) |
| 5 | 2 | 13,741,728 | 2-1 (9,899,299) | 2-1 (9,364,919) |
| 5 | 3 | 1,585,584 | 3-0 (686,861) | 3-0 (521,700) |
| 12 | 1 | 133,024,320 | 3-1 (78,752,356) | 3-1 (72,698,756) |
| 12 | 2 | 46,558,512 | 5-3 (18,924,463) | 5-3 (12,492,898) |
| 12 | 3 | 17,153,136 | 6-3 (15,656,941) | 6-3 (14,426,628) |
| 15 | 1 | 133,024,320 | 3-0 (98,792,420) | 3-0 (87,077,489) |
| 15 | 2 | 46,558,512 | 5-0 (39,198,394) | 1-0 (29,947,187) |
| 15 | 3 | 17,153,136 | 5-2 (12,804,231) | 5-2 (9,495,774) |
| 39 | 1 | 133,024,320 | 5-4 (79,296,899) | 6-3 (74,077,384) |
| 39 | 2 | 5,153,148 | 5-1 (3,250,662) | 5-1 (2,529,718) |
| 39 | 3 | 7,399,392 | 6-1 (7,389,786) | 6-1 (7,280,584) |

**Three choices switch outright.** Deal 5 seat 1 changes from 6-0 to 6-3, deal 15 seat 2 from 5-0 to
1-0, and deal 39 seat 1 from 5-4 to 6-3. On deal 2, seat 1 can set in every world with 5-4 or 5-5
against Lowest. Only 5-5 keeps the guarantee against Table. Deal 0 seat 2's 4-2 and 4-3 tie exactly
under both orders.

**Ladder check.** [[trick1-ladder-2026-10-22]] used `Lowest`. Its 190 printed tile intervals include
the same seven tiles twice (deal 5, seat 1, k = 2 in both logs). For each four-place endpoint we
allowed half a unit in the last place, then rounded inward to whole worlds. We also checked the
39 whole-tile integer intervals from the Metal gathers directly. All 222 checks passed with matching masses. Deal 39 seat 1 had no rung.
`Table` changes the continuation policy, so the ladder gives no bound on its values.

**Replay.** Unzip `hands.npy`, `decl.npy`, `plays.npy` from `pour_make_s1001_n512_d5000/pour.npz`.
Use the release example `exact_root DIR --viewer V --deals D --order lowest --threads 1 --table 25`
with `--within rounded.txt,follow-k2-triples.txt,follow-k3-triples.txt`, then repeat with
`--order table` and omit the bounds (seat 1 used three threads and `--table 26` for Table). Raw counts for every action and the check inputs are in
`~/code/shared/948c239d193b040f1205f676dd9abd03fdb7673a87755b0fc5ba9d6968b67ad4/follow-0313`.

## Cost

One opening lead takes 0.4 to 5 billion information states, about one to nine CPU-minutes, with a table of 2²⁷
states (3.2 GB). A whole root solved in one run shares its table between leads: deal 1 took
1.0 billion states and 114 CPU-seconds, deal 0 3.9 billion and 407, deal 5 7.4 billion and 813. The
ladder spent 0.6–2.8 × 10¹² plays a root on Metal to reach k = 2 of 6.

**A long lead can be solved in shares** (`Solver::solve_share`, `exact_root --root 6-4 --share 0/36`). The
other seats' replies in trick 1 cut the belief into parts, and a share is every n-th part. Its value and its
worlds are exact, and the shares add up to the lead, so the check is that the worlds sum to 399,072,960.

**The table hardly matters.** One share of deal 0's 4-0 under `Table` (a sixth of the lead, 12,578,199 of 64,648,222
worlds won each time):

| table | memory | states entered |
|---|---|---|
| 2²⁶, four threads | 1.6 GB | 152 million |
| 2²², one thread | 100 MB | 161 million |
| 2¹⁸, one thread | 6 MB | 185 million |

So many single-thread shares can run side by side where one large table would not fit.

**About half the CPU, the same counts.** One small share under `Table`, in billions of processor cycles. The two columns were timed
at different loads, so compare within a column:

| | deal 5, 4-3, first timing | the same share, later |
|---|---|---|
| as first built | 3.30 | |
| the last trick counted directly | 2.67 | |
| and no scratch space zeroed at each state | 2.18 | 2.77 |
| and one deal left played out directly | | 2.15 |

- **The last trick needs no search.** If the contract is still open, every point left lies in that trick, so whoever takes it
  has its way. The value is a count over at most six deals.
- **Half the states hold one deal** (50% to 56% on three small shares). Every hand is then known, the others' plays are forced, and only the viewer
  chooses. Playing that out directly saved 23%, 17% and 18% more on deals 5, 12 and 39.
- The new code gave the old counts on 14 small shares across the four deals, and on full-size ones. States entered now count the last trick,
  and all the play after one deal is left, as one state each, so they are fewer than in the numbers above.
- **A better first try, about a quarter off.** The viewer's node now tries first a tile that takes the trick or feeds a partner who holds it, and
  before that the tile last found best at a like turn. Shares of deals 5 and 12 took 26% to 28% fewer cycles, with the same counts. The search order changes no value.
- **Tried and dropped: listing the last few deals.** Most states hold fewer than eight deals. Playing those out as a list
  of deals instead of masks gave the same counts and saved at most 5%, since the masks are what lets histories meet.
- **Tried and dropped: scores that need the same.** Raising the points still needed to the next reachable total merges some scores. It saved 2% to 3% of the states.
- **Tried and dropped: relabelling.** Two states whose tiles stand in the same relations (who follows what, trick ranks, points,
  doubles, tile order) have the same value, so they could share an entry. On three small shares that merges only 2%, 8% and 15% of
  the stored states with two tricks left, and fewer with more left. It would not pay for the longer key.

## What it does not do

- **A public order is not a player.** It cannot say "lead your longest suit", because that depends
  on the seat's own hand. Zeb's field net and most of the book's leads are policies of that kind. For
  them the posterior is still three separate sets of hands with no tile shared, but each set is a list
  rather than a mask. [[exact-hands-2026-12-27]] plays them that way, from trick 2.
- One order per seat, known to the viewer. A mixture of orders is a sum of such beliefs, one per
  combination, so the state grows with the number still possible.
- The value is make-or-set for a bid of 30, not marks. The deal prior is uniform and the auction is
  not read.
- Seven deals, the first of each pip declaration in one pour. They are not a sample, and nothing
  here is a rate over deals. How often the best lead changes with the model needs a drawn sample.
- A `Lowest` seat still never makes the recorded lead, so the follow roots read the record through its
  voids alone, as the ladder did.

Wall times are from a shared, busy machine and are descriptive.
