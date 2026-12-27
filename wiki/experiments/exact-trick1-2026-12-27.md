---
title: "Trick 1 solved exactly, under a declared public order"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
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

@@RESULTS@@

## What it does not do

- **A public order is not a player.** It cannot say "lead your longest suit", because that depends
  on the seat's own hand. Zeb's field net and most of the book's leads are policies of that kind. For
  them the posterior is still three separate sets of hands with no tile shared, but each set is a list
  rather than a mask. That is the next step, with #251's policies as the seat models.
- One order per seat, known to the viewer. A mixture of orders is a sum of such beliefs, one per
  combination, so the state grows with the number still possible.
- The value is make-or-set for a bid of 30, not marks. The deal prior is uniform and the auction is
  not read.
- Seven deals, the first of each pip declaration in one pour. They are not a sample, and nothing
  here is a rate over deals. How often the best lead changes with the model needs a drawn sample.
- A `Lowest` seat still never makes the recorded lead, so the follow roots read the record through its
  voids alone, as the ladder did.

Wall times are from a shared, busy machine and are descriptive.
