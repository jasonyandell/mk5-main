---
title: "Is the net's own tile the best answer to the net? Trick 3, exact"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: running
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## The question

[[exact-hands-2026-12-27]] solved a few positions exactly with Zeb's field net in the other three seats. The net's own tile was sometimes
not the best one. Those deals were picked, not drawn, so they give no rate. This page draws a sample.

## Registration (committed before any of these deals was solved)

- **Deals.** `pour_make_s1001_n512_d5000`, deals 1000 to 1299, those with a pip suit for trumps, with the pour's own declaration. S0 bids 30. All
  four seats play the net (`zeb/net/margin_d250k_h128x64.fnet`) until S0 is to play with five tiles left. One position a deal.
- **Value.** S0's tile is worth the deals its side wins under S0's best plan, the other three playing the net, over the deals
  that fit the plays. Exact: `exact_net --tiles 5 --budget 100000000 --tally`, at this commit.
- **Live positions.** Those where the legal tiles are not all worth the same. The rest are counted and left out.
- **Primary:** the share of live positions where the net's tile is a best one, with its 95% interval over deals.
- **Chance baseline:** a legal tile picked at random, on the same positions.
- **Second read:** what the net's tile gives up, best value less its own, on live positions: mean, median and worst.
- A position over the budget is reported as unsolved, never replaced.

**Scope.** The field net, not Zeb: Zeb plans, and uses this net for the others. The best plan knows exactly how the other seats play, so
a gap is what a perfect reader of the net gains, not a mistake against real players. Make or set at 30, a uniform prior,
no auction read.
