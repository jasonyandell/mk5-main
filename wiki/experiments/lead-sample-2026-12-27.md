---
title: "How often does the best opening lead depend on who you think you are playing? A drawn sample, exact"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## The question

[[exact-trick1-2026-12-27]] solved seven opening leads exactly under two public models of the other three seats. The best lead moved on
some of them, and Walt's own lead was often a best one. Those seven were the first deal of each trump suit, not a sample, so
they give no rate. This page draws a sample.

**No result yet.** The solves are running.

## Registration (committed before any of these deals was solved)

- **Deals.** `pour_make_s1001_n512_d5000`, 5,000 deals in which S0 bids 30 and Walt (`walt:k1,n512,m8`, `make`) plays all four seats. Eligible:
  the 4,993 left when the seven deals already solved are taken out (every deal in the pour has a pip suit for trumps). Drawn by
  `random.Random(266).sample(eligible, 16)` in Python 3, eligible ascending. In draw order:
  **578, 4445, 829, 3658, 1603, 4504, 3140, 3428, 4862, 460, 894, 723, 1216, 4308, 241, 4662.**
- **Value.** For each of S0's seven leads, the deals its side makes 30 in under S0's best plan, out of the 399,072,960 that fit its hand, when
  all three other seats play one public order: `Lowest`, `Highest` or `Table` (`silas/src/player/orders.rs`). Exact, by `exact_root`, in shares.
  A lead counts as solved only when its shares' worlds add up to 399,072,960.
- **Best leads.** All leads tied for the greatest exact count. The best lead **changes** between two models when no lead is a best one under both.
- **Primary 1:** the share of deals where the best lead changes between `Lowest` and `Table`.
- **Primary 2:** under each model, the share of deals where Walt's recorded lead is a best one. Beside it the chance
  baseline: a lead picked at random from the seven, on the same deals.
- **Second reads:** the same change rate for the other two pairs, and for all three at once (no lead is best under every one); what the best
  lead under one model gives up under another (among tied leads, the one that gives up least); what Walt's lead gives up.
- **Intervals:** 95% Clopper-Pearson over deals for the rates. What a lead gives up is listed by deal, with the mean and the worst.
- **Stopping (amended, see below).** Deal by deal in draw order, `Lowest` and then `Table` on each; `Highest` on the deals, in the same order,
  only after all of those. If the job's shifts run out first, each rate uses the unbroken run of finished deals from the front of the draw,
  and the page says how many. No deal is skipped or replaced, and none is added after a result is seen.

**Amended 2026-12-27, before any lead was solved.** The first registration (`8bc957a6`) ran `Lowest` and `Highest` on all 16 deals before any `Table`, on
an estimate of one CPU-hour for a `Table` deal and minutes for a `Lowest` one. The first five shares (of 12) of deal 578's 1-0 under `Lowest` took about 40 CPU-seconds
each, several times the estimate, so the primary question might never have been reached. Only the order of work changed. Those five shares were
seen; they are solved again in the new split.

**Scope.** Sixteen deals give wide intervals: a rate of one half comes with about ±0.25. The orders are ours, not anybody's play. The deals come with
the pour's trump suit, a bid of 30 and no auction read. Walt does not assume any of these three models, so a lead of his that is not a best one here is not
thereby a mistake.
