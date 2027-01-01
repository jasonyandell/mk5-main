---
title: "Opus vs Haiku: Head-to-Head Seed 900010"
kind: experiment
first_seen: 2026-04-19
last_updated: 2027-01-01
status: complete
---

## Summary

[[burl-selfplay-arena]] head-to-head on seed 900010. Same deal (bad for team 0), same declaration. With Haiku in all four seats the bidding side made 0; with Opus in all four it made 7, at 6.6× the cost and with fewer tool calls. Both models could read their tools' replies.

**The two models never met.** `run_arena_game` takes one `model` for every seat, so the defenders who gave up the 7 were Opus too. The scores cannot say which model plays better (corrected 2027-01-01). The costs and the tool counts stand.

([burl/selfplay/arena.py @ 39aafaf](../sources/39aafaf.md))

## Results

| Run | Final | Bidder | Cost | Wall |
|---|---|---|---|---|
| Haiku | 0/42 | 0 | $0.84 | 7m22s |
| Opus | 7/35 | 7 | $5.58 | 8m50s |

Opening lead diverges: Haiku led 3(2|0) generic low trump; Opus led 2(1|1) double-ones after 7 `eq_outcome_distribution` evaluations.

## Tool-use efficiency delta (same 28 decisions each)

| Tool | Haiku | Opus |
|---|---|---|
| trump_declared | 24× | 1× |
| is_legal | 92× | 27× |
| eq_outcome_distribution | ~1.5/turn | ~1.5/turn |
| conditional_outcome | 0 | 0 |

Haiku re-queries system-prompt facts on every turn (`trump_declared` 24×); Opus trusts it after reading once. Both models call `eq_outcome_distribution` at similar rates when the primer nudges distribution probing. Neither model reaches for `conditional_outcome` — the 4th session observation of this pattern across 56 total decisions.

## Significance

Neither model called `conditional_outcome` in these 56 decisions. With the single-decision runs that makes 0 of 95 for Claude, every reply readable: see [[conditional-outcome-structural-nonuse]].

## Related pages

[[burl-selfplay-arena]] · [[haiku-4-5]] · [[burl]] · [[conditional-outcome-structural-nonuse]] · [[burl-move4-native-spike]] · [[39aafaf]]
