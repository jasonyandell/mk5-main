---
title: "Pulling the top cohort along: Walt backs up the near-best moves instead of the best (2026-12-31)"
kind: experiment
first_seen: 2026-12-31
last_updated: 2026-12-31
status: complete
---

## Summary

**No gain shown, and no cost.** The registered test (SF) came out at −0.010 marks a game [−0.090, +0.071]: the bar was missed,
and a gain above 0.07 is unlikely. It takes the same time as plain Walt, because the planner never prunes and so already
values every child of a max. `C=` stays off by default.

## Results

1,200 mirrored pairs an arm, to 7 marks, against plain `walt:k1,n160,m8`. The arms share seeds, so they are not independent.

| arm | marks per game | games won | time, against plain |
|---|---|---|---|
| **SF, primary** | **−0.010 [−0.090, +0.071]** | 1,202 of 2,400 | 0.96 |
| S, own later moves | +0.054 [−0.004, +0.112] | 1,211 of 2,400 | 1.02 |
| F, modeled seats | +0.007 [−0.073, +0.087] | 1,206 of 2,400 | 0.95 |

How often the chosen tile differs from plain Walt's, on 4,830 decisions with more than one legal tile (24 self-play games):
plain Walt reseeded 0.261, S 0.041, F 0.254, SF 0.260. F moves tiles about as often as a new seed does.

S is secondary and its interval holds zero, so nothing is claimed for it. About 2,800 fresh pairs would be needed to see
an effect of 0.054 with 80% power.

**Limits.** One `z`, one budget, opponents that are plain Walt. S acts only in sampled cells of 16 or more deals (or when
every deal is enumerated); below that the floor already hands the move down. Lowering the floor to 1 so the cohort acts everywhere
took about six times as long in a 12-pair timing pilot, and was not matched.

## Question

Jason's: in the recursion, carry the top cohort forward instead of `max()`. The seat plays one tile, but Walt's pick
among near-equals is noise, so a plan that counts on one exact later tile, and opponents modeled as certain of theirs,
both claim to know too much. Does it have value, and is it tractable? His prior: something, at a high cost, medium confidence.

## Design

Cohort: every move within `z` standard errors of the best, `z = 1`, with n the scenarios the decider holds (Laplace's error,
so it is never zero). Two switches, `C=1:<arm>` in the Walt spec (`Config.cohort`):

- **S** (self): a decider's own later moves are worth the cohort's mean, not the max.
- **F** (field): a modeled seat plays a uniform member of its cohort, by the scenario's tape, not its single best tile.

The live decision still plays the best tile. Both engines, bit for bit (`scenario/tests/test_cohort.py`).

## Registered before play

- Each arm sits against plain `walt:k1,n160,m8`; both bid 30, race to 7, mirrored pairs, `scenario/cohort/run.py`.
- **Primary: SF.** 1,200 pairs, seeds 991001–991100. S and F alone, the same seeds and size, are secondary.
- Helps if SF's 95% interval lies above zero. Reported once, at full size, no peeking. One `z`; no tuning on these seeds.
- Also: the tile-change rate beside plain Walt reseeded (`scenario/cohort/moves.py`), and the time ratio.
- Prediction (the agent's): SF inside ±0.06, because replacing all of Walt's later planning by a level-0 move moved
  marks by only 0.04 [-0.03, +0.11]. Cost about 1×: the planner has no pruning, so it already values every child.
- Seed 990001 was a 12-pair pilot for time only; its scores are not counted.
