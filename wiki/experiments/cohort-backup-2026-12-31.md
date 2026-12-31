---
title: "Pulling the top cohort along: Walt backs up the near-best moves instead of the best (2026-12-31)"
kind: experiment
first_seen: 2026-12-31
last_updated: 2026-12-31
status: active
---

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
