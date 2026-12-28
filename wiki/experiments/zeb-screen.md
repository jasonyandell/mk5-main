---
title: Zeb at Shaker's 0.85 cutoff
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: active
---

# Zeb at Shaker's 0.85 cutoff

## Pre-registration, 2026-12-28 (0314)

Repeat [the random study](followme-doubles-suit-2026-11-02.md) with its exact
planner, opening forecast, lead check and four-seat play to 30. Screen identical
seed prefixes from 80001 under 8, 10 and reference 9 in blocks of 500.
Archive every forecast and play exactly those at or above .5. Stop after the
first complete block with at least 100 forecasts each in [.6,.8) and [.85,1]
for every declaration, or 20000 seeds per declaration or the shift limit,
whichever comes first. Use the longest common complete prefix at timeout.
100 gives Wilson half-width at most .097. Stop by forecasts alone.

Report [.5,.6), [.6,.8), [.8,1], [.8,.85) and [.85,1] separately per rule.
Sort by seed, report N, mean forecast, make rate with Wilson 95%, and mean
forecast minus make with paired deal percentile bootstrap 95% (2000 draws,
NumPy default_rng(42) reset per cell). Flag hot if the gap interval lies
above zero, cold if below, otherwise unresolved. Exploratory marginal intervals.
