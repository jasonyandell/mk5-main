---
title: Zeb at Shaker's 0.85 cutoff
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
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

## Results

Both family rules ran hot in [.6,.8), by 5.6 and 4.5 percentage points.
At the cutoff and above, all three gaps are unresolved. Doubles a suit
made 90/102, doubles low 126/136 and the reference 159/172. The first
interval still allows overprediction by 10.7 points. This grades the average
of accepted forecasts against four Zeb seats at 30. It cannot identify the
make probability exactly at .85 or the effect of conditioning on an auction.

Registered in 975e10f9. At 14000 seeds rule 8 had 97 above or at cutoff.
The next block met both targets for every rule. The last two rows per rule
partition the preceding top bin. Gap is forecast minus realized, in probability units.

Seeds 80001–94500, 14500 per declaration.

|Rule|Forecast range|N|Mean forecast|Made (Wilson 95%)|Gap (bootstrap 95%)|
|---|---|---:|---:|---:|---:|
|8|[0.5,0.6)|827|0.542|0.527 [0.493, 0.561]|+0.015 [-0.019, +0.049]|
|8|[0.6,0.8)|700|0.674|0.619 [0.582, 0.654]|+0.056 [+0.020, +0.092]|
|8|[0.8,1]|162|0.884|0.833 [0.768, 0.883]|+0.050 [-0.005, +0.110]|
|8|[0.8,0.85)|60|0.819|0.750 [0.628, 0.842]|+0.069 [-0.033, +0.186]|
|8|[0.85,1]|102|0.922|0.882 [0.806, 0.931]|+0.039 [-0.014, +0.107]|
|10|[0.5,0.6)|730|0.543|0.481 [0.445, 0.517]|+0.062 [+0.026, +0.097]|
|10|[0.6,0.8)|683|0.676|0.631 [0.594, 0.666]|+0.045 [+0.009, +0.082]|
|10|[0.8,1]|225|0.875|0.871 [0.821, 0.909]|+0.004 [-0.035, +0.049]|
|10|[0.8,0.85)|89|0.822|0.787 [0.690, 0.859]|+0.036 [-0.042, +0.125]|
|10|[0.85,1]|136|0.910|0.926 [0.870, 0.960]|-0.016 [-0.056, +0.029]|
|9|[0.5,0.6)|859|0.545|0.508 [0.474, 0.541]|+0.037 [+0.003, +0.070]|
|9|[0.6,0.8)|907|0.681|0.653 [0.621, 0.683]|+0.028 [-0.003, +0.058]|
|9|[0.8,1]|266|0.880|0.880 [0.835, 0.913]|-0.000 [-0.037, +0.039]|
|9|[0.8,0.85)|94|0.824|0.798 [0.706, 0.867]|+0.026 [-0.050, +0.111]|
|9|[0.85,1]|172|0.910|0.924 [0.875, 0.955]|-0.014 [-0.054, +0.028]|

Archive on Jason's Mac: `~/code/shared/0314-final.jsonl`. Run
`scripts/cpu-slot --threads 8 -- scratch/venv/bin/python -m zeb.scripts.screen run PATH`
again after each five-minute timeout, then replace `run` with `report`.
The main checkout's old wheels rejected 10. The first successful batch used
a copy of 0321's matching scenario_core, then this checkout's check build.
