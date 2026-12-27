# BookStrategyPlayer v1 — singleton_lead_to_void vs Lens(ev)

First head-to-head test of a **multi-step book strategy** under the BookStrategyPlayer
(BSP) Phase 1 framework. We pit `BSP([singleton_lead_to_void], fallback=Lens('ev'))`
against the plain `Lens('ev')` baseline to ask whether the book's "lead a singleton to
create a void, then trump" plan, executed as a *multi-step plan*, actually beats EV.

## How to run

```bash
# 1. Run the 1000-hand paired match (writes results/*.csv + decisions.parquet)
python3 -u run_singleton_vs_ev.py

# 2. Recompute the verdict (margin + bootstrap CI + plan_completion cross-tab)
python3 -u analyze.py
```

`analyze.py` is standalone: it loads the saved `results/*.csv`, recomputes the mean
point margin and a seeded (seed=42, 2000 resamples) bootstrap 95% CI, and prints the
plan_completion cross-tab. It does **not** re-run the match.

## Result

- Match: `BSP([singleton_lead_to_void], Lens('ev'))` (A) vs `Lens('ev')` (B); 1000
  paired-seed hands, N=10, fp32, bid=30.
- **L1 gate**: `BSP([], ev) == Lens(ev)` → 0 action diffs over 100 hands (empty
  strategy list reduces exactly to the baseline).

| metric | value |
|---|---|
| mean point margin (A−B) | **−0.582 pts/hand** |
| 95% bootstrap CI | **[−1.952, +0.858]** |
| ci_excludes_zero | **False** |
| a_win_rate | 0.500 |
| decisive_rate | 0.994 |
| a_pts_mean / b_pts_mean | 20.709 / 21.291 |
| firing rate | 23.5% (235/1000) |
| full-plan (trumped) rate | 3.8% (38/1000) |
| recognized-only margin | +0.009 (break-even) |

### plan_completion cross-tab

| plan_completion | n | mean margin |
|---|---|---|
| not_recognized | 765 | −0.76 |
| led_no_window | 191 | +1.28 |
| trumped | 38 | −5.74 |
| window_missed | 6 | −4.00 |

## Verdict: **NEUTRAL**

The 95% bootstrap CI spans zero, so the book plan neither beats nor loses to EV in
aggregate. The bigger story is that the strategy *rarely fires* (23.5%) and the full
plan completes only 3.8% of the time — usually the opponent never leads the void suit,
so there is no trump window (`led_no_window`, 191 hands). On the 38 hands where the
plan fully completes, the margin is −5.74 (point-negative, though n is small).

### Note on the parquet

`decisions.parquet` (28,000 rows) has two legitimately-null columns: `chosen_strategy`
and `strategy_returned_action` are null whenever the `Lens('ev')` fallback was used
(i.e. no book strategy fired). These nulls are expected, not corruption.
