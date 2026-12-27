# W42 BookStrat v1 — singleton_lead_to_void vs Lens(ev)

## Question

Does the book's "lead a singleton to create a void, then trump" plan beat EV when
executed as a **multi-step plan** (vs the one-step test that contradicted it in
Wave 2.C)?

## Method

BookStrategyPlayer Phase 1 (framework: [[book-strategy-player]]).
`BSP([singleton_lead_to_void], fallback=Lens('ev'))` (A) vs the
[[w42-lens-v1-utility-head-to-head]] baseline `Lens('ev')` (B); 1000 paired-seed
hands, N=10, fp32, bid=30.

**L1 gate**: `BSP([], ev) == Lens(ev)` → 0 action diffs / 100 hands (the empty
strategy list reduces exactly to the baseline, confirming the harness adds no bias).

## Result

| metric | value |
|---|---|
| mean margin (A−B) | −0.582 pts/hand |
| 95% bootstrap CI | [−1.952, +0.858] |
| ci_excludes_zero | False |
| a_win_rate | 0.500 |
| decisive_rate | 0.994 |
| firing rate | 23.5% (235/1000) |
| full-plan (trumped) rate | 3.8% (38/1000) |
| recognized-only margin | +0.009 |

### plan_completion cross-tab

| plan_completion | n | mean margin |
|---|---|---|
| not_recognized | 765 | −0.76 |
| led_no_window | 191 | +1.28 |
| trumped | 38 | −5.74 |
| window_missed | 6 | −4.00 |

## Verdict: NEUTRAL

The 95% bootstrap CI spans zero. The book plan neither beats nor loses to EV in
aggregate.

## Caveats / nuance

1. **The strategy rarely fires** (23.5%) and the FULL plan completes only 3.8% of the
   time — usually the opponent never leads the void suit, so there is no trump window
   (`led_no_window`, 191 hands).
2. **STRIKING**: on the 38 hands where the plan fully completes (`trumped`), the margin
   is **−5.74** — point-NEGATIVE — hinting that the committed singleton-lead-and-ruff
   costs more than it gains, though n=38 is small.
3. So "neutral" is mostly "rarely gets the chance"; the completion sub-signal leans
   negative, **consistent with the Wave 2.C one-step contradiction** rather than
   overturning it.

## Promotion guard

No claim-ledger row was moved. Whether `ch05-void-creation-lead` changes status is a
downstream orchestrator decision.
