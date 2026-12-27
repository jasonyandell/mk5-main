---
title: "Real decisions per player per hand: testing the <3 hypothesis on existing pours"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## Question

Do players in Texas 42 make fewer than three real decisions per hand under [[scenario-player|Walt]]'s evaluation, with the remaining moves close to flat? (Open loop #19 from 2026-11-03.)

## Method

- **Script:** `scripts/decisions_per_hand.py` (`e43f84a3`, pure Python stdlib; unit tests in `scripts/tests/test_decisions_per_hand.py`).
- **Datasets:**
  - `scratch/research-night/empirical/pour40` — 40 pip-trump deals (`k0,n512,F=margin_d250k_h128x64`, `make`, bid 30, 714 non-forced positions).
  - `scratch/lem/pour-a/chunks/` ([[lem-pour-a-2026-10-16]]) — deterministic 20-chunk sample (`--sample-chunks 20 --seed 20261227`, 10,000 deals total):
    - `pour-a/pip`: 8,725 deals, 152,068 non-forced positions (`k0,n512,F=net.npz`, `make`, bid 30).
    - `pour-a/dtnt`: 1,275 deals, 21,935 non-forced positions (`k1,n512,m8`, `make`, bid 30; doubles-trump and no-trump, mostly forced declarations).
- **Acting seat:** derived by replaying each deal's 28 plays under `decl` using the trick-winner rules (never assuming `n_plays % 4`), verified 100% against the recorded seat in `plays` across all 10,040 deals.
- **Real-decision criteria:** at every non-forced position (`n_actions > 1`), compare Walt's best legal move against the second-best in mover units (`sign * q`, `sign = +1` for bidder/partner, `-1` for opponents):
  - **Paired per-world SE (`> 2*SE`):** paired difference of mover make-outcomes across the position's `outcomes` and `weights`, matching [[metasplat-2026-10-13]] (`BAR_SE = 2.0`). Reported both **exact-aware** (`SE = 0` on enumerated fibers where `n_worlds < 512`, ~33% of positions) and **raw** (paired SE applied to all positions).
  - **Fixed Q-gap thresholds:** `gap > 0.02`, `0.05`, `0.10` in make-probability units (plus `gap > 0` for any non-tie).

Reproduce:

```sh
python3 -u scripts/decisions_per_hand.py \
  scratch/research-night/empirical/pour40 \
  --chunks-dir scratch/lem/pour-a/chunks --sample-chunks 20 --seed 20261227
```

## Results

± denotes one standard error across seat-hands, treating seats in the same deal as independent. The two-SE cutoff is descriptive because the same worlds select and compare the top two moves.

### `pour-a/pip` (8,725 deals, 34,900 seat-hands, 152,068 non-forced positions)

| role | seat-hands | non-forced | >2*SE (exact) | >2*SE (raw) | gap>0.02 | gap>0.05 | gap>0.10 | <3 (se_exact) | <3 (gap>0.05) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bidder | 8725 | 4.811 ± 0.011 | 1.214 ± 0.013 | 1.051 ± 0.012 | 1.425 ± 0.014 | 0.744 ± 0.010 | 0.411 ± 0.008 | 84.5% | 93.3% |
| partner | 8725 | 4.254 ± 0.012 | 1.302 ± 0.013 | 1.109 ± 0.012 | 1.379 ± 0.014 | 0.839 ± 0.011 | 0.453 ± 0.008 | 82.5% | 92.0% |
| opponents | 17450 | 4.182 ± 0.008 | 1.174 ± 0.008 | 0.981 ± 0.007 | 1.208 ± 0.009 | 0.737 ± 0.007 | 0.408 ± 0.005 | 87.8% | 95.4% |
| opp_left | 8725 | 4.179 ± 0.012 | 1.152 ± 0.012 | 0.956 ± 0.010 | 1.210 ± 0.012 | 0.710 ± 0.009 | 0.379 ± 0.007 | 88.1% | 95.8% |
| opp_right | 8725 | 4.186 ± 0.012 | 1.197 ± 0.012 | 1.006 ± 0.010 | 1.206 ± 0.012 | 0.765 ± 0.010 | 0.437 ± 0.007 | 87.4% | 95.0% |
| all | 34900 | 4.357 ± 0.006 | 1.216 ± 0.006 | 1.031 ± 0.006 | 1.305 ± 0.007 | 0.765 ± 0.005 | 0.420 ± 0.004 | 85.6% | 94.0% |

Enumerated fibers: 50,488 / 152,068 (33.2%). Any non-zero gap (`gap > 0`): 2.545 ± 0.008 per player per hand.

### `pour-a/dtnt` (1,275 deals, 5,100 seat-hands, 21,935 non-forced positions)

| role | seat-hands | non-forced | >2*SE (exact) | >2*SE (raw) | gap>0.02 | gap>0.05 | gap>0.10 | <3 (se_exact) | <3 (gap>0.05) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bidder | 1275 | 4.650 ± 0.028 | 0.996 ± 0.030 | 0.780 ± 0.026 | 1.484 ± 0.036 | 0.747 ± 0.027 | 0.358 ± 0.018 | 89.9% | 94.0% |
| partner | 1275 | 4.243 ± 0.031 | 1.132 ± 0.032 | 0.935 ± 0.029 | 1.583 ± 0.038 | 0.857 ± 0.029 | 0.445 ± 0.021 | 87.0% | 91.6% |
| opponents | 2550 | 4.155 ± 0.021 | 1.099 ± 0.019 | 0.871 ± 0.017 | 1.439 ± 0.023 | 0.802 ± 0.018 | 0.439 ± 0.013 | 91.3% | 95.3% |
| opp_left | 1275 | 4.124 ± 0.030 | 1.032 ± 0.028 | 0.815 ± 0.025 | 1.412 ± 0.033 | 0.739 ± 0.025 | 0.393 ± 0.018 | 91.7% | 95.6% |
| opp_right | 1275 | 4.187 ± 0.030 | 1.166 ± 0.027 | 0.926 ± 0.024 | 1.467 ± 0.032 | 0.864 ± 0.025 | 0.485 ± 0.019 | 90.8% | 95.1% |
| all | 5100 | 4.301 ± 0.015 | 1.082 ± 0.015 | 0.864 ± 0.013 | 1.486 ± 0.018 | 0.802 ± 0.013 | 0.421 ± 0.010 | 89.8% | 94.1% |

Enumerated fibers: 6,835 / 21,935 (31.2%). Any non-zero gap (`gap > 0`): 2.738 ± 0.020 per player per hand.

### `pour40` (40 deals, 160 seat-hands, 714 non-forced positions)

All seats combined: non-forced 4.463 ± 0.084, `> 2*SE (exact)` 1.281 ± 0.092 (84.4% `< 3`), `> 2*SE (raw)` 1.100 ± 0.083, `gap > 0.02` 1.306 ± 0.096, `gap > 0.05` 0.744 ± 0.072 (94.4% `< 3`), `gap > 0.10` 0.425 ± 0.055.

## Findings

1. **The `< 3` hypothesis holds with wide margin.** Out of 7 plays per player per hand (~4.3–4.4 non-forced), only **1.22** (pip) / **1.08** (dtnt) decisions per player per hand beat the second-best move by `> 2*SE` (exact-aware; median 1.0 in every role), and **85.6%** (pip) / **89.8%** (dtnt) of individual seat-hands have fewer than 3 real decisions. At `gap > 0.05`, the mean drops to **0.77** (pip) / **0.80** (dtnt) with **94%** of seat-hands below 3. Even counting any non-zero gap (`gap > 0`), the mean is 2.55 (pip) / 2.74 (dtnt).
2. **Role structure:** despite having the most non-forced positions (4.81 vs 4.25/4.18 in pip), the bidder has slightly fewer `> 2*SE` decisions than partner (1.21 vs 1.30 in pip; 1.00 vs 1.13 in dtnt), and right-hand opponent faces slightly more consequential decisions than left-hand opponent across both families.
3. **Scope:** all pours are fixed bid-30 `make`-utility self-play (`k0,F` for pip, `k1,m8` for dtnt). Under `points` utility or contested higher bids, post-decided and margin-sensitive positions would shift the count, though `make` is the contract objective Walt plays for.
