---
title: "Count-flow early-drop census under Zeb/Walt play across the 22 Count Terrain hands"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Extends the 2026-10-27 uniform-play count-flow zone census (`scratch/count-flow/zones/d*.json`) to
Zeb/Walt play across the 22 Count Terrain hands (44 hand-trump pairs, bid 30, 512 worlds/decision,
seed 0) and closes open loop #21 (`~/code/_survey-2026-12-24/open-loops.md`).

## Main findings

1. **Count-flow droppability is a strict subset of exact decided-by-points, which `scenario_core`
   already implements.** Total count in Texas 42 is 35 (`ours_count + theirs_count + out_count = 35`).
   For a 30 bid, `locked` (`theirs_count + out_count <= 5`) is algebraically equivalent to
   `ours_count >= 30`, which implies `ours_banked >= 30` (exact make), and `dead` (`theirs_count >= 15`)
   implies `theirs_banked >= 15 > 12` (exact set). `scenario_core::planner::Inv::settled()` already
   cuts off on exact banked points (`banked[bt] >= bid` or `banked[1 - bt] > 42 - bid`), so count-flow
   zones add no new early cutoffs beyond `settled()`.
2. **Exact decided-by-points drops far more worlds at tricks 5–6 than count-flow alone.** Averaged
   across all 44 hand-trump pairs (Zeb's chosen opening lead, 512 worlds):
   - Trick 3: **9.2%** count-flow (`locked + dead`) vs **9.6%** exact decided.
   - Trick 4: **19.1%** count-flow vs **20.3%** exact decided.
   - Trick 5: **34.0%** count-flow vs **45.7%** exact decided (+11.7 pp from trick points).
   - Trick 6: **53.8%** count-flow vs **74.8%** exact decided (+21.0 pp from trick points).
3. **Count resolves slower under Zeb than under uniform play.** On the exact same 44
   `(deal, decl, zeb_lead)` arms, Zeb raises `pmake` from **0.609** (uniform, 500k worlds) to
   **0.738** (+12.8 pp; top-22 trumps: **0.927** vs **0.783**), while dropping fewer worlds by
   count-flow at tricks 2–6 (e.g. trick 6: **53.8%** Zeb vs **59.9%** uniform). Random play dumps
   count to defenders early (`dead` at trick 6: 28.4% uniform vs 18.2% Zeb), whereas Zeb and the
   field net protect count and pull trump first.
4. **Early cutoff preserves `pmake` to within 1.1e-16 in this sample, saves 29.5%–33.0% of planner nodes, and can shift
   `Tie::Margin` tie-breaks.** Across all 44 root decisions (308 legal leads), `max |q_cutoff - q_none| = 0.0`
   bit-for-bit for both count-flow and exact-points cutoffs. Planner nodes drop **24.5%** under
   count-flow (3,462,161 vs 4,586,683) and **29.5%** under exact-points (3,233,207 vs 4,586,683);
   across 215 open mid-hand decisions (tricks 1–6), node savings are **26.2%** (count-flow) and
   **33.0%** (exact-points). In 1 of 44 root decisions (Deal 43, trump 5: `5-5` vs `6-5`, both tied
   at `pmake = 0.9336`) and 9 of 215 mid-hand decisions, early cutoff changes the tie-broken tile
   because `Inv::trace` switches to random tape playout after `settled()` instead of continuing
   `FieldNet` play when estimating post-settlement margin for `Tie::Margin`.

## Zone shares by trick (mean across all 44 hand-trump pairs)

Zeb uses 512 worlds/decision (seed 0, `FLOOR = 16`, embedded `margin_d250k_h128x64.fnet`), replayed
along Zeb's planned contingent line for its chosen opening lead (`zeb/examples/count_flow_drop.rs`).
Uniform baseline is `scratch/count-flow/zones/d*.json` (500,000 worlds/arm) matched to the exact
same 44 `(deal, decl, zeb_lead)` arms.

| Trick k | Zeb Locked | Zeb Open | Zeb Contested | Zeb Dead | Zeb CF-drop (`L+D`) | Zeb Exact-drop (`ours>=30 \|\| theirs>=13`) | Uniform CF-drop (`L+D`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1 | 0.000 | 0.974 | 0.020 | 0.005 | 0.005 | 0.005 | 0.003 |
| 2 | 0.003 | 0.901 | 0.065 | 0.031 | 0.034 | 0.034 | 0.043 |
| 3 | 0.024 | 0.818 | 0.090 | 0.069 | 0.092 | 0.096 | 0.121 |
| 4 | 0.088 | 0.701 | 0.108 | 0.103 | 0.191 | 0.203 | 0.241 |
| 5 | 0.196 | 0.531 | 0.129 | 0.144 | 0.340 | 0.457 | 0.401 |
| 6 | 0.355 | 0.321 | 0.142 | 0.182 | 0.538 | 0.748 | 0.599 |
| 7 | 0.608 | 0.000 | 0.161 | 0.231 | 0.839 | 1.000 | 0.832 |

On the 22 deals' top trump (Zeb's preferred trump, mean `pmake = 0.927` vs uniform `0.783`),
count-flow vs exact-decided shares are: k=3 `0.051 / 0.052`, k=4 `0.141 / 0.143`, k=5 `0.282 / 0.409`,
k=6 `0.494 / 0.747`, k=7 `0.837 / 1.000` (uniform CF-drop at k=6: `0.567`).

## Per-hand breakdown (22 deals, Zeb's top trump)

| Deal | Decl | Zeb lead | Zeb `pmake` | Uni `pmake` | k=3 CF/Ex | k=4 CF/Ex | k=5 CF/Ex | k=6 CF/Ex | Uni k=6 CF | Root nodes saved (Ex) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 6-6 | 0.887 | 0.838 | 0.07/0.07 | 0.20/0.20 | 0.31/0.43 | 0.54/0.70 | 0.70 | 28.8% |
| 11 | 5 | 5-5 | 0.865 | 0.633 | 0.02/0.02 | 0.12/0.12 | 0.26/0.51 | 0.51/0.79 | 0.60 | 25.4% |
| 12 | 4 | 6-4 | 0.920 | 0.859 | 0.10/0.10 | 0.22/0.22 | 0.38/0.58 | 0.48/0.80 | 0.57 | 21.2% |
| 19 | 5 | 5-5 | 0.881 | 0.751 | 0.05/0.05 | 0.19/0.21 | 0.40/0.56 | 0.72/0.81 | 0.62 | 27.0% |
| 21 | 0 | 4-0 | 0.943 | 0.805 | 0.03/0.03 | 0.09/0.09 | 0.21/0.29 | 0.36/0.63 | 0.48 | 19.3% |
| 23 | 2 | 2-2 | 0.988 | 0.848 | 0.00/0.00 | 0.02/0.02 | 0.20/0.35 | 0.44/0.70 | 0.55 | 23.3% |
| 24 | 3 | 3-3 | 0.980 | 0.837 | 0.02/0.02 | 0.08/0.08 | 0.18/0.28 | 0.31/0.71 | 0.46 | 18.2% |
| 28 | 0 | 4-0 | 0.922 | 0.866 | 0.05/0.06 | 0.08/0.08 | 0.19/0.27 | 0.29/0.62 | 0.49 | 21.7% |
| 30 | 5 | 5-5 | 0.967 | 0.760 | 0.02/0.02 | 0.11/0.11 | 0.31/0.44 | 0.61/0.81 | 0.60 | 22.8% |
| 39 | 4 | 6-4 | 0.852 | 0.626 | 0.08/0.08 | 0.23/0.23 | 0.40/0.47 | 0.58/0.74 | 0.56 | 22.2% |
| 43 | 5 | 5-5 | 0.934 | 0.711 | 0.11/0.11 | 0.30/0.30 | 0.43/0.60 | 0.61/0.82 | 0.68 | 29.7% |
| 60 | 4 | 5-4 | 0.934 | 0.778 | 0.05/0.06 | 0.14/0.14 | 0.28/0.32 | 0.59/0.76 | 0.57 | 27.7% |
| 64 | 3 | 1-0 | 0.986 | 0.843 | 0.01/0.01 | 0.06/0.06 | 0.20/0.25 | 0.38/0.61 | 0.50 | 17.0% |
| 69 | 6 | 6-6 | 0.941 | 0.870 | 0.06/0.06 | 0.16/0.16 | 0.36/0.55 | 0.56/0.83 | 0.65 | 26.5% |
| 77 | 4 | 5-4 | 0.865 | 0.635 | 0.11/0.11 | 0.19/0.19 | 0.32/0.42 | 0.64/0.81 | 0.57 | 30.0% |
| 82 | 2 | 4-2 | 0.977 | 0.876 | 0.02/0.02 | 0.08/0.08 | 0.14/0.25 | 0.49/0.73 | 0.59 | 19.5% |
| 90 | 2 | 2-2 | 1.000 | 0.918 | 0.02/0.02 | 0.04/0.04 | 0.08/0.24 | 0.19/0.79 | 0.47 | 16.6% |
| 96 | 4 | 4-4 | 0.975 | 0.882 | 0.07/0.07 | 0.24/0.24 | 0.39/0.47 | 0.64/0.83 | 0.54 | 23.8% |
| 105 | 2 | 5-2 | 0.877 | 0.800 | 0.04/0.04 | 0.15/0.15 | 0.31/0.61 | 0.43/0.86 | 0.69 | 31.2% |
| 106 | 5 | 1-0 | 0.895 | 0.710 | 0.07/0.07 | 0.20/0.21 | 0.37/0.42 | 0.57/0.75 | 0.48 | 25.7% |
| 120 | 2 | 5-2 | 0.855 | 0.668 | 0.09/0.09 | 0.16/0.16 | 0.28/0.36 | 0.40/0.64 | 0.55 | 23.0% |
| 183 | 5 | 6-5 | 0.943 | 0.707 | 0.04/0.04 | 0.06/0.06 | 0.22/0.32 | 0.55/0.71 | 0.55 | 26.0% |

## Mid-hand decision points (tricks 1–6)

Replaying 1 deterministic world per hand-trump (44 full hands, Zeb with soft reading `reading = true`
for seat 0, `FieldNet` for seats 1–3):

| Trick | Hands | Already locked | Already dead | Already exact-decided | Open planned | Nodes saved (CF) | Nodes saved (Exact) | Max `\|dq\|` | Tile diffs (Ex) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44 | 0 | 0 | 0 | 44 | 24.5% | 29.5% | 0.0 | 1 |
| 2 | 44 | 0 | 1 | 1 | 40 | 27.2% | 33.5% | 0.0 | 2 |
| 3 | 44 | 0 | 3 | 3 | 39 | 27.2% | 35.7% | 0.0 | 2 |
| 4 | 44 | 1 | 4 | 6 | 35 | 28.0% | 40.8% | 0.0 | 2 |
| 5 | 44 | 2 | 6 | 9 | 32 | 33.4% | 51.6% | 1.1e-16 | 2 |
| 6 | 44 | 4 | 7 | 19 | 25 | 23.2% | 40.3% | 1.1e-16 | 0 |
| **Total** | **264** | — | — | — | **215** | **26.2%** | **33.0%** | **1.1e-16** | **9** |

## Code and verification

- Script: `zeb/examples/count_flow_drop.rs`
- Unit tests: `zeb/tests/count_flow_drop.rs` (`cargo test --locked --test count_flow_drop`):
  - Exhaustively checks `classify_zone` against `zones.py` and proves `locked => exact_make` and
    `dead => exact_set` for all reachable `(theirs_count, out_count)` pairs.
  - Verifies bit-for-bit parity (`tile`, `q`, `nodes`) between `CutoffMode::ExactPoints` and
    `scenario_core::planner::decide` on Deal 1 (both trumps).
  - Verifies `locked => make`, `dead => set`, monotonic droppable shares, and zone shares summing
    to 1.0 at every trick `k = 0..=7`.
- Re-run command:
  ```sh
  cargo run --manifest-path zeb/Cargo.toml --release --locked --example count_flow_drop -- \
    --data-dir scratch/count-flow --worlds 512 --seed 0
  ```
- See also: [[scenario-player]], `log/2026/2026-10-27-count-flow-zone-census.md` (in `~/code/logbook`).
