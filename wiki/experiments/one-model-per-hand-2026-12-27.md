---
title: "One tiny model per hand: testing unseen-belief splat generalization"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## Question

For a single fixed opening hand and declaration, can a tiny neural net taking `(position, belief map)` predict [[scenario-player|Walt]]'s per-move splats (make probability per legal move) and **bend the splats correctly for beliefs it never saw during training**? (Open idea from 2026-11-03.)

## Method

- **Script:** `walt1/examples/one_model_per_hand.rs` (zero external dependencies, pure deterministic Rust on `walt1`).
- **Fixed hand:** seat 0 (bidder), `decl = 6` (sixes trump), `bid = 30`, seven tiles `[3-0, 4-1, 5-2, 5-5, 6-1, 6-4, 6-6]` (tile IDs `[6, 11, 17, 20, 22, 25, 27]`; 3 trumps headed by 6-6, 25 count in hand).
- **Reachable positions:** walked 80 distinct non-forced positions of seat 0 across tricks 0–5 (trick histogram `[1, 8, 14, 20, 19, 18, 0]`) by rolling out consistent deals with Walt's level-0 `Minds` (with single-trick random exploration on half the deals). Split 64 seen / 16 unseen positions.
- **Belief family (46 exact void-mask beliefs via `OuterSampler`):**
  - **28 train beliefs:** 1 uniform + 15 single `(seat, suit)` voids + 12 double-void pairs drawn from those 15.
  - **18 held-out unseen beliefs:**
    - **12 compositional double-voids:** pairs of the 15 seen single-voids never seen together in training.
    - **6 novel single-voids:** `(seat, suit)` voids never voided in any training belief (`s1_void_2`, `s1_void_5`, `s2_void_3`, `s2_void_6` = partner void in trumps, `s3_void_1`, `s3_void_4`).
- **Labeling:** 3,442 compatible `(position, belief)` pairs evaluated with `walt1` (`N = 128` worlds, `n0 = 8`, shared `Minds` cache; 14.7M minds solved in 88.5 s). Each `(position, belief)` is represented by a 112-dim position vector plus a 63-dim belief map (`21 × 3` marginal probabilities `P(other seat holds tile)` from 512 exact `OuterSampler` draws).
- **Models (identical training: 300 epochs, Adam + cosine LR, masked soft-BCE on legal moves):**
  - **Belief-blind baseline:** MLP `112 → 64 → 32 → 7` (9,543 params).
  - **Belief-conditioned model:** MLP `175 → 64 → 32 → 7` (13,575 params).

Reproduce:

```sh
cargo run --release --manifest-path walt1/Cargo.toml --example one_model_per_hand -- \
  --seed 20261227 --worlds 128 --positions 80 --epochs 300
```

## Results

- **Walt MC repeatability** (693 legal moves re-evaluated with an independent 128-world draw): estimated single-draw (paired MAE divided by √2 assuming Gaussian errors) `MAE ≈ 0.0169`, shift correlation with a shared uniform reference `r = +0.9514`.
- **Belief shift magnitude** on held-out `seen pos × unseen beliefs`: `mean |shift| = 0.0824`, `p90 = 0.2109`, `max = 0.9141`, `46.6%` of legal moves shift by `≥ 0.05`.

| split | pairs | moves | blind MAE | cond MAE | MAE Δ | cond shift r | cond big r (`\|shift\|≥0.05`) | blind regret | cond regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train (seen pos × train bel) | 1684 | 5858 | 0.0639 | 0.0162 | −74.6% | +0.9507 | +0.9641 | 0.0064 | 0.0013 |
| **seen pos × ALL unseen bel** | **1041** | **3645** | **0.0786** | **0.0414** | **−47.3%** | **+0.8397** | **+0.8706** | **0.0084** | **0.0063** |
| seen pos × unseen compositional | 665 | 2340 | 0.0774 | 0.0354 | −54.3% | +0.8785 | +0.8947 | 0.0090 | 0.0048 |
| seen pos × unseen novel-void | 376 | 1305 | 0.0808 | 0.0523 | −35.3% | +0.7155 | +0.7465 | 0.0073 | 0.0087 |
| unseen pos × train bel | 436 | 1722 | 0.1834 | 0.1647 | −10.2% | +0.3903 | +0.4311 | 0.0604 | 0.0779 |
| unseen pos × ALL unseen bel | 281 | 1110 | 0.1978 | 0.1681 | −15.0% | +0.5395 | +0.6049 | 0.0640 | 0.0752 |

Per-belief breakdown on the 6 held-out novel single-voids (seen positions):

| belief | pairs | blind MAE | cond MAE | shift r | big r | n_big |
|---|---:|---:|---:|---:|---:|---:|
| `s2_void_6` (partner void in trumps) | 63 | 0.1868 | 0.0703 | +0.8442 | +0.7692 | 133 |
| `s1_void_2` (LHO void in 2s) | 63 | 0.0737 | 0.0464 | +0.6714 | +0.7187 | 82 |
| `s1_void_5` (LHO void in 5s) | 64 | 0.0832 | 0.0596 | +0.4784 | +0.5218 | 95 |
| `s3_void_4` (RHO void in 4s) | 61 | 0.0504 | 0.0387 | +0.4003 | +0.4901 | 68 |
| `s2_void_3` (partner void in 3s) | 64 | 0.0407 | 0.0451 | +0.3971 | +0.4210 | 74 |
| `s3_void_1` (RHO void in 1s) | 61 | 0.0485 | 0.0535 | +0.2036 | +0.2805 | 65 |

## Findings

1. **Yes, on mapped positions of the hand, a tiny 13.6k-parameter MLP bends splats reliably for unseen beliefs.** Across all 18 held-out beliefs on seen positions, splat MAE drops 47.3% (`0.0786 → 0.0414`) and predicted-vs-actual shift correlation reaches `r = +0.8397` (`+0.8706` on shifts `≥ 0.05`, vs `+0.9514` Walt repeatability).
2. **Compositional unseen beliefs work best (`r = +0.8785`, MAE `0.0354`), and high-signal novel voids transfer zero-shot.** Even though partner-void-in-trumps (`s2_void_6`) was never voided in training, the conditioned model predicted the shift, cutting MAE by 62.4% (`0.1868 → 0.0703`, `r = +0.8442`). Low-signal novel off-suit voids (`s2_void_3`, `s3_void_1`) showed positive shift correlation (`+0.20` to `+0.40`) but slightly higher MAE than the blind baseline.
3. **Unseen positions remain the bottleneck at 64 training positions.** On 16 held-out positions, belief conditioning still bends shifts in the right direction (`r = +0.5395`, MAE `0.1978 → 0.1681`), but absolute MAE is 4× worse than on seen positions (`0.1681` vs `0.0414`). A single-hand model works well as an interactive belief-warping map over positions covered during its build, while unmapped positions need denser coverage or structured features.
