#!/usr/bin/env python
"""Analyze the BSP([singleton_lead_to_void], Lens(ev)) vs Lens(ev) head-to-head.

Loads the saved results in results/ (does NOT re-run the 1000-hand match) and
reproduces the verdict: mean point margin (A-B) with a seeded bootstrap 95% CI,
plus a cross-tab of the singleton_lead_to_void diagnostics against margin.

Run:
    python -u w42/book_strategy_player_v1_singleton/analyze.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 42
N_RESAMPLES = 2000


def bootstrap_ci(margins: np.ndarray, n_resamples: int = N_RESAMPLES, seed: int = SEED):
    """Percentile bootstrap 95% CI of the mean margin."""
    rng = np.random.default_rng(seed)
    n = len(margins)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        means[i] = margins[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    rr = pd.read_csv(RESULTS / "round_robin.csv")
    per_hand = pd.read_csv(RESULTS / "per_hand_margins.csv")

    margins = per_hand["margin"].to_numpy(dtype=float)
    mean_margin = float(margins.mean())
    ci_lo, ci_hi = bootstrap_ci(margins)
    ci_excludes_zero = (ci_lo > 0) or (ci_hi < 0)

    n_hands = len(per_hand)
    recognized = per_hand[per_hand["plan_completion"] != "not_recognized"]
    firing_rate = len(recognized) / n_hands
    full_plan = (per_hand["plan_completion"] == "trumped").sum()
    full_plan_rate = full_plan / n_hands
    recognized_margin = (
        float(recognized["margin"].mean()) if len(recognized) else float("nan")
    )

    print("=" * 64)
    print("BSP([singleton_lead_to_void], Lens(ev))  vs  Lens(ev)")
    print("=" * 64)
    print(f"  hands              : {n_hands}")
    print(f"  a_win_rate         : {rr['a_win_rate'].iloc[0]:.3f}")
    print(f"  decisive_rate      : {rr['decisive_rate'].iloc[0]:.3f}")
    print(f"  a_pts_mean         : {rr['a_pts_mean'].iloc[0]:.3f}")
    print(f"  b_pts_mean         : {rr['b_pts_mean'].iloc[0]:.3f}")
    print()
    print(f"  mean margin (A-B)  : {mean_margin:+.3f} pts/hand")
    print(f"  bootstrap 95% CI   : [{ci_lo:+.3f}, {ci_hi:+.3f}]"
          f"  (seed={SEED}, resamples={N_RESAMPLES})")
    print(f"  ci_excludes_zero   : {ci_excludes_zero}")
    print()

    print("plan_completion cross-tab (per hand):")
    xt = (
        per_hand.groupby("plan_completion")["margin"]
        .agg(count="count", mean_margin="mean")
        .sort_values("count", ascending=False)
    )
    xt["share"] = xt["count"] / n_hands
    for label, row in xt.iterrows():
        print(f"  {label:<16} n={int(row['count']):>4}  "
              f"share={row['share']:.3f}  mean_margin={row['mean_margin']:+.3f}")
    print()
    print(f"  firing/recognition rate : {firing_rate:.3f} "
          f"({len(recognized)}/{n_hands})")
    print(f"  full-plan (trumped) rate: {full_plan_rate:.3f} "
          f"({full_plan}/{n_hands})")
    print(f"  recognized-only margin  : {recognized_margin:+.3f} pts/hand "
          f"(n={len(recognized)})")
    print()

    verdict = "NEUTRAL" if not ci_excludes_zero else (
        "A-FAVORED" if mean_margin > 0 else "B-FAVORED"
    )
    print("-" * 64)
    print(f"VERDICT: {verdict} — margin {mean_margin:+.3f} pts/hand, "
          f"95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}] "
          f"{'spans zero' if not ci_excludes_zero else 'excludes zero'}.")
    print("-" * 64)


if __name__ == "__main__":
    main()
