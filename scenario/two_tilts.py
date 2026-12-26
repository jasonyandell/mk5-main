# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Do the two tilts line up? The belief's tilt (which deals the plays make
likelier) against the decision's (which deals make one move beat another).

At a position take A, the best move over uniform worlds, and a rival B. World r
is *pivotal* when A and B end differently: d_r = u_r(A) - u_r(B) in {-1, 0, 1},
u the mover's success at the contract. With w_r the soft reading's likelihood
and t_r = w_r / mean(w) - 1, which sums to zero,

    gap(tilted) = gap(uniform) + mean(t * d).

So a tilt moves a choice only through the pivotal worlds. Every value is the
plan's own outcome with one plan per cell; none is a perfect-information value
(the strategy-fusion fence).

PREREG, committed before any measured position was read.
  Data     pour_s20001_margin_d50k: 200 deals of Zeb-style self-play, bid 30.
           Reading: uniform, eps 0.28, the deployed d250k net. A timing pilot on
           another pour is excluded.
  Null     the same weights shuffled over the same worlds: a tilt of equal size
           pointing nowhere. It ignores that worlds share tiles, so beating it
           shows structure, not skill. The real-deal test shows skill.
  1        Most positions with a choice have few pivotal worlds: the median share
           for A against the runner-up is under 20%.
  2        The tilt is aimed: mean z^2 of mean(t*d) against the null exceeds 1,
           interval above 1.
  3        It seldom matters: the tilted best move differs from A at 5% to 15% of
           positions.
  4        On whole fibers (under 512 worlds, so the real deal is listed), where
           the choice flips, the tilted move does better on the real deal:
           mean u(tilted) - u(A) above 0. Few flips; I expect a wide interval.
  Intervals are 95%, by bootstrap over deals.

ADDENDUM, committed after the 200 deals were read (1 and 2 held; 3 missed, 19.5%
against 16.1% for shuffled weights; 4 undecided, 2 better and 2 worse of 50
flips) and before the data below were read.
  Data     pour_make_s1001_n512_d5000, whole fibers only (--whole): 5,000 deals
           outside the reading net's training seeds.
  5        PRIMARY. slope = sum shift * (d_real - gap) / sum shift^2, A against the
           runner-up. If the real deal is uniform on the fiber it is 0 in
           expectation; if the reading is the true posterior it is 1. I expect
           0.3 to 1.0, interval above 0.
  6        Test 4 again: mean u(tilted) - u(A) on the real deal, over flips, is
           above 0.

    python -u -m scenario.two_tilts --pour DIR --net NET.npz --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

EPS, SHUFFLES = 0.28, 64
_G: dict = {}


def compare(u: np.ndarray, tie: np.ndarray, w: np.ndarray, rng: np.random.Generator) -> dict:
    """u [A, W] success, tie [A] a tiebreak (mean margin), w [W] likelihoods."""
    n = u.shape[1]
    q = u.mean(axis=1)
    order = np.lexsort((-tie, -q))
    a, b = int(order[0]), int(order[1])
    t = w / w.mean() - 1.0
    d = u[a] - u[b]
    shift = float((t * d).mean())
    qt = u @ w / w.sum()
    if abs((qt[a] - qt[b]) - (d.mean() + shift)) > 1e-9:
        raise AssertionError("the tilt identity fails")
    best = a if qt[a] >= qt.max() - 1e-12 else int(np.argmax(qt))
    ts = np.stack([rng.permutation(t) for _ in range(SHUFFLES)])
    qs = q + ts @ u.T / n
    null = ts @ d / n
    sd = float(np.sqrt((null ** 2).mean()))
    return {"a": a, "best": best, "n": n, "pivotal": float((d != 0).mean()), "gap": float(d.mean()), "shift": shift, "b": b,
            "z2": (shift / sd) ** 2 if sd > 1e-12 else None, "gain": float(qt[best] - qt[a]),
            "null_flip": float((qs.max(axis=1) > qs[:, a] + 1e-12).mean()),
            "null_gain": float((qs.max(axis=1) - qs[:, a]).mean()), "ess": float(1.0 / (1.0 + (t ** 2).mean()))}


def _deal(d: int) -> list[dict]:
    from scenario.atlas import _state, in_plan_units
    from scenario.planner import Walt, situation_from_state
    pour, out = _G["pour"], []
    for p in np.flatnonzero(pour.deal == d):
        pos = pour.position(int(p))
        if not pos.plays or len(pos.actions) < 2:
            continue
        u = in_plan_units(pos, pos.outcomes)
        u = u if pos.sign > 0 else 1.0 - u
        state = _state(pos.hands, pos.bidder, pos.bid, pos.decl_id, pos.plays, pos.record)
        worlds = [tuple(int(h) for h in r) for r in pos.worlds]
        if _G["whole"] and len(worlds) >= 512:
            continue
        # A fresh reader each time: its caches are keyed on seat, hand and record, not on trumps or play order.
        w = np.asarray(Walt(_G["config"]).reading_likelihood(situation_from_state(state, pos.bid), worlds))
        r = compare(u, pos.sign * pos.outcomes.mean(axis=1), w, np.random.default_rng([7, int(p)]))
        r.update(deal=d, trick=len(pos.plays) // 4 + 1, whole=len(worlds) < 512, live=bool(np.ptp(u, axis=0).any()))
        if r["whole"]:
            real = tuple(h & ~pos.record.played for h in pos.hands)
            at = [i for i, x in enumerate(worlds) if x == real]
            if len(at) != 1:
                raise AssertionError(f"the real deal is listed {len(at)} times")
            r["real"] = float(u[r["best"], at[0]] - u[r["a"], at[0]])
            r["d_real"] = float(u[r["a"], at[0]] - u[r["b"], at[0]])
            r["real_rank"] = float((w < w[at[0]]).mean() + 0.5 * (w == w[at[0]]).mean())
        out.append(r)
    return out


def ci(rows: list[dict], f, n_boot: int = 2000) -> list[float]:
    """Mean of f over rows (None skipped), 95% bootstrap over deals."""
    by: dict = {}
    for r in rows:
        v = f(r)
        if v is not None:
            s = by.setdefault(r["deal"], [0.0, 0])
            s[0] += v
            s[1] += 1
    x = np.array(list(by.values()), float)
    if not len(x):
        return []
    s = x[np.random.default_rng(42).integers(0, len(x), (n_boot, len(x)))].sum(axis=1)
    m = s[:, 0] / s[:, 1]
    return [round(float(v), 5) for v in (x[:, 0].sum() / x[:, 1].sum(), *np.percentile(m, [2.5, 97.5]))]


def slope(rows: list[dict], n_boot: int = 4000) -> list[float]:
    by: dict = {}
    for r in rows:
        s = by.setdefault(r["deal"], [0.0, 0.0])
        s[0] += r["shift"] * (r["d_real"] - r["gap"])
        s[1] += r["shift"] ** 2
    x = np.array(list(by.values()), float)
    s = x[np.random.default_rng(42).integers(0, len(x), (n_boot, len(x)))].sum(axis=1)
    m = s[:, 0] / s[:, 1]
    return [round(float(v), 4) for v in (x[:, 0].sum() / x[:, 1].sum(), *np.percentile(m, [2.5, 97.5]))]


def summarize(rows: list[dict]) -> dict:
    live = [r for r in rows if r["live"]]

    def block(rs):
        flips = [r for r in rs if r["best"] != r["a"]]
        whole = [r for r in rs if r["whole"]]
        return {"positions": len(rs), "median_pivotal": float(np.median([r["pivotal"] for r in rs])),
                "median_ess": float(np.median([r["ess"] for r in rs])),
                "z2": ci(rs, lambda r: r["z2"]), "flip": ci(rs, lambda r: float(r["best"] != r["a"])),
                "null_flip": ci(rs, lambda r: r["null_flip"]), "gain": ci(rs, lambda r: r["gain"]),
                "excess_gain": ci(rs, lambda r: r["gain"] - r["null_gain"]), "whole": len(whole),
                "slope": slope(whole) if whole else [],
                "real_rank": ci(whole, lambda r: r["real_rank"]), "whole_flips": sum(r["whole"] for r in flips),
                "real_better": sum(r.get("real", 0) > 0 for r in flips), "real_worse": sum(r.get("real", 0) < 0 for r in flips),
                "real_per_flip": ci([r for r in flips if r["whole"]], lambda r: r["real"])}
    return {"positions": len(rows), "live": len(live), "all": block(live),
            "by_trick": {t: block(rs) for t in range(1, 8) if (rs := [r for r in live if r["trick"] == t])}}


def main() -> None:
    from arena.walt_play import parse_walt_spec
    from scenario.atlas import load
    from scenario.reads_plays import specs
    ap = argparse.ArgumentParser()
    ap.add_argument("--pour", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deals", type=int, default=0)
    ap.add_argument("--whole", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    _G["whole"] = a.whole
    _G["pour"] = load(a.pour)
    _G["config"] = parse_walt_spec(specs(a.net, "uniform", EPS)).walt.config
    deals = list(range(a.deals or len(_G["pour"].hands)))
    with mp.get_context("fork").Pool(a.jobs) as pool:
        rows = [r for rs in pool.imap_unordered(_deal, deals, chunksize=1) for r in rs]
    rows.sort(key=lambda r: (r["deal"], r["trick"]))
    s = summarize(rows)
    with open(a.out, "w") as f:
        json.dump({"pour": a.pour, "net": a.net, "eps": EPS, "summary": s, "rows": rows}, f)
    print(json.dumps(s, indent=1), f"\n{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
