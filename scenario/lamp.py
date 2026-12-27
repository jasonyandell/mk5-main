# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The lamp: glance, ask "what could change my mind?", then play or dig.

The explorer is deployed Zeb's plan (`scenario.small_n.player`) at n0 worlds. From
the glance it estimates the *value of computation*, what a better look is expected
to gain. For the best move A against each rival B, with gap g and standard error s
of the paired outcome difference over the glance's worlds,

    voc = max over B of  s * phi(g/s) - g * Phi(-g/s),

the expected amount by which B really beats A if the true gap is Normal(g, s). The
share of worlds that separate A and B is smoothed by one world, so agreement in a
small glance is not certainty. If voc exceeds a threshold it plans again at n1
worlds. This is the classic rule of metareasoning (Russell and Wefald), not new.

Cost is worlds planned: n0, plus n1 when it digs. Planner time is close to linear
in worlds. Values are the plan's own; none is a perfect-information value.

PREREG, stage 1 (decisions), committed before any measured position was planned.
  Positions  about 1,000, every k-th live choice of pour_s20001_margin_d50k; even
             deals tune the thresholds, odd deals score. Four planner seeds each.
  Judge      the mean q of four other seeds at 1,024 worlds. Regret is the judge's
             best move's value less the chosen move's, in make probability.
  Budget     64 worlds a decision on average, on the tuning half.
  Arms       fixed 64; glance 16 or 32, dig 160 or 512, by voc; the same by
             unsureness alone (g/s) and by coin. The (n0, n1) pair is chosen on
             the tuning half by voc.
  1  PRIMARY voc regret - fixed-64 regret < 0 on the scoring half.
  2  voc digs better than a coin at the same spend.
  3  voc beats unsureness alone: a coin flip between two equal moves is unsure and
     worth nothing.
  If 1 fails the arena run is not made. Intervals: 95% bootstrap over deals.

    python -u -m scenario.lamp map --pour DIR --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

NS, SEEDS, JUDGES, JUDGE_N = (16, 32, 64, 160, 512), (0, 1, 2, 3), (101, 102, 103, 104), 1024
BUDGET = 64


def _phi(z):
    return np.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def _cdf(z):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(z) / math.sqrt(2)))


def glance(outcomes: dict[int, tuple], weights, tile: int, line: int, sign: int) -> tuple[float, float]:
    """(voc, unsureness) of an analysis whose move is `tile`. A world succeeds for
    the bidders at a final margin of at least `line`; `sign` is -1 for a defender."""
    tiles = [t for t in outcomes if t != tile]
    u = sign * (np.array([outcomes[tile]] + [outcomes[t] for t in tiles]) >= line).astype(float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    n = 1.0 / float((w ** 2).sum())
    d = u[0] - u[1:]
    g = d @ w
    share = ((d != 0) @ w * n + 1.0) / (n + 2.0)
    s = np.sqrt(np.maximum(share - g ** 2, share / n) / n)
    z = np.maximum(g, 0.0) / s
    return float((s * _phi(z) - np.maximum(g, 0.0) * _cdf(-z)).max()), float(-z.min())


def make_line(bid: int) -> int:
    from scenario.planner import HAND_TOTAL
    return 2 * bid - HAND_TOTAL


def measure(pour_dir: str, want: int) -> list[dict]:
    from scenario.atlas import _state, load
    from scenario.rules import tiles_of
    from scenario.small_n import player
    pour = load(pour_dir)
    live = np.flatnonzero(pour.n_actions > 1)
    ps = [pour.position(int(i)) for i in live[:: max(1, len(live) // want)]]
    states = [_state(tuple(tuple(tiles_of(h)) for h in p.hands), p.bidder, p.bid, p.decl_id, p.plays, p.record) for p in ps]
    bids = [p.bid for p in ps]
    judge = np.zeros((len(JUDGES), len(ps)), object)
    for j, s in enumerate(JUDGES):
        for i, (_, q) in enumerate(player(JUDGE_N, s).walt.decide_batch(states, bids)):
            judge[j, i] = q
    rows = [{"deal": p.deal, "trick": len(p.plays) // 4 + 1, "looks": {}} for p in ps]
    for r, p, js in zip(rows, ps, judge.T):
        q = {t: p.sign * float(np.mean([x[t] for x in js])) for t in js[0]}
        r["regret"] = {t: max(q.values()) - v for t, v in q.items()}
    for n in NS:
        for s in SEEDS:
            for r, p, a in zip(rows, ps, player(n, s).walt.analyze_batch(states, bids)):
                voc, unsure = glance(a.outcomes, a.weights, a.tile, make_line(p.bid), p.sign)
                r["looks"][f"{n}/{s}"] = [r["regret"][a.tile], voc, unsure]
    for r in rows:
        r["regret"] = {str(t): v for t, v in r["regret"].items()}
    return rows


def grid(rows: list[dict], n: int) -> np.ndarray:
    """[P, S, 3]: regret, voc and unsureness of the look at n worlds."""
    return np.array([[r["looks"][f"{n}/{s}"] for s in SEEDS] for r in rows])


def dig(rows, n0, n1, rule, cut):
    a, b = grid(rows, n0), grid(rows, n1)
    if rule == "coin":
        return cut * b[..., 0] + (1 - cut) * a[..., 0], np.full(a.shape[:2], n0 + cut * n1)
    go = a[..., 1 if rule == "voc" else 2] > cut
    return np.where(go, b[..., 0], a[..., 0]), n0 + go * float(n1)


def threshold(rows, n0, n1, rule):
    share = (BUDGET - n0) / n1
    if rule == "coin":
        return share
    return float(np.quantile(grid(rows, n0)[..., 1 if rule == "voc" else 2], 1 - share))


def boot(x: np.ndarray, deals: np.ndarray) -> list[float]:
    _, c = np.unique(deals, return_inverse=True)
    s, k = np.bincount(c, x), np.bincount(c)
    i = np.random.default_rng(42).integers(0, len(s), (4000, len(s)))
    m = s[i].sum(1) / k[i].sum(1)
    return [round(float(v), 5) for v in (x.mean(), *np.percentile(m, [2.5, 97.5]))]


def report(rows: list[dict]) -> dict:
    tune, test = [r for r in rows if r["deal"] % 2 == 0], [r for r in rows if r["deal"] % 2]
    deals = np.array([r["deal"] for r in test])
    out: dict = {"tune": len(tune), "test": len(test), "fixed": {n: boot(grid(test, n)[..., 0].mean(1), deals) for n in NS}}
    pairs = [(a, b) for a in (16, 32) for b in (160, 512)]
    score = {p: float(dig(tune, *p, "voc", threshold(tune, *p, "voc"))[0].mean()) for p in pairs}
    out["tuning"] = {f"{a}->{b}": v for (a, b), v in score.items()}
    n0, n1 = min(score, key=score.get)
    fixed = grid(test, BUDGET)[..., 0].mean(1)
    out["pair"], got = [n0, n1], {}
    for rule in ("voc", "unsure", "coin"):
        cut = threshold(tune, n0, n1, rule)
        reg, cost = dig(test, n0, n1, rule, cut)
        got[rule] = reg.mean(1)
        out[rule] = {"cut": cut, "cost": float(cost.mean()), "regret": boot(got[rule], deals), "minus_fixed": boot(got[rule] - fixed, deals)}
    out["voc_minus_coin"] = boot(got["voc"] - got["coin"], deals)
    out["voc_minus_unsure"] = boot(got["voc"] - got["unsure"], deals)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("map")
    p.add_argument("--pour", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--positions", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    rows = measure(a.pour, a.positions)
    s = report(rows)
    with open(a.out, "w") as f:
        json.dump({"summary": s, "rows": rows}, f)
    print(json.dumps(s, indent=1), f"\n{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
