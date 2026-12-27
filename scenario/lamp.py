# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The lamp: glance, ask "what could change my mind?", then play or dig.

The explorer is deployed Zeb's plan (`scenario.small_n.player`) at GLANCE worlds.
If the glance enumerated every deal still possible there is nothing left to learn
and it plays. Otherwise it estimates the *value of computation*: for its move A
against each rival B, with gap g in make probability and s the spread that DIG more
worlds are expected to put on that gap,

    voc = max over B of  s * phi(g/s) - g * Phi(-g/s).

If voc exceeds CUT it plans DIG fresh worlds and plays the move with the best q over
both looks. The rule is the classic one of metareasoning (Russell and Wefald), not
new. Cost is worlds planned; planner time is close to linear in worlds. Values are
the plan's own; none is a perfect-information value.

STAGE 1 (commit 2228863d) FAILED as sealed: regret 0.0013 [0.0007, 0.0020] worse than
a fixed 64. Two faults: the rule dug where the glance had already seen every deal,
and a dig threw the glance away. Those 200 deals became practice; the rule below was
picked there from 60 variants, so its practice edge (about 0.0004) is suspect.

PREREG, stage 2, committed before any of its positions was planned.
  Positions  about 6,000, every k-th live choice of atlas/pour_make_s1001_n512_d5000.
             Two planner seeds each. Nothing is tuned: GLANCE, DIG, SMOOTH, CUT and
             SCHEDULE are frozen below.
  Judge      the mean q of four other seeds at 1,024 worlds. Regret is the judge's
             best move's value less the chosen move's, in make probability.
  Edge       the regret of fixed effort at the same mean cost (a line between fixed
             32, 64 and 96) less the policy's regret. Above zero beats fixed effort.
  1  PRIMARY the explorer's edge > 0.
  2  its edge exceeds a coin's that digs equally often, among the glances that have
     not seen every deal. This is what the question itself is worth.
  3  its edge exceeds that of SCHEDULE, a size per trick that never glances.
  Only if 1 holds is it played in the arena. 95% bootstrap over deals.

    python -u -m scenario.lamp decide --pour DIR --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

GLANCE, DIG, SMOOTH, CUT = 32, 96, 0.25, 0.0065
SCHEDULE = {1: 64, 2: 96, 3: 64, 4: 32, 5: 64, 6: 32, 7: 32}
FIXED, SEEDS, JUDGES, JUDGE_N, CHUNK = (32, 64, 96), (0, 1), (101, 102, 103, 104), 1024, 500
DIG_SEED = 50


def make_line(bid: int) -> int:
    """The final margin at which the bidders make `bid`."""
    from scenario.planner import HAND_TOTAL
    return 2 * bid - HAND_TOTAL


def voc(a, bid: int, sign: int) -> float:
    """What DIG more worlds could be worth after the glance `a`; `sign` is -1 for a defender."""
    n = len(a.worlds)
    if n < GLANCE or len(a.outcomes) < 2:
        return 0.0
    rivals = [t for t in a.outcomes if t != a.tile]
    made = np.array([a.outcomes[t] for t in [a.tile, *rivals]]) >= make_line(bid)
    share = ((made[0] != made[1:]).sum(1) + SMOOTH) / (n + 2 * SMOOTH)
    best = 0.0
    for b, p in zip(rivals, share):
        g = max(sign * (a.q[a.tile] - a.q[b]), 0.0)
        s = math.sqrt(max(p - g * g, p / n) / n * DIG / (GLANCE + DIG))
        z = g / s
        best = max(best, s * math.exp(-z * z / 2) / math.sqrt(2 * math.pi) - g * 0.5 * math.erfc(z / math.sqrt(2)))
    return best


def pooled(a, b, sign: int) -> int:
    """The best move over the glance `a` and the dig `b`; a tie goes to the dig's move."""
    q = {t: sign * (GLANCE * a.q[t] + DIG * b.q[t]) / (GLANCE + DIG) for t in b.q}
    top = max(q.values())
    return b.tile if q[b.tile] >= top - 1e-9 else max(q, key=q.get)


def measure(pour_dir: str, want: int) -> list[dict]:
    from scenario.atlas import _state, load
    from scenario.rules import tiles_of
    from scenario.small_n import player
    pour = load(pour_dir)
    live = np.flatnonzero(pour.n_actions > 1)
    live = live[:: max(1, len(live) // want)]
    rows: list[dict] = []
    for lo in range(0, len(live), CHUNK):
        ps = [pour.position(int(i)) for i in live[lo:lo + CHUNK]]
        states = [_state(tuple(tuple(tiles_of(h)) for h in p.hands), p.bidder, p.bid, p.decl_id, p.plays, p.record) for p in ps]
        bids = [p.bid for p in ps]

        def look(n, s):
            return player(n, s).walt.analyze_batch(states, bids)

        judge = [[q for _, q in player(JUDGE_N, s).walt.decide_batch(states, bids)] for s in JUDGES]
        looks = {(n, s): look(n, s) for n in FIXED for s in SEEDS}
        digs = {s: look(DIG, DIG_SEED + s) for s in SEEDS}
        for i, p in enumerate(ps):
            q = {t: p.sign * float(np.mean([j[i][t] for j in judge])) for t in judge[0][i]}
            regret = {t: max(q.values()) - v for t, v in q.items()}
            r = {"deal": p.deal, "trick": len(p.plays) // 4 + 1, "seeds": []}
            for s in SEEDS:
                a, b = looks[GLANCE, s][i], digs[s][i]
                r["seeds"].append({
                    "fixed": [[regret[looks[n, s][i].tile], len(looks[n, s][i].worlds)] for n in FIXED],
                    "voc": voc(a, p.bid, p.sign), "open": len(a.worlds) == GLANCE,
                    "dig": [regret[pooled(a, b, p.sign)], len(b.worlds)]})
            rows.append(r)
        print(f"{len(rows)} positions", flush=True)
    return rows


def report(rows: list[dict]) -> dict:
    cells = [(r, c) for r in rows for c in r["seeds"]]
    fixed = np.array([c["fixed"] for _, c in cells], float)             # [cell, size, (regret, cost)]
    dig = np.array([c["dig"] for _, c in cells], float)
    unseen = np.array([c["open"] for _, c in cells])
    go = np.array([c["voc"] for _, c in cells]) > CUT
    at = np.array([FIXED.index(SCHEDULE[r["trick"]]) for r, _ in cells])
    glance = fixed[:, FIXED.index(GLANCE)]
    p = go.sum() / unseen.sum()                                         # the coin digs equally often
    arms = {"explorer": glance + go[:, None] * np.c_[dig[:, 0] - glance[:, 0], dig[:, 1]],
            "coin": glance + (p * unseen)[:, None] * np.c_[dig[:, 0] - glance[:, 0], dig[:, 1]],
            "schedule": fixed[np.arange(len(at)), at]}
    _, code = np.unique([r["deal"] for r, _ in cells], return_inverse=True)
    k = code.max() + 1
    stack = np.concatenate([fixed.reshape(len(fixed), -1), *arms.values(), np.ones((len(fixed), 1))], 1)
    sums = np.stack([np.bincount(code, c, k) for c in stack.T], 1)

    def edges(total):
        m = total[:-1] / total[-1]
        f, rest = m[: 2 * len(FIXED)].reshape(-1, 2), m[2 * len(FIXED):].reshape(-1, 2)
        e = [np.interp(c, f[:, 1], f[:, 0]) - r for r, c in rest]
        return [*e, e[0] - e[1], e[0] - e[2]]

    rng = np.random.default_rng(42)
    draws = np.array([edges(sums[rng.integers(0, k, k)].sum(0)) for _ in range(4000)])
    names = [*(f"{a}_edge" for a in arms), "explorer_minus_coin", "explorer_minus_schedule"]
    out = {"positions": len(rows), "deals": int(k), "dug": round(float(go.mean()), 4),
           "fixed": {n: fixed[:, i].mean(0).round(5).tolist() for i, n in enumerate(FIXED)},
           **{a: v.mean(0).round(5).tolist() for a, v in arms.items()}}
    for i, n in enumerate(names):
        out[n] = [round(float(x), 5) for x in (edges(sums.sum(0))[i], *np.percentile(draws[:, i], [2.5, 97.5]))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("decide")
    p.add_argument("--pour", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--positions", type=int, default=6000)
    a = ap.parse_args()
    t0 = time.time()
    rows = measure(a.pour, a.positions)
    s = report(rows)
    with open(a.out, "w") as f:
        json.dump({"summary": s, "rows": rows}, f)
    for k, v in s.items():
        print(k, v)
    print(f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
