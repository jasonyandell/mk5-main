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
new. Cost is worlds planned, which is not time (stage 3). Values are the plan's own;
none is a perfect-information value.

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

STAGE 2 PASSED (commit 94531bb4; 6,172 positions, 3,723 deals): the explorer's edge
+0.00046 [+0.00023, +0.00069]; over the coin +0.00126 [+0.00107, +0.00146]; over the
schedule +0.00049 [+0.00025, +0.00073]. It spent 50.7 worlds a live decision.

PREREG, stage 3 (games), committed before any measured batch; seed 6000 is a pilot.
  Clock    worlds are not time. Reading the plays before the first world is over half of
           Zeb's time at 60 worlds, and a dig pays for it again. On one core, 437
           positions: fixed 60 takes 5.3 s, 96 takes 6.7, 128 takes 7.8; the explorer
           takes 7.1, the time of a fixed 106. (Reading once would make it about 80.)
  Players  the explorer (planner seed 2) against the same Zeb at a fixed size, twice:
           `worlds`, at 60, whose mean worlds matched the explorer's in stage 2; and
           `clock`, at 106. Both bid by the arena's rule. Games to 7 marks, mirrored:
           each pair plays the same deals from both sides. `control` is the fixed 60 at
           planner seed 1 against itself.
  1  PRIMARY at equal worlds the explorer's marks per game > 0.
  2  at equal time it loses, < 0: stage 2 already puts a fixed 96 ahead of it.
  Report   the worlds and planner seconds per live decision each side really spent.
  Size     stage 2's edge is worth about 0.1 marks a game by the known price of worlds
           (64 against 160 costs 0.35). At a pair SD near 1.4 that needs about 1,600
           pairs for 80% power, so each match has 2,000 pairs; the control has 500.
           Every batch runs before any effect is read; no top-up. 95% bootstrap over pairs.

STAGE 3 (commit d075dc8e; every batch ran). 1 NOT SHOWN: equal worlds +0.062
[-0.004, +0.127] marks a game. 2 HELD: equal time -0.109 [-0.169, -0.046]. Control
+0.050 [-0.081, +0.183]. The rule is not adopted: fixed effort is better by the clock.

    python -u -m scenario.lamp play --arm worlds|clock|control --seed S --out DIR
    python -u -m scenario.lamp games --out DIR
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
EQUAL, CLOCK, PAIRS = 60, 106, 100
MATCHES = {"worlds": range(7701, 7721), "clock": range(7721, 7741), "control": range(7801, 7806)}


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


class Meter:
    """The plan at a fixed `worlds`, as an arena play policy that meters its own cost."""

    def __init__(self, worlds: int, seed: int):
        from scenario.small_n import player
        self.name, self.look = f"fixed {worlds}/{seed}", player(worlds, seed).walt.analyze_batch
        self.live = self.worlds = 0
        self.seconds = 0.0

    def think(self, states, bids) -> list:
        """The tile to play in each state."""
        looks = self.look(states, bids)
        self.live += sum(len(a.outcomes) > 1 for a in looks)
        self.worlds += sum(len(a.worlds) for a in looks)
        return [a.tile for a in looks]

    def choose(self, states, bid_values, marks=None, marks_to_win=7, auctions=None) -> list[int]:
        from arena.walt_play import contract_points
        t0 = time.time()
        tiles = self.think(states, [contract_points(int(b)) for b in bid_values])
        self.seconds += time.time() - t0
        return [list(s.hands[(s.trick_leader + len(s.current_trick)) % 4]).index(t) for s, t in zip(states, tiles)]

    def spent(self) -> dict:
        return {"live": self.live, "worlds": self.worlds, "seconds": self.seconds}

    def __repr__(self) -> str:
        return f"Meter({self.name})"


class Explorer(Meter):
    """Glance, ask what could change its mind, then play or dig."""

    def __init__(self, seed: int):
        from scenario.small_n import player
        super().__init__(GLANCE, seed)
        self.name, self.dig, self.digs = f"explorer/{seed}", player(DIG, DIG_SEED + seed).walt.analyze_batch, 0

    def think(self, states, bids) -> list:
        looks = self.look(states, bids)
        self.live += sum(len(a.outcomes) > 1 for a in looks)
        self.worlds += sum(len(a.worlds) for a in looks)
        tiles = [a.tile for a in looks]
        signs = [1 if (s.trick_leader + len(s.current_trick) - s.bidder) % 2 == 0 else -1 for s in states]
        go = [i for i, a in enumerate(looks) if voc(a, bids[i], signs[i]) > CUT]
        if go:
            for i, b in zip(go, self.dig([states[i] for i in go], [bids[i] for i in go])):
                tiles[i] = pooled(looks[i], b, signs[i])
                self.worlds += len(b.worlds)
        self.digs += len(go)
        return tiles

    def spent(self) -> dict:
        return {**super().spent(), "digs": self.digs}


def play(arm: str, seed: int, pairs: int, out: str) -> dict:
    """One batch of mirrored game pairs, written to out/<arm>-<seed>.json."""
    from pathlib import Path

    from arena.bidders import HeuristicBidder
    from arena.engine import ArenaConfig
    from arena.match import run_match
    a, b = Meter(EQUAL, 1) if arm == "control" else Explorer(2), Meter(CLOCK if arm == "clock" else EQUAL, 0)
    t0 = time.time()
    r = run_match(bid_a=HeuristicBidder(), bid_b=HeuristicBidder(), play_a=a, play_b=b,
                  n_games=2 * pairs, cfg=ArenaConfig(base_seed=seed), fast_batching=True)
    margin: dict[int, list] = {}
    for g in r.games:
        margin.setdefault(g.game_idx, []).append([g.a_marks - g.b_marks, int(g.a_won)])
    assert len(margin) == pairs and all(len(v) == 2 for v in margin.values())
    got = {"arm": arm, "seed": seed, "wall_s": round(time.time() - t0, 1), "a": a.spent(), "b": b.spent(),
           "pairs": [np.mean(v, 0).tolist() for v in margin.values()]}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{arm}-{seed}.json").write_text(json.dumps(got) + "\n")
    return got


def games(out: str) -> dict:
    """The registered read, once every batch is in."""
    from pathlib import Path
    res = {}
    for arm, seeds in MATCHES.items():
        runs = [json.loads((Path(out) / f"{arm}-{s}.json").read_text()) for s in seeds]
        x = np.array([p for r in runs for p in r["pairs"]])
        i = np.random.default_rng(42).integers(0, len(x), (10_000, len(x)))
        lo, hi = np.percentile(x[i].mean(1), [2.5, 97.5], axis=0)
        res[arm] = {"pairs": len(x), "marks_per_game": [round(float(v), 4) for v in (x[:, 0].mean(), lo[0], hi[0])],
                    "games_won": [round(float(v), 4) for v in (x[:, 1].mean(), lo[1], hi[1])], "sd": round(float(x[:, 0].std()), 2)}
        for side in "ab":
            tot = {k: sum(r[side][k] for r in runs) for k in runs[0][side]}
            res[arm][side] = {"worlds_per_choice": round(tot["worlds"] / tot["live"], 2),
                              "ms_per_choice": round(1000 * tot["seconds"] / tot["live"], 3),
                              "dug": round(tot.get("digs", 0) / tot["live"], 4)}
    return res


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
    p = sub.add_parser("play")
    p.add_argument("--arm", choices=tuple(MATCHES), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--pairs", type=int, default=PAIRS)
    p.add_argument("--out", required=True)
    p = sub.add_parser("games")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "games":
        print(json.dumps(games(a.out), indent=1))
        return
    if a.cmd == "play":
        r = play(a.arm, a.seed, a.pairs, a.out)
        print(a.arm, a.seed, r["wall_s"], "s", {k: round(r[k]["worlds"] / r[k]["live"], 1) for k in "ab"}, flush=True)
        return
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
