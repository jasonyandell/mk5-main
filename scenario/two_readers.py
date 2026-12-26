# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Aim or trivia? Two readers of the same plays, graded on the same deals.

*soft* weighs a world by Zeb's field net's softened set (`scenario.reads_soft`).
*gus* weighs it by April's Gus v3 policy, mixed with 5% uniform, which named 3.6
points more hidden dominoes than the rules on Gus's own games
([[gus-clean-deck-2026-12-26]]). Gus is used only as a model of the other seats'
choices. Every value is the plan's own outcome, one plan per cell; none is a
perfect-information value.

Only whole fibers, so the real deal is listed. For each position (A, the runner-up
B, the gap d = u(A) - u(B), as in `scenario.two_tilts`):

  named   hidden dominoes whose holder is the reader's likeliest seat
  aim     (d_real - gap_uniform)^2 - (d_real - gap_reader)^2: how much better than
          the rules alone the reader forecasts the difference that decides
  value   u(reader's best) - u(A) on the real deal

PREREG, committed before the measured deals were read by gus.
  Data     pour_make_s1001_n512_d5000, all 5,000 deals (sized by a timing pilot
           on another pour), live whole-fiber positions. The players are two-rung
           Walt, so neither reader is a model of its own table.
  1        gus names more than the rules, interval above 0.
  2        gus names fewer than soft: it is a model of a different player.
  3        PRIMARY. aim, gus - soft, is below 0. A null is "no difference shown".
  4        gus's aim alone is above 0.
  Intervals are 95%, by bootstrap over deals.

    python -u -m scenario.two_readers --pour DIR --net NET.npz --gus ADAPTER.pt --deals N --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from scenario.two_tilts import EPS, ci

_G: dict = {}


def position(d: int) -> list[dict]:
    """The deal's live whole-fiber positions, with the soft reader's weights."""
    from scenario.atlas import _state, in_plan_units
    from scenario.planner import Walt, situation_from_state
    pour, out = _G["pour"], []
    for p in np.flatnonzero((pour.deal == d) & (pour.n_worlds < 512) & (pour.n_actions > 1)):
        pos = pour.position(int(p))
        u = in_plan_units(pos, pos.outcomes)
        u = u if pos.sign > 0 else 1.0 - u
        if not np.ptp(u, axis=0).any():
            continue
        worlds = [tuple(int(h) for h in r) for r in pos.worlds]
        real = tuple(h & ~pos.record.played for h in pos.hands)
        state = _state(pos.hands, pos.bidder, pos.bid, pos.decl_id, pos.plays, pos.record)
        w = np.asarray(Walt(_G["config"]).reading_likelihood(situation_from_state(state, pos.bid), worlds))
        out.append({"deal": d, "plays": pos.plays, "decl": pos.decl_id, "viewer": pos.viewer, "u": u,
                    "tie": pos.sign * pos.outcomes.mean(axis=1), "worlds": np.array(worlds, np.int64),
                    "real": worlds.index(real), "soft": w})
    return out


class Seat:
    """What the seat that made play j saw, in the form `gus.eval.clean_deck.play_chances` reads."""

    def __init__(self, plays, j: int, decl: int):
        import torch
        from forge.oracle.tables import can_follow, led_suit_for_lead_domino
        from gus.eval import clean_deck as g
        from gus.model import tokenize as tk
        self.player, self.tile = plays[j]
        before = list(plays[:j])
        rows = [(tk.CLS_TOKEN, tk.TYPE_CLS, tk.TRICK_NA, tk.POS_NA, tk.PLAYER_REL_NA),
                (tk.DECL_OFFSET + decl, tk.TYPE_DECL, tk.TRICK_NA, tk.POS_NA, tk.PLAYER_REL_NA)]
        rows += [(tk.PAD_TOKEN, tk.TYPE_MINE, tk.TRICK_NA, tk.POS_NA, 0)] * 7
        rows += [(t, tk.TYPE_PLAY, k // 4, k % 4, (s - self.player) % 4) for k, (s, t) in enumerate(before)]
        rows += [tk._pad_slot()] * (tk.SEQ_LEN - len(rows))
        self.tokens = torch.tensor(rows, dtype=torch.long)
        self.voids = g.voids_feature_vector(before, decl, self.player)
        self.gone = np.zeros(g.N_DOMINOES + 1, dtype=bool)
        self.gone[[t for s, t in before if s == self.player]] = True
        self.follows = np.zeros(g.N_DOMINOES, dtype=bool)
        if j % 4:
            led = led_suit_for_lead_domino(plays[j - j % 4][1], decl)
            self.follows[:] = [can_follow(t, led, decl) for t in range(g.N_DOMINOES)]
        self.rows = g.Seat.rows.__get__(self)


def read_gus(batch: list[dict], model, is_voids: bool, device: str) -> None:
    """Add gus's weights to each position: the product over the other seats' plays."""
    from gus.eval.clean_deck import play_chances
    seats, index, keys, at = [], {}, [], []
    for r in batch:
        plays = r["plays"]
        mine = [sum(1 << t for s, t in plays if s == q) for q in range(4)]
        for j, (s, _) in enumerate(plays):
            if s == r["viewer"]:
                continue
            k = (r["deal"], j)
            if k not in index:
                index[k] = len(seats)
                seats.append(Seat(plays, j, r["decl"]))
            keys.append((np.int64(index[k]) << 28) | r["worlds"][:, s] | mine[s])
            at.append(r)
    uniq, back = np.unique(np.concatenate(keys), return_inverse=True)
    p = play_chances(model, is_voids, seats, uniq >> 28, uniq & ((1 << 28) - 1), device)
    _G["p"] = _G.get("p", []) + [p]
    logp, a = np.log(p)[back], 0
    for r in batch:
        r["log"] = np.zeros(len(r["worlds"]))
    for r, k in zip(at, keys):
        r["log"] += logp[a:a + len(k)]
        a += len(k)
    for r in batch:
        r["gus"] = np.exp(r["log"] - r["log"].max())


def grade(r: dict) -> dict:
    u, real, n = r["u"], r["real"], len(r["worlds"])
    q = u.mean(axis=1)
    order = np.lexsort((-r["tie"], -q))
    a, b = int(order[0]), int(order[1])
    d = u[a] - u[b]
    other = [s for s in range(4) if s != r["viewer"]]
    held = (r["worlds"][:, other, None] >> np.arange(28)) & 1            # [W, 3, 28]
    hidden = held[real].any(axis=0)
    out = {"deal": r["deal"], "trick": len(r["plays"]) // 4 + 1, "hidden": int(hidden.sum())}
    for name, w in (("rules", np.ones(n)), ("soft", r["soft"]), ("gus", r["gus"])):
        w = w / w.sum()
        qt = u @ w
        best = a if qt[a] >= qt.max() - 1e-12 else int(np.argmax(qt))
        guess = np.tensordot(w, held, 1).argmax(axis=0)
        out[name] = {"named": float((guess == held[real].argmax(axis=0))[hidden].mean()),
                     "err": float((d[real] - d @ w) ** 2), "shift": float(d @ w - d.mean()),
                     "miss": float(d[real] - d.mean()), "value": float(u[best, real] - u[a, real]), "flip": best != a}
    return out


def main() -> None:
    from arena.walt_play import parse_walt_spec
    from scenario.atlas import load
    from scenario.reads_plays import specs
    ap = argparse.ArgumentParser()
    for x in ("--pour", "--net", "--gus", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--deals", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    t0 = time.time()
    _G["pour"] = load(a.pour)
    _G["config"] = parse_walt_spec(specs(a.net, "uniform", EPS)).walt.config
    with mp.get_context("fork").Pool(a.jobs) as pool:
        by_deal = [rs for rs in pool.imap(position, range(a.deals), chunksize=8) if rs]
    t1 = time.time()
    from gus.model.load import load_student
    model, is_voids = load_student(a.gus, a.device)
    rows = []
    for i in range(0, len(by_deal), 50):
        batch = [r for rs in by_deal[i:i + 50] for r in rs]
        read_gus(batch, model, is_voids, a.device)
        rows += [grade(r) for r in batch]
    p = np.concatenate(_G["p"])
    s: dict = {"deals": len(by_deal), "positions": len(rows), "gus_plays_scored": len(p)}
    for name in ("rules", "soft", "gus"):
        s[name] = {"named": ci(rows, lambda r: r[name]["named"])}
        if name != "rules":
            s[name] |= {"named_minus_rules": ci(rows, lambda r: r[name]["named"] - r["rules"]["named"]),
                        "aim": ci(rows, lambda r: r["rules"]["err"] - r[name]["err"]),
                        "value": ci(rows, lambda r: r[name]["value"]), "flip": ci(rows, lambda r: float(r[name]["flip"])),
                        "better": sum(r[name]["value"] > 0 for r in rows), "worse": sum(r[name]["value"] < 0 for r in rows),
                        "slope": sum(r[name]["shift"] * r[name]["miss"] for r in rows) / sum(r[name]["shift"] ** 2 for r in rows)}
    s["gus_minus_soft"] = {"named": ci(rows, lambda r: r["gus"]["named"] - r["soft"]["named"]),
                           "aim": ci(rows, lambda r: r["soft"]["err"] - r["gus"]["err"]),
                           "value": ci(rows, lambda r: r["gus"]["value"] - r["soft"]["value"])}
    with open(a.out, "w") as f:
        json.dump({"summary": s, "rows": rows}, f)
    print(json.dumps(s, indent=1), f"\nsoft {t1 - t0:.1f}s, gus {time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
