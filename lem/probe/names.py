# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Names that can lose: grade a unit's name by what it predicts.

A blind writer sees only a unit's name. It writes positions (`compile_position`) that should
drive the unit, near misses that should not, and distant ones; and it writes the name as a
predicate (`Facts.eval`) that is then read on every held-out row. The net scores both.
`CONTROLS` are made-up units whose rule we wrote; the ruler must name them before it is read. A
name's chance level is what the other units' names score on the same unit. `Facts.show`
prints a row for whoever writes the names.

Everything is in the net's own frame, where trump is always the sixes (`scenario.field.canon`);
written positions therefore declare sixes, and say which pip was trump before the
renaming (`trump`) to choose which tiles are count. Only the viewer's information is ever read.
"""
from __future__ import annotations

import ast
from dataclasses import replace

import numpy as np

from forge.oracle.tables import DOMINO_HIGH, DOMINO_LOW
from scenario.field import CANON, N_FEATURES_OF, OFFSET, features
from scenario.record import Record
from scenario.rules import N_TILES, mask_of, rules_for

SIXES = 6
SEATS = {"left": 1, "partner": 2, "right": 3}
TILE = {f"{DOMINO_HIGH[t]}-{DOMINO_LOW[t]}": t for t in range(N_TILES)}
RULES = rules_for(SIXES)
# The sixes game with the count tiles of a game where `d` was trump, renamed: one of seven layouts.
RENAMED = {d: replace(RULES, count=tuple(rules_for(d).count[canon.index(t)] for t in range(N_TILES))) for d, canon in CANON.items()}
SUIT = [[t for t in range(N_TILES) if RULES.follow_bits[s if s < 6 else 7] >> t & 1] for s in range(7)]


def tile_id(name: str) -> int:
    a, b = sorted((int(p) for p in name.split("-")), reverse=True)
    return TILE[f"{a}-{b}"]


def compile_position(p: dict) -> np.ndarray:
    """A written position as a field-v2 feature row. Raises ValueError where 42 forbids it.

    `hand`: my tiles. `trick`: the open trick in play order (the last tile is the right
    opponent's). `earlier`: every tile of the finished tricks. `voids`: seat -> suits shown
    out. `bid`, `we_bid`, `us`: the contract, whose it is, and my side's points so far.
    `trump`: the pip that was trump before it was renamed to 6 (6 if absent); it sets the count tiles.
    """
    try:
        hand, trick, earlier = ([tile_id(t) for t in p.get(k, [])] for k in ("hand", "trick", "earlier"))
        voids = {SEATS[s]: [int(v) for v in vs] for s, vs in p.get("voids", {}).items()}
        bid, we_bid, us = int(p["bid"]), bool(p["we_bid"]), int(p["us"])
        rules = RENAMED[int(p.get("trump", SIXES))]
    except (KeyError, ValueError, AttributeError, TypeError) as e:
        raise ValueError(f"cannot read the position: {e!r}") from e
    every = hand + trick + earlier
    if len(set(every)) != len(every):
        raise ValueError("a tile appears twice")
    if len(earlier) % 4 or len(trick) > 3:
        raise ValueError(f"earlier tiles come in fours and the open trick has 0 to 3 (got {len(earlier)}, {len(trick)})")
    if len(hand) != 7 - len(earlier) // 4:
        raise ValueError(f"after {len(earlier) // 4} tricks a hand has {7 - len(earlier) // 4} tiles, not {len(hand)}")
    if not 30 <= bid <= 42:
        raise ValueError("a bid is 30 to 42")
    total = len(earlier) // 4 + sum(rules.count[t] for t in earlier)
    if not 0 <= us <= total:
        raise ValueError(f"the finished tricks hold {total} points, so us must be 0 to {total}, not {us}")
    if any(not 0 <= s <= 6 for vs in voids.values() for s in vs):
        raise ValueError("a suit is 0 to 6")
    if not earlier and any(voids.values()):
        raise ValueError("no void can be shown before a trick is finished")
    n, forbid = len(trick), [0, 0, 0, 0]
    for seat, suits in voids.items():
        for s in suits:
            forbid[seat] |= mask_of(SUIT[s])
    for i, t in enumerate(trick):
        seat = (i - n) % 4
        if forbid[seat] >> t & 1:
            raise ValueError("a seat played a suit it is shown out of")
        if not RULES.follows(t, trick[0]):
            forbid[seat] |= RULES.follow_bits[RULES.led_suit[trick[0]]]
    rec = Record(mask_of(earlier + trick), -n % 4, tuple(trick), (us, total - us), tuple(forbid))
    x = np.zeros(N_FEATURES_OF["field-v2"], np.uint8)
    x[features(rules, 0, mask_of(hand), rec, bid, 0 if we_bid else 1, "field-v2")] = 1
    return x


class Facts:
    """The words a written predicate may use, read off feature rows `x` ([N, F]).

    `words`: further yes/no columns by name (say, concepts of `lem.probe.concepts`), said `word("...")`.
    """

    def __init__(self, x: np.ndarray, words: dict[str, np.ndarray] | None = None):
        def block(k, w=N_TILES, at=0):
            return x[:, OFFSET[k] + at:OFFSET[k] + at + w].astype(bool)
        tiles = {"hand": block("hand"), "gone": block("gone"), "ten": block("count"), "five": block("count", at=N_TILES)}
        tiles |= {s: block("trick", at=(r - 1) * N_TILES) for s, r in SEATS.items()}
        void = {s: block("void", at=(r - 1) * N_TILES) for s, r in SEATS.items()}
        opened, win = block("open", 4), block("winning", 3)
        trick = tiles["left"] | tiles["partner"] | tiles["right"]
        points = 10 * tiles["ten"].astype(int) + 5 * tiles["five"].astype(int)
        leader = [tiles[s] & opened[:, [n]] for s, n in (("left", 3), ("partner", 2), ("right", 1))]
        led = leader[0] | leader[1] | leader[2]
        # a tile leads its high pip's suit; a six-tile leads trump
        high = np.array(DOMINO_HIGH)
        doubles = [TILE[f"{p}-{p}"] for p in range(7)]
        self.tiles, self.words = tiles, words or {}
        self.bid = 30 + block("bid", 13).argmax(1)
        self.names = {
            "lead": opened[:, 0], "second": opened[:, 1], "third": opened[:, 2], "last": opened[:, 3],
            "left_wins": win[:, 0], "partner_wins": win[:, 1], "right_wins": win[:, 2],
            "bidding": block("side", 1)[:, 0], "need": 2 * block("need", 21).sum(1), "slack": 2 * block("slack", 21).sum(1),
            "trick_no": 8 - tiles["hand"].sum(1), "doubles": tiles["hand"][:, doubles].sum(1),
            "count_in_hand": (points * tiles["hand"]).sum(1), "count_on_trick": (points * trick).sum(1),
        }
        self.calls = {
            "n_hand": lambda s: tiles["hand"][:, SUIT[s]].sum(1), "n_gone": lambda s: tiles["gone"][:, SUIT[s]].sum(1),
            "n_trick": lambda s: trick[:, SUIT[s]].sum(1), "led": lambda s: led[:, high == s].any(1),
            "void_left": lambda s: void["left"][:, SUIT[s]].all(1), "void_partner": lambda s: void["partner"][:, SUIT[s]].all(1),
            "void_right": lambda s: void["right"][:, SUIT[s]].all(1),
        }
        self.n = len(x)

    def eval(self, text: str) -> np.ndarray:
        """`text` as one truth value a row. Only comparisons, & | ~, + - and the words above parse."""
        def walk(e):
            match e:
                case ast.Expression(body=b):
                    return walk(b)
                case ast.Constant(value=int() as v):
                    return v
                case ast.Name(id=n) if n in self.names:
                    return self.names[n]
                case ast.Subscript(value=ast.Name(id=n), slice=ast.Constant(value=str() as t)) if n in self.tiles:
                    return self.tiles[n][:, tile_id(t)]
                case ast.Call(func=ast.Name(id=n), args=[ast.Constant(value=int() as s)], keywords=[]) if n in self.calls and 0 <= s <= 6:
                    return self.calls[n](s)
                case ast.Call(func=ast.Name(id="word"), args=[ast.Constant(value=str() as w)], keywords=[]) if w in self.words:
                    return self.words[w]
                case ast.UnaryOp(op=ast.Invert(), operand=a):
                    return ~truth(a)
                case ast.BinOp(left=a, op=ast.BitAnd(), right=b):
                    return truth(a) & truth(b)
                case ast.BinOp(left=a, op=ast.BitOr(), right=b):
                    return truth(a) | truth(b)
                case ast.BinOp(left=a, op=ast.Add(), right=b):
                    return np.add(walk(a), walk(b), dtype=int)
                case ast.BinOp(left=a, op=ast.Sub(), right=b):
                    return np.subtract(walk(a), walk(b), dtype=int)
                case ast.Compare(left=a, ops=ops, comparators=bs):
                    vals, ok = [walk(v) for v in (a, *bs)], np.ones(self.n, bool)
                    for u, op, v in zip(vals, ops, vals[1:]):
                        ok &= COMPARE[type(op)](u, v)
                    return ok
            raise ValueError(f"not in the predicate language: {ast.unparse(e)}")

        def truth(e):
            v = np.asarray(walk(e))
            if v.dtype != bool:
                raise ValueError(f"not true or false: {ast.unparse(e)}")
            return v

        try:
            return truth(ast.parse(text.strip(), mode="eval").body)
        except (SyntaxError, KeyError) as e:
            raise ValueError(f"cannot read the predicate: {e!r}") from e

    def show(self, i: int) -> str:
        """Row `i` in a line: my hand, the open trick in play order, what is gone, voids shown, the contract.
        A ten-count tile is marked `**`, a five-count tile `*`."""
        mark = [n + ("**" if self.tiles["ten"][i, t] else "*" if self.tiles["five"][i, t] else "") for n, t in TILE.items()]
        ids = list(TILE.values())
        said = lambda mask: " ".join(m for m, t in sorted(zip(mark, ids), reverse=True) if mask[t]) or "none"
        seats = [s for s, r in SEATS.items() if self.tiles[s][i].any()]        # left, partner, right is play order
        trick = ", ".join(f"{s} {said(self.tiles[s][i])}" for s in seats)
        winner = next((s for s in seats if self.names[f"{s}_wins"][i]), None)
        voids = [f"{s} of {q}" for s in SEATS for q in range(7) if self.calls[f"void_{s}"](q)[i]]
        n = self.names
        return (f"trick {n['trick_no'][i]}, " + (f"open trick: {trick} ({winner} winning)" if seats else "I lead")
                + f" | my hand: {said(self.tiles['hand'][i])} | played: {said(self.tiles['gone'][i])}"
                + (f" | shown out: {', '.join(voids)}" if voids else "")
                + f" | {'we' if n['bidding'][i] else 'they'} bid {self.bid[i]}, need {n['need'][i]}, slack {n['slack'][i]}")


COMPARE = {ast.Eq: np.equal, ast.NotEq: np.not_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
           ast.Gt: np.greater, ast.GtE: np.greater_equal}


def midranks(z: np.ndarray) -> np.ndarray:
    """1-based ranks of `z`, ties sharing their mean."""
    _, inv, n = np.unique(z, return_inverse=True, return_counts=True)
    top = np.cumsum(n)
    return (top - (n - 1) / 2)[inv]


def auc(rank: np.ndarray, mask: np.ndarray) -> float:
    """P(a row where the name holds outranks one where it does not); NaN if it always or never holds."""
    k = int(mask.sum())
    if k in (0, len(mask)):
        return float("nan")
    return float((rank[mask].sum() - k * (k + 1) / 2) / (k * (len(mask) - k)))


def mcc(a: np.ndarray, b: np.ndarray) -> float:
    """The correlation of two yes/no columns: 1 the same, 0 chance; 0 if either never varies."""
    both, pa, pb = float((a & b).mean()), float(a.mean()), float(b.mean())
    d = pa * (1 - pa) * pb * (1 - pb)
    return (both - pa * pb) / d ** 0.5 if d > 0 else 0.0


# name -> (activation before clutter from (Facts.names, .tiles, .calls), its rule as a predicate near half height).
# Seven are dials, strong by degree; the last is two unrelated jobs, which a good namer reports as two.
CONTROLS = {
    "lead with trump length": (lambda n, t, c: n["lead"] * np.maximum(c["n_hand"](6) - 1, 0), "lead & (n_hand(6) >= 3)"),
    "opponent winning a trick with count on it": (
        lambda n, t, c: (n["left_wins"] | n["right_wins"]) * n["count_on_trick"], "(left_wins | right_wins) & (count_on_trick >= 15)"),
    "second to a trump lead, more with trump": (
        lambda n, t, c: (n["second"] & c["led"](6)) * (2 + c["n_hand"](6)), "second & led(6) & (n_hand(6) >= 1)"),
    "fives led, double with the 5-5 in hand": (lambda n, t, c: c["led"](5) * (1.0 + 2 * t["hand"][:, TILE["5-5"]]), 'led(5) & hand["5-5"]'),
    "my side bid and is nearly home": (lambda n, t, c: n["bidding"] * np.maximum(16 - n["need"], 0), "bidding & (need <= 6)"),
    "doubles in hand, early": (lambda n, t, c: (n["trick_no"] <= 3) * n["doubles"], "(trick_no <= 3) & (doubles >= 3)"),
    "leading after trumps have gone": (lambda n, t, c: n["lead"] * c["n_gone"](6), "lead & (n_gone(6) >= 5)"),
    "unrelated OR: last with partner winning, or leading with the 4-4": (
        lambda n, t, c: 4.0 * ((n["last"] & n["partner_wins"]) | (n["lead"] & t["hand"][:, TILE["4-4"]])),
        '(last & partner_wins) | (lead & hand["4-4"])'),
}


def control(name: str, facts: Facts) -> np.ndarray:
    """A control's activation on every row, before scaling and clutter."""
    return np.asarray(CONTROLS[name][0](facts.names, facts.tiles, facts.calls), float)


def clutter(v: np.ndarray, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The pre-activation of a control: `v` scaled to 1, plus a random weight on every input bit
    (one standard deviation is a tenth of its height), less 0.1 so that it is mostly off."""
    c = x @ rng.normal(size=x.shape[1])
    return v / v.max() + 0.1 * (c - c.mean()) / c.std() - 0.1
