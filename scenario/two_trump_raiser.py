# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Does the regular gain by raising a sound bidder on two trumps ([[book-two-trump-raiser-2026-12-28]])?

`arena.responding.RespondingBidder(belief, two=True)` goes over an opponent's 30 with
31 on a hand of `two_trumps` when his belief about that opponent says it pays. Here he
plays whole games to 7 marks against the regular without that call.

**Rare hands, whole games.** He holds such a hand once in about 2,000 deals, so nearly
every pair of games is the same game twice. Nothing in an auction depends on how the
hands were played, and Zeb's plan gives one answer to one position. So `raises` bids a
game's hands in order without playing them; if he never raises on two trumps in the
13 hands a game can last, his two games are identical and the difference is exactly
zero. Only the others are played, twice, to the end, and the zeros stay in every mean.

Team A bids in one fixed style, both seats (`TABLES`); the games of a base seed whose
seats drew that style (`arena.responding.held_style`) are the table's games. Team B is
the regular, and sits as team 0 in odd games. Every seat plays `scenario.responding.cheap`.
Arms are his belief, and `always`: he knows the style and raises whatever it is.

    python -m scenario.two_trump_raiser batch --table sound --seed S --games N --out FILE.jsonl
    python -m scenario.two_trump_raiser read --runs DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from arena.auction import bidding_order
from arena.engine import ArenaConfig, GameRecord, _LiveGame, hand_seed, run_half
from arena.play import LowestPlay
from arena.responding import (NAMES, PLAIN, STYLES, TWO_ANSWERS, Answers, RespondingBidder, StyledBidder, bids, held_style,
                              two_trump_hands, two_trumps)

TABLES = NAMES
ARMS = ("flat", "learned", "known", "always")
MOST_HANDS = 13        # a game to 7 marks, every bid here worth one
REDEALS = ArenaConfig().max_redeals
RESAMPLES = 10_000


def regular(arm: str, two: bool) -> RespondingBidder:
    if arm != "always":
        return RespondingBidder(arm, two=two)
    every = Answers({where: [1.0] * len(NAMES) for where in Answers.load(TWO_ANSWERS).total})
    return RespondingBidder("known", Answers.load() | every, two=two)


def fitting() -> frozenset[tuple[int, ...]]:
    """The hands of `two_trumps` he may raise on."""
    return frozenset(h for h in two_trump_hands() if two_trumps(h).bid_ceiling > 30)


def deal(seed: int) -> list[int]:
    """`forge.oracle.rng.deal_from_seed` before it is cut into hands and sorted."""
    tiles = list(range(28))
    random.Random(seed).shuffle(tiles)
    return tiles


def last_chance(seed: int, game: int, a_team: int, style: str, fits: frozenset) -> int:
    """The last hand of the game in which a regular is dealt one of `fits`, or -1."""
    last = -1
    for hand in range(MOST_HANDS):
        for redeal in range(REDEALS + 1):
            tiles = deal(hand_seed(seed, game, hand, redeal))
            mine = (tuple(sorted(tiles[7 * s:7 * s + 7])) for s in (1 - a_team, 3 - a_team))
            if any(h in fits for h in mine) and all(
                    passed_out(deal(hand_seed(seed, game, hand, r)), a_team, style) for r in range(redeal)):
                last = hand
    return last


def passed_out(tiles: list[int], a_team: int, style: str) -> bool:
    """Whether nobody opens at 30, whoever shakes."""
    return not any(bids(tuple(sorted(tiles[7 * s:7 * s + 7])), STYLES[style] if s % 2 == a_team else PLAIN, 30)
                   for s in range(4))


def raises(seed: int, game: int, a_team: int, bidder: RespondingBidder, last: int) -> dict | None:
    """His first raise on two trumps in hands 0 to `last` of the game, from the auctions alone."""
    styled, lowest = StyledBidder(fixed=True), LowestPlay()
    g = _LiveGame(game, a_team, ArenaConfig(base_seed=seed, marks_to_win=99),
                  tuple(styled if s % 2 == a_team else bidder for s in range(4)))
    while True:
        hand, calls = g.hand_idx, g._auction.bids
        for seat in (1 - a_team, 3 - a_team):
            if calls[seat] == 31 and (two := two_trumps(g._hands[seat])):
                holder = calls.index(30)
                return {"hand": hand, "seat": seat, "price": two.bid_ceiling, "holder": holder,
                        "believed sound": bidder.memory.believes(g.key, holder)[NAMES.index("sound")]}
        if hand == last:
            return None
        while g.hand_idx == hand:
            g.apply(lowest.choose([g.state], [g.bid_value])[0])


def told(g: GameRecord) -> dict:
    """A game, from the regular's side."""
    return {"marks": g.b_marks - g.a_marks, "won": not g.a_won,
            "hands": [{"seed": h.seed, "dealer": h.dealer, "bids": h.bids, "bidder": h.bidder, "bid": h.bid_value,
                       "decl": h.decl_id, "forced": h.forced, "plays": [t for _, t in h.plays], "made": h.made}
                      for h in g.hands]}


def batch(table: str, seed: int, games: int, out: Path) -> None:
    """The first `games` games of base seed `seed` at the table: a first line with the counts, then a
    line for each arm and game in which he raises on two trumps, both games played out."""
    from scenario.responding import cheap

    fits, zeb = fitting(), cheap()
    seated = 0
    found: dict[str, dict[int, dict]] = {arm: {} for arm in ARMS}
    game = -1
    while seated < games:
        game += 1
        a_team = game % 2
        if any(held_style((seed, game, a_team), s) != table for s in (a_team, a_team + 2)):
            continue
        seated += 1
        if (last := last_chance(seed, game, a_team, table, fits)) < 0:
            continue
        for arm in ARMS:
            if first := raises(seed, game, a_team, regular(arm, True), last):
                found[arm][game] = first
    rows = []
    for arm in ARMS:
        for a_team in (0, 1):
            only = [i for i in found[arm] if i % 2 == a_team]
            if not only:
                continue
            with_two, without = (run_half(a_team=a_team, cfg=ArenaConfig(base_seed=seed), only=only, play_a=zeb, play_b=zeb,
                                          bid_a=StyledBidder(fixed=True), bid_b=regular(arm, two)) for two in (True, False))
            for i, g, h in zip(only, with_two, without):
                rows.append({"arm": arm, "game": i, "raise": found[arm][i], "two": told(g), "none": told(h)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in [{"table": table, "seed": seed, "games": games}] + rows))


# -- the reads ------------------------------------------------------------------------

def per_thousand(x: np.ndarray, games: int, rng: np.random.Generator) -> np.ndarray:
    """1,000 times the mean over `games` games, all zero but `x`; then its bootstrap over games."""
    draws = [x[rng.integers(0, len(x), k)].sum() if len(x) else 0.0
             for k in rng.binomial(games, len(x) / games, RESAMPLES)]
    return 1000 * np.array([x.sum(), *draws]) / games


def shown(v: np.ndarray) -> dict:
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return {"mean": round(float(v[0]), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def on_the_hand(r: dict) -> float:
    """What the raise did on its own hand: marks to his side with the call, less without it."""
    side = r["raise"]["seat"] % 2
    at = [r[g]["hands"][r["raise"]["hand"]] for g in ("two", "none")]
    mine, other = (1 if h["made"] == (h["bidder"] % 2 == side) else -1 for h in at)
    return float(mine - other)


def partner_has_bid(r: dict) -> bool:
    """Whether his partner had had his turn before the raise."""
    order = bidding_order(r["none"]["hands"][r["raise"]["hand"]]["dealer"])
    seat = r["raise"]["seat"]
    return order.index((seat + 2) % 4) < order.index(seat)


def by_turn(met: list[dict], rng: np.random.Generator) -> dict:
    """The gain of a raise by whether his partner had bid, and the difference between the two."""
    out: dict = {}
    for name, value in (("hand", on_the_hand), ("game", lambda r: float(r["two"]["marks"] - r["none"]["marks"]))):
        sides = [np.array([value(r) for r in met if partner_has_bid(r) == spoken]) for spoken in (True, False)]
        if min(map(len, sides)) < 2:
            continue
        v = [np.array([x.mean(), *x[rng.integers(0, len(x), (RESAMPLES, len(x)))].mean(axis=1)]) for x in sides]
        out[f"marks on the {name}"] = {"partner has bid": shown(v[0]), "partner still to bid": shown(v[1]),
                                       "difference": shown(v[0] - v[1])}
    return out | {"raises, partner has bid": sum(map(partner_has_bid, met)), "raises": len(met)}


def read(runs: Path) -> dict:
    rng = np.random.default_rng(0)
    games = dict.fromkeys(TABLES, 0)
    rows: dict[tuple[str, str], dict] = {(t, a): {} for t in TABLES for a in ARMS}
    for f in sorted(runs.glob("*.jsonl")):
        head, *body = map(json.loads, f.read_text().splitlines())
        games[head["table"]] += head["games"]
        for r in body:
            rows[head["table"], r["arm"]][head["seed"], r["game"]] = r
    out: dict = {"games": games, "arms": {}}

    def gain(r: dict | None, key: str) -> float:
        return float(r["two"][key]) - float(r["none"][key]) if r else 0.0

    for (table, arm), by in rows.items():
        if not games[table]:
            continue
        met = [r for r in by.values() if len(r["none"]["hands"]) > r["raise"]["hand"]]   # the game lasted to the raise
        cell: dict = {"games he raises in": len(met)}
        for key in ("marks", "won"):
            x = np.array([gain(r, key) for r in met])
            cell[f"{key} per 1,000 games"] = shown(per_thousand(x, games[table], rng))
            if len(x) > 1:
                means = x[rng.integers(0, len(x), (RESAMPLES, len(x)))].mean(axis=1)
                cell[f"{key} per game he raises in"] = shown(np.array([x.mean(), *means]))
        if met:
            ours = [r["two"]["hands"][r["raise"]["hand"]] for r in met]
            theirs = [r["none"]["hands"][r["raise"]["hand"]] for r in met]
            took = [h["made"] for h, r in zip(ours, met) if h["bidder"] == r["raise"]["seat"]]
            left = [h["made"] for h, r in zip(theirs, met) if h["bidder"] == r["raise"]["holder"]]
            cell |= {"his 31 stood": len(took), "his 31 made": float(np.mean(took)) if took else None,
                     "the 30 stood without it": len(left), "that 30 made": float(np.mean(left)) if left else None,
                     "believed sound, mean": float(np.mean([r["raise"]["believed sound"] for r in met])),
                     "by his partner's turn": by_turn(met, rng)}
        out["arms"][f"{table}, {arm}"] = cell

    def paired(a: str, b: str, table: str) -> np.ndarray:
        x, y = rows[table, a], rows[table, b]
        d = np.array([gain(x.get(k), "marks") - gain(y.get(k), "marks") for k in sorted(set(x) | set(y))])
        return per_thousand(d, games[table], rng)

    if all(games.values()):
        # Beliefs differ on suits of three as well, so these are differences of gains, not of two players.
        out["both tables, half each, marks per 1,000 games"] = {
            name: shown(sum(paired(a, b, t) if b else per_thousand(
                np.array([gain(r, "marks") for r in rows[t, a].values()]), games[t], rng) for t in TABLES) / 2)
            for name, a, b in (("flat", "flat", None), ("learned", "learned", None), ("known", "known", None),
                               ("always", "always", None), ("learned - always", "learned", "always"),
                               ("learned - flat", "learned", "flat"), ("known - learned", "known", "learned"))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--table", choices=TABLES, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--games", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "batch":
        batch(a.table, a.seed, a.games, a.out)
    else:
        text = json.dumps(read(a.runs), indent=1)
        a.out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
