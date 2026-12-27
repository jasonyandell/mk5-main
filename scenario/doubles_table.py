# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""A table that declares doubles, played by the book ([[book-doubles-table-2026-12-27]]).

All four seats bid by the book's full menu (`arena.bidders.MenuBidder`). A deal
is kept when the auction ends in doubles as trumps. The kept contract is then
played out once per arm: the arms differ in the declaring side, and the setters
are the same in every arm. No planner sits behind the book's rules: where no
rule fires, the lowest legal tile goes.

Declaring side:
  new     the book's rules as they stand
  old     the same, with the bidder's rules of 64ecc6cf, before the two repairs
          from p. 77 (an off's guard; the trick whose loss sets him)
  pip     the rules as they stand, the bidder calling his best pip trump at the
          same bid instead of doubles
  lowest  the lowest legal tile, both partners: the chance baseline
Setters:
  book    the book's rules (the opponents the book describes)
  v3      Zeb's search on Lem's field-v3 net, which knows doubles (#201)

    python -u -m scenario.doubles_table batch --setters book --seed S --deals N --out FILE.jsonl
    python -u -m scenario.doubles_table read --runs DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from scenario.small_n import ROOT

OLD_COMMIT = "64ecc6cf"
OLD_RULES = ("bidders-plan", "helper-stretch")
DOUBLES = 7
ARMS = ("new", "old", "pip", "lowest")


@lru_cache(maxsize=None)
def old_rules() -> dict[str, str]:
    """`BookPlay`'s swap for the bidder's rules of `OLD_COMMIT`. The engine
    carries today's `book` library, so each old file has its own written into it."""
    def then(path: str) -> str:
        return subprocess.run(["git", "show", f"{OLD_COMMIT}:{path}"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout

    library, where = then("silas/lib/book.silas"), Path(tempfile.mkdtemp(prefix="old-book-"))
    for name in OLD_RULES:
        text = then(f"silas/examples/book/{name}.silas")
        if text.count("(include book)") != 1:
            raise ValueError(f"{name} at {OLD_COMMIT} does not include the book library once")
        (where / f"{name}.silas").write_text(text.replace("(include book)", library))
    return {name: str(where / name) for name in OLD_RULES}


def deal(rng: random.Random) -> tuple[tuple[int, ...], ...]:
    tiles = list(range(28))
    rng.shuffle(tiles)
    return tuple(tuple(tiles[7 * s:7 * s + 7]) for s in range(4))


def contracts(seed: int):
    """The deals of `seed` whose auction ends in doubles trump, with the auction."""
    from arena.auction import run_auction
    from arena.bidders import MenuBidder

    rng, bidders = random.Random(seed), (MenuBidder(),) * 4
    index = 0
    while True:
        hands, shaker = deal(rng), index % 4
        auction = run_auction(hands, shaker, bidders, random.Random(0))
        if auction is not None and auction.decl_id == DOUBLES:
            yield index, hands, shaker, auction
        index += 1


def start(hands, shaker: int, bids, bidder: int, bid: int, decl: int):
    from forge.zeb.types import BidState, GamePhase, ZebGameState

    return ZebGameState(hands=hands, dealer=shaker, phase=GamePhase.PLAYING,
                        bid_state=BidState(bids=tuple(bids), high_bidder=bidder, high_bid=bid),
                        decl_id=decl, bidder=bidder, played=frozenset(), play_history=(),
                        current_trick=(), trick_leader=bidder, team_points=(0, 0))


def play(state, bid: int, declarers, setters):
    from forge.zeb.game import apply_action, is_terminal

    while not is_terminal(state):
        seat = (state.trick_leader + len(state.current_trick)) % 4
        side = declarers if seat % 2 == state.bidder % 2 else setters
        state = apply_action(state, side.choose([state], [bid])[0])
    return state


def batch(setters: str, seed: int, deals: int, out: Path) -> None:
    from arena.auction import score_hand
    from arena.book_play import BookPlay
    from arena.hand_metrics import best_trump
    from arena.play import LowestPlay

    book = BookPlay("lowest", "least")
    declarers = {"new": book, "old": BookPlay("lowest", "least", swap=old_rules()), "pip": book, "lowest": LowestPlay()}
    if setters == "book":
        against = book
    else:
        from scenario.ch9 import v3_player
        against = v3_player()
    rows = []
    for (index, hands, shaker, a), _ in zip(contracts(seed), range(deals)):
        pip = best_trump(hands[a.winner], 3)
        row = {"seed": seed, "deal": index, "hands": hands, "shaker": shaker, "bids": list(a.bids),
               "bidder": a.winner, "bid": a.high_bid, "pip": pip.trump, "arms": {}}
        for arm in ARMS:
            s = play(start(hands, shaker, a.bids, a.winner, a.high_bid, pip.trump if arm == "pip" else DOUBLES),
                     a.high_bid, declarers[arm], against)
            row["arms"][arm] = {"plays": s.play_history, "points": s.team_points[a.winner % 2],
                                "made": score_hand(a.high_bid, a.winner % 2, s.team_points).made}
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


def interval(x: np.ndarray, rng: np.random.Generator) -> dict:
    """The mean of `x` over deals, with the 95% percentile bootstrap."""
    x = np.asarray(x, dtype=float)
    draws = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(10_000)])
    return {"mean": round(float(x.mean()), 4), "ci95": [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])],
            "n": len(x)}


def read(runs: Path) -> dict:
    from forge.oracle.tables import DOMINO_IS_DOUBLE, DOMINOES

    top = {DOMINOES.index((6, 6)), DOMINOES.index((5, 5))}
    rng, out = np.random.default_rng(0), {}
    for setters in ("book", "v3"):
        rows = [json.loads(x) for f in sorted(runs.glob(f"{setters}-s*.jsonl")) for x in f.read_text().splitlines()]
        if not rows:
            continue
        made = {arm: np.array([r["arms"][arm]["made"] for r in rows], dtype=float) for arm in ARMS}
        points = {arm: np.array([r["arms"][arm]["points"] for r in rows], dtype=float) for arm in ARMS}
        differ = np.array([r["arms"]["new"]["plays"] != r["arms"]["old"]["plays"] for r in rows])
        mine = [set(r["hands"][r["bidder"]]) for r in rows]
        splits = {"of 6-6 and 5-5 he holds": np.array([len(top & h) for h in mine]),
                  "doubles he holds": np.array([sum(DOMINO_IS_DOUBLE[t] for t in h) for h in mine]),
                  "bid": np.array([r["bid"] for r in rows])}
        pairs = {"new - old": ("new", "old"), "new - pip": ("new", "pip"), "new - lowest": ("new", "lowest")}
        out[setters] = {
            "bids": {b: sum(r["bid"] == b for r in rows) for b in sorted({r["bid"] for r in rows})},
            "made": {arm: interval(made[arm], rng) for arm in ARMS},
            "made, paired": {k: interval(made[a] - made[b], rng) for k, (a, b) in pairs.items()},
            "points, paired": {k: interval(points[a] - points[b], rng) for k, (a, b) in pairs.items()},
            "new - old": {"play differs": interval(differ, rng),
                          "set -> made": int(((made["new"] > made["old"])).sum()),
                          "made -> set": int(((made["new"] < made["old"])).sum())},
            "splits of new - old and new - pip": {
                f"{name} {k}": {c: interval((made["new"] - made[c])[by == k], rng) for c in ("old", "pip")}
                for name, by in splits.items() for k in sorted(set(by.tolist())) if (by == k).sum() > 1},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--setters", choices=("book", "v3"), required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--deals", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "batch":
        batch(a.setters, a.seed, a.deals, a.out)
    else:
        text = json.dumps(read(a.runs), indent=1)
        a.out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
