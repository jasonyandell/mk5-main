# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""A table that declares doubles, played by the book ([[book-doubles-gate-2026-12-27]],
[[book-doubles-two-trumps-2026-12-27]], [[book-doubles-at-30-2026-12-27]]).

All four seats bid by the book's full menu (`arena.bidders.MenuBidder`). A kept
contract is played out once per arm: the arms differ in the declaring side, and
the setters are the same in every arm. No planner sits behind the book's rules:
where no rule fires, the lowest legal tile goes.

Which deals (`--hands`):
  table   random deals whose auction ends in doubles as trumps
  under, at, over   the winner's hand fits two trumps (`two_trump_choice`), and
          his doubles price (`ch9_doubles_loss`) is under 30, 30, or over 30.
          Under 30 the menu calls the two trumps (Hand 26), over 30 doubles, and
          at 30 the two trumps with five doubles and doubles with four (it called
          doubles on all of them until [[book-doubles-at-30-2026-12-27]], whose
          deals were bid that way). His hand is drawn uniformly from the group's and the other
          three from the rest, and the deal is kept when he wins the auction:
          the same law as random deals kept when such a hand wins.
Declaring side:
  doubles     the book's rules, doubles as trumps
  pip         the book's rules, the bidder calling his best pip trump at the same
              bid (`rival`): two trumps the book's way, a suit of three, or his
              best of any length
  lowest      the lowest legal tile, both partners, in doubles: the chance baseline
  lowest pip  the same in the pip arm's trump
Setters:
  book    the book's rules (the opponents the book describes)
  v3      Zeb's search on Lem's field-v3 net, which knows doubles (#201)

    python -u -m scenario.doubles_table batch --hands at --setters book --seed S --deals N --out FILE.jsonl
    python -u -m scenario.doubles_table read --runs DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

DOUBLES = 7
ARMS = ("doubles", "pip", "lowest", "lowest pip")
FITS = ("under", "at", "over")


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


def rival(hand: tuple[int, ...]):
    """The pip declaration doubles are weighed against, on a hand the menu calls
    doubles or two trumps on. The two trumps go first: they fit beside a suit of
    three on three such hands only, all priced at 30 in doubles."""
    from arena.hand_metrics import best_trump, two_trump_choice

    return two_trump_choice(hand) or best_trump(hand, 3) or best_trump(hand)


@lru_cache(maxsize=None)
def fitting(group: str) -> tuple[tuple[int, ...], ...]:
    """The hands of `group` (`FITS`), in order."""
    from arena.hand_metrics import (CH9_MIN_DOUBLES, POINT_BID, ch9_doubles_loss, menu_choice,
                                    two_trump_choice)
    from forge.oracle.tables import DOMINO_IS_DOUBLE

    found = []
    for hand in combinations(range(28), 7):
        if sum(DOMINO_IS_DOUBLE[t] for t in hand) < CH9_MIN_DOUBLES or (two := two_trump_choice(hand)) is None:
            continue
        if menu_choice(hand).decl not in (DOUBLES, two.decl):
            continue
        price = 42 - ch9_doubles_loss(hand)
        if group == ("under" if price < POINT_BID else "at" if price == POINT_BID else "over"):
            found.append(hand)
    return tuple(found)


def contest(seed: int, group: str, bidder=None, others=None):
    """Deals won at auction by a hand of `group`, with the auction: `bidder` in every seat, or the
    menu's; `others` in the other three, if given."""
    from arena.auction import run_auction
    from arena.bidders import MenuBidder

    rng, bidder = random.Random(seed), bidder or MenuBidder()
    index = 0
    while True:
        mine, seat, shaker = rng.choice(fitting(group)), rng.randrange(4), index % 4
        rest = [t for t in range(28) if t not in mine]
        rng.shuffle(rest)
        hands = [tuple(rest[7 * k:7 * k + 7]) for k in range(3)]
        hands = tuple(hands[:seat] + [mine] + hands[seat:])
        bidders = tuple(bidder if s == seat else others or bidder for s in range(4))
        auction = run_auction(hands, shaker, bidders, random.Random(0))
        if auction is not None and auction.winner == seat:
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


def batch(which: str, setters: str, seed: int, deals: int, out: Path) -> None:
    from arena.auction import score_hand
    from arena.book_play import BookPlay
    from arena.hand_metrics import ch9_doubles_loss, evaluate_trump, two_trump_choice
    from arena.play import LowestPlay

    book = BookPlay("lowest", "least")
    lowest = LowestPlay()
    declarers = {"doubles": book, "pip": book, "lowest": lowest, "lowest pip": lowest}
    if setters == "book":
        against = book
    else:
        from scenario.ch9 import v3_player
        against = v3_player()
    rows = []
    kept = contracts(seed) if which == "table" else contest(seed, which)
    for (index, hands, shaker, a), _ in zip(kept, range(deals)):
        mine = hands[a.winner]
        two, choice = two_trump_choice(mine), rival(mine)
        pip = choice.trump if two is None else choice.decl
        row = {"seed": seed, "deal": index, "hands": hands, "shaker": shaker, "bids": list(a.bids),
               "bidder": a.winner, "bid": a.high_bid, "pip": pip, "pip trumps": evaluate_trump(mine, pip).trump_count,
               "doubles price": 42 - ch9_doubles_loss(mine), "two-trump price": two and two.bid_ceiling, "arms": {}}
        for arm in ARMS:
            s = play(start(hands, shaker, a.bids, a.winner, a.high_bid, pip if arm.endswith("pip") else DOUBLES),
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


def reads(rows: list[dict], rng: np.random.Generator) -> dict:
    from forge.oracle.tables import DOMINO_IS_DOUBLE

    made = {arm: np.array([r["arms"][arm]["made"] for r in rows], dtype=float) for arm in ARMS}
    points = {arm: np.array([r["arms"][arm]["points"] for r in rows], dtype=float) for arm in ARMS}
    gain = made["doubles"] - made["pip"]
    fits = np.array([r["two-trump price"] is not None for r in rows])
    trumps = np.array([r["pip trumps"] for r in rows])
    price = np.array([r["doubles price"] for r in rows])
    rivals = {"two trumps, doubles priced under 30": fits & (price < 30),
              "two trumps, doubles priced at 30": fits & (price == 30),
              "two trumps, doubles priced over 30": fits & (price > 30),
              "a suit of three or more": ~fits & (trumps >= 3),
              "neither": ~fits & (trumps < 3)}
    splits = {"doubles he holds": [sum(DOMINO_IS_DOUBLE[t] for t in r["hands"][r["bidder"]]) for r in rows],
              "bid": [r["bid"] for r in rows],
              "bid over the two-trump price": [
                  "no two trumps" if r["two-trump price"] is None else str(r["bid"] > r["two-trump price"]) for r in rows]}
    pairs = {"doubles - pip": ("doubles", "pip"), "doubles - lowest": ("doubles", "lowest"),
             "pip - lowest pip": ("pip", "lowest pip")}
    return {
        "made": {arm: interval(made[arm], rng) for arm in ARMS},
        "made, paired": {k: interval(made[a] - made[b], rng) for k, (a, b) in pairs.items()},
        "points, paired": {k: interval(points[a] - points[b], rng) for k, (a, b) in pairs.items()},
        "doubles - pip, by rival": {k: interval(gain[m], rng) for k, m in rivals.items() if m.sum() > 1},
        "doubles - pip, by split": {
            f"{name} {k}": interval(gain[np.array(by) == k], rng)
            for name, by in splits.items() for k in sorted(set(by)) if by.count(k) > 1},
    }


def read(runs: Path) -> dict:
    """Every group and table of setters in `runs`, its files named `<hands>-<setters>-s<seed>.jsonl`."""
    rng, out = np.random.default_rng(0), {}
    for which in ("table", *FITS):
        for setters in ("book", "v3"):
            rows = [json.loads(x) for f in sorted(runs.glob(f"{which}-{setters}-s*.jsonl"))
                    for x in f.read_text().splitlines()]
            if rows:
                out[f"{which}, {setters} setters"] = reads(rows, rng)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--hands", choices=("table", *FITS), required=True)
    b.add_argument("--setters", choices=("book", "v3"), required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--deals", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "batch":
        batch(a.hands, a.setters, a.seed, a.deals, a.out)
    else:
        text = json.dumps(read(a.runs), indent=1)
        a.out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
