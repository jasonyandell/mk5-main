# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Hands our menu calls two trumps on, played at the bid ([[book-two-trumps-at-their-bid-2026-12-27]],
[[book-two-trumps-under-30-2026-12-27]], [[book-two-trumps-sound-bidders-2026-12-28]]).

`arena.hand_metrics.menu_choice` calls two trumps on two groups of hands, by
their price as doubles (`--hands`):
  at      35 hands of five doubles, worth just 30. The menu let them bid to
          their two-trump price, 36 or 31, until the first study stopped them at 30
  under   546 hands worth less than 30, Hand 26 among them: 515 of five doubles
          and 6 of six, priced 36 or 31, and 25 of four doubles, priced 30.
          The second study stopped these at 30 too
`Priced` is the menu that lets every one bid to its two-trump price. Here the
hand ("he") wins the auction at a table of `Priced`, as `doubles_table.contest`
deals it, and the deal is played out once per arm. A directory of runs holds one group
and one table.

Who bids in the other three seats (`--bidders`), his partner's among them:
  menu    `Priced` too, the first two studies' table
  sound   `Sound`: a suit of four or more, at its worth (`arena.responding`)

Contests (`--contest`):
  price   he won at 30. He plays doubles at 30, two trumps at 30, and two trumps
          at his price, as if he had jumped to it
  raise   he won over a standing bid. He goes on, or passes and the rest of the
          auction runs without him; then the same two at the top of his price:
          he goes on at the price, or leaves the pass arm's bidder in one under it
Arms named `lowest` seat the lowest legal tile on his side: the chance baseline.
`his` in a row is the hand's points for his side; marks are to his side, +1 or -1.

His side plays the book's rules. The other side (`--others`) plays the book's
rules, or Zeb's search on Lem's field-v3 net, whether it sets or bids.

    python -u -m scenario.two_trump_bid batch --hands under --contest raise --bidders sound --others book --seed S --deals N --out FILE.jsonl
    python -u -m scenario.two_trump_bid read --runs DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import islice
from pathlib import Path

import numpy as np

from arena.auction import PASS, run_auction
from arena.bidders import MenuBidder
from arena.hand_metrics import menu_choice, two_trump_choice
from arena.responding import STYLES, PlainBidder, suit
from forge.oracle.tables import DOMINO_IS_DOUBLE
from scenario.doubles_table import DOUBLES, contest, fitting, interval, play, start

CONTESTS = ("price", "raise")
OTHERS = ("book", "v3")
PAIRS = {
    "price": (("two at price", "doubles at 30"), ("two at price", "two at 30"), ("two at 30", "doubles at 30"),
              ("lowest two at price", "lowest doubles at 30")),
    "raise": (("go on", "pass"), ("go on at price", "pass one under"), ("lowest go on", "lowest pass")),
}


def doubles(hand: tuple[int, ...]) -> int:
    return sum(DOMINO_IS_DOUBLE[t] for t in hand)


class Priced(MenuBidder):
    """The menu, with every hand it calls two trumps on bidding to its two-trump price."""

    def bid(self, ctx, rng):
        two = two_trump_choice(ctx.hand)
        if two and menu_choice(ctx.hand).decl == two.decl:
            target = max(30, ctx.high_bid + 1)
            return target if target <= two.bid_ceiling else PASS
        return super().bid(ctx, rng)


class Passes(Priced):
    def bid(self, ctx, rng):
        return PASS


class Sound(PlainBidder):
    """The regulars' sound style in every hand: it waits for a suit of four and stops at its worth."""

    def style(self, ctx, rng):
        return STYLES["sound"]


BIDDERS = {"menu": Priced(), "sound": Sound()}


def worth(bidders: str, hand: tuple[int, ...]) -> int:
    """The most a bidder of this table would bid on a hand he has bid on."""
    return (menu_choice(hand) if bidders == "menu" else suit(hand)).bid_ceiling


def deals(group: str, which: str, seed: int, bidders: str = "menu"):
    """The deals of `seed` he wins with a hand of `group`: at 30 (`price`), or over a standing bid (`raise`)."""
    for index, hands, shaker, auction in contest(seed, group, Priced(), BIDDERS[bidders]):
        if (group == "under" or doubles(hands[auction.winner]) == 5) and (auction.high_bid > 30) == (which == "raise"):
            yield index, hands, shaker, auction


def without(hands, shaker: int, seat: int, bidders: str = "menu"):
    """The auction where `seat` passes."""
    table = tuple(Passes() if s == seat else BIDDERS[bidders] for s in range(4))
    return run_auction(hands, shaker, table, random.Random(0))


def contracts(which: str, hands, shaker: int, auction, bidders: str = "menu") -> dict[str, tuple]:
    """Each arm's contract: (bids, bidder, bid, declaration)."""
    he = auction.winner
    choice = two_trump_choice(hands[he])
    price, two = choice.bid_ceiling, choice.decl

    def at(bids, bidder: int, bid: int, decl: int):
        return tuple(bid if s == bidder else b for s, b in enumerate(bids)), bidder, bid, decl

    if which == "price":
        return {"doubles at 30": at(auction.bids, he, 30, DOUBLES), "two at 30": at(auction.bids, he, 30, two),
                "two at price": at(auction.bids, he, price, two)}
    rest = without(hands, shaker, he, bidders)
    under = max(rest.high_bid, price - 1)
    return {"go on": at(auction.bids, he, auction.high_bid, two),
            "pass": at(rest.bids, rest.winner, rest.high_bid, rest.decl_id),
            "go on at price": at(auction.bids, he, price, two),
            "pass one under": at(rest.bids, rest.winner, under, rest.decl_id)}


LOWEST = {"price": ("doubles at 30", "two at price"), "raise": ("go on", "pass")}


def batch(group: str, which: str, bidders: str, others: str, seed: int, n: int, out: Path) -> None:
    from arena.auction import score_hand
    from arena.book_play import BookPlay
    from arena.play import LowestPlay

    book, lowest = BookPlay("lowest", "least"), LowestPlay()
    if others == "book":
        them = book
    else:
        from scenario.ch9 import v3_player
        them = v3_player()
    rows = []
    for index, hands, shaker, auction in islice(deals(group, which, seed, bidders), n):
        he = auction.winner
        arms = contracts(which, hands, shaker, auction, bidders)
        row = {"seed": seed, "deal": index, "hands": hands, "shaker": shaker, "he": he,
               "price": two_trump_choice(hands[he]).bid_ceiling, "arms": {}}
        if which == "raise":
            holder = arms["pass"][1]
            row["holder is partner"] = holder % 2 == he % 2
            row["holder's price"] = worth(bidders, hands[holder])
        for name, us in [(a, book) for a in arms] + [("lowest " + a, lowest) for a in LOWEST[which]]:
            bids, bidder, bid, decl = arms[name.removeprefix("lowest ")]
            ours = bidder % 2 == he % 2
            s = play(start(hands, shaker, bids, bidder, bid, decl), bid, *((us, them) if ours else (them, us)))
            made = score_hand(bid, bidder % 2, s.team_points).made
            row["arms"][name] = {"bidder": bidder, "bid": bid, "decl": decl, "plays": s.play_history,
                                 "his": s.team_points[he % 2], "made": made, "marks": 1 if made == ours else -1}
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))


def reads(which: str, rows: list[dict], rng: np.random.Generator) -> dict:
    def of(rows, key, arm):
        return np.array([r["arms"][arm][key] for r in rows], dtype=float)

    def pairs(rows):
        return {f"{a} - {b}": interval(of(rows, "marks", a) - of(rows, "marks", b), rng) for a, b in PAIRS[which]}

    splits = {f"price {p}": [r for r in rows if r["price"] == p] for p in (30, 31, 36)}
    splits |= {f"{n} doubles": [r for r in rows if doubles(r["hands"][r["he"]]) == n] for n in (4, 5, 6)}
    if which == "raise":
        splits |= {f"his bid {b}": [r for r in rows if r["arms"]["go on"]["bid"] == b] for b in range(31, 37)}
        splits |= {"over his partner": [r for r in rows if r["holder is partner"]],
                   "over the other side": [r for r in rows if not r["holder is partner"]],
                   "his bid 31, over the other side": [
                       r for r in rows if r["arms"]["go on"]["bid"] == 31 and not r["holder is partner"]],
                   "price 36, holder good for 35": [
                       r for r in rows if r["price"] == 36 and r["holder's price"] >= 35]}
    arms = list(rows[0]["arms"])
    return {"made": {a: interval(of(rows, "made", a), rng) for a in arms},
            "marks": {a: interval(of(rows, "marks", a), rng) for a in arms},
            "marks, paired": pairs(rows),
            "splits": {k: {"made": {a: interval(of(g, "made", a), rng) for a in arms}, "marks, paired": pairs(g)}
                       for k, g in splits.items() if len(g) > 1}}


def read(runs: Path) -> dict:
    """Every contest and table in `runs`, its files named `<contest>-<others>-s<seed>.jsonl`."""
    rng, out = np.random.default_rng(0), {}
    for which in CONTESTS:
        for others in OTHERS:
            rows = [json.loads(x) for f in sorted(runs.glob(f"{which}-{others}-s*.jsonl"))
                    for x in f.read_text().splitlines()]
            if rows:
                out[f"{which}, {others}"] = reads(which, rows, rng)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--hands", choices=("at", "under"), required=True)
    b.add_argument("--contest", choices=CONTESTS, required=True)
    b.add_argument("--bidders", choices=tuple(BIDDERS), default="menu")
    b.add_argument("--others", choices=OTHERS, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--deals", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "batch":
        batch(a.hands, a.contest, a.bidders, a.others, a.seed, a.deals, a.out)
    else:
        text = json.dumps(read(a.runs), indent=1)
        a.out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
