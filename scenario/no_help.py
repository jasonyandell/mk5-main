# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Do Hands 24 and 25 make 30 with a partner who gives no help ([[book-no-partner-help-2026-12-28]])?

The book bids both at 30 "without partner help" (W42 pp. 79, 81). In October the partner
without help was barred from count, so he kept it to the end and lost it to the setters
([[book-line-play-out-2026-10-22]]): he did harm. A partner can change the bidder's points
in two ways only: he wins a trick a setter was winning (help), or his count falls on a trick
a setter wins (harm). The partners here:

  quiet   does neither where the rules let him (`quiet`)
  random  plays any legal tile, each as likely as the next (`any_tile`)
  book    the book's own rules, a partner who helps
  hoard   October's: no count while he holds another legal tile

The bidder leads the book's narrated line for the hand (`line_lead`) and follows by the
book's rules, which the setters play too (`BookPlay("lowest", "least")`). Deals are uniform
over the 21 tiles he does not hold; every partner meets the same deals.

    python -m scenario.no_help play --hand 24 --partner quiet --first 0 --deals 250 --out FILE.jsonl
    python -m scenario.no_help read --runs DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Callable

from arena.book_play import BOOK, BookPlay
from forge.oracle.tables import DOMINOES, is_in_called_suit, resolve_trick
from forge.zeb.game import apply_action, is_terminal, legal_actions
from forge.zeb.types import BidState, GamePhase, ZebGameState

ID = {f"{a}-{b}": i for i, (h, l) in enumerate(DOMINOES) for a, b in ((h, l), (l, h))}
DECLS = {"DT": 7, "NT": 9}
COUNT = {ID["5-5"]: 10, ID["6-4"]: 10, ID["5-0"]: 5, ID["4-1"]: 5, ID["3-2"]: 5}
HANDS = (24, 25)
PARTNERS = ("quiet", "random", "book", "hoard")
SEED = 387_000  # fresh deals: October's came from 230_300 + hand


def tiles(text: str) -> list[int]:
    return [ID[t] for t in text.split()]


def book_hand(number: int) -> tuple[tuple[int, ...], int, int]:
    """The bidder's tiles, the declaration and the bid, from the book's fixture."""
    examples = json.loads((BOOK / "hands.json").read_text())["examples"]
    e = next(e for e in examples if e["id"] == f"hand-{number}")
    return tuple(ID[t] for t in e["seats"][0]["tiles"]), DECLS[e["declaration"]], e["bid"]


def deal(number: int, index: int) -> tuple[tuple[int, ...], ...]:
    """Deal `index`: the bidder at seat 0 holds the book's hand, the rest is uniform."""
    held, _, _ = book_hand(number)
    rest = [t for t in range(28) if t not in held]
    random.Random(f"{SEED}/{number}/{index}").shuffle(rest)
    return held, tuple(rest[:7]), tuple(rest[7:14]), tuple(rest[14:])


def start(hands: tuple[tuple[int, ...], ...], decl: int, bid: int) -> ZebGameState:
    return ZebGameState(hands=hands, dealer=3, phase=GamePhase.PLAYING,
                        bid_state=BidState(bids=(bid, 0, 0, 0), high_bidder=0, high_bid=bid),
                        decl_id=decl, bidder=0, played=frozenset(), play_history=(),
                        current_trick=(), trick_leader=0, team_points=(0, 0))


def line_lead(number: int, s: ZebGameState) -> int:
    """The bidder's lead on the book's narrated line (W42 pp. 78-82, in our words)."""
    held = [t for t in s.hands[0] if t not in s.played]
    if number == 24:  # trumps from the top, the 5-1 to draw the 6-5, the 6-4 safe after it
        order = tiles("6-6 5-5 5-1 6-4 2-2 1-1 3-1")
    else:  # as an 84: the 4-4 third; then of the 5-5 and 2-2 the one with fewer of its suit out
        order = tiles("3-3 1-1 4-4")
        if not set(order) & set(held):
            out = {p: sum(p in d and i not in s.played and i not in held for i, d in enumerate(DOMINOES))
                   for p in (5, 2)}
            if ID["5-5"] not in held and out[5] == 0:
                order += tiles("5-0")
            order += tiles("5-5 2-2" if out[5] <= out[2] else "2-2 5-5")
        order += tiles("5-0 2-1")
    return next(t for t in order if t in held)


def winning(trick: list[int], decl: int) -> int:
    """The place, counted from the leader, of the tile that is winning `trick`."""
    return resolve_trick(trick[0], tuple(trick + [trick[0]] * (4 - len(trick))), decl).winner_offset


def legal_tiles(s: ZebGameState) -> list[int]:
    seat = (s.trick_leader + len(s.current_trick)) % 4
    return sorted(s.hands[seat][a] for a in legal_actions(s))


def quiet(s: ZebGameState) -> int:
    """The partner who neither helps nor harms, where the rules let him.

    He takes no trick he can leave alone. His count goes on a trick the bidder is winning
    that no tile still out can take, the ten first, and on no other trick if he can help it.
    Otherwise he plays his least tile. On lead he keeps his trumps (W42 p. 39). He reads his own hand and the plays, nothing else.
    """
    legal = legal_tiles(s)
    trick = list(s.current_trick)
    if not trick:
        return min(legal, key=lambda t: (is_in_called_suit(t, s.decl_id), COUNT.get(t, 0), t))
    now = winning(trick, s.decl_id)
    leaves = [t for t in legal if winning(trick + [t], s.decl_id) == now] or legal
    if home(s, now):
        return max(leaves, key=lambda t: (COUNT.get(t, 0), -t))
    return min(leaves, key=lambda t: (COUNT.get(t, 0), t))


def home(s: ZebGameState, now: int) -> bool:
    """The bidder is winning this trick, and no tile the partner cannot place can take it."""
    trick = list(s.current_trick)
    if (s.trick_leader + now) % 4 != 0:
        return False
    if len(trick) == 3:
        return True
    out = [t for t in range(28) if t not in s.played and t not in trick and t not in s.hands[2]]
    return all(winning(trick + [t], s.decl_id) == now for t in out)


def play_out(number: int, index: int, partner: str, book: BookPlay) -> dict:
    hands = deal(number, index)
    _, decl, bid = book_hand(number)
    s = start(hands, decl, bid)
    rng = random.Random(f"{SEED}/{number}/{index}/partner")

    def stack(s: ZebGameState) -> int:
        seat = (s.trick_leader + len(s.current_trick)) % 4
        return s.hands[seat][book.choose([s], [bid])[0]]

    def hoard(s: ZebGameState) -> int:
        tile = stack(s)
        plain = [t for t in legal_tiles(s) if t not in COUNT]
        return min(plain) if tile in COUNT and plain else tile

    partners: dict[str, Callable[[ZebGameState], int]] = {
        "quiet": quiet, "random": lambda s: rng.choice(legal_tiles(s)), "book": stack, "hoard": hoard}
    while not is_terminal(s):
        seat = (s.trick_leader + len(s.current_trick)) % 4
        legal = legal_tiles(s)
        if len(legal) == 1:
            tile = legal[0]
        elif seat == 0 and not s.current_trick:
            tile = line_lead(number, s)
        elif seat == 2:
            tile = partners[partner](s)
        else:
            tile = stack(s)
        s = apply_action(s, s.hands[seat].index(tile))
    return {"hand": number, "partner": partner, "deal": index, "hands": [list(h) for h in hands],
            "plays": [list(p) for p in s.play_history], "points": s.team_points[0]}


def tricks(row: dict) -> list[tuple[list[tuple[int, int]], int]]:
    """Each trick as its (seat, tile) plays and its winner."""
    _, decl, _ = book_hand(row["hand"])
    out = []
    for k in range(0, 28, 4):
        t = [(p[0], p[1]) for p in row["plays"][k:k + 4]]
        out.append((t, t[winning([tile for _, tile in t], decl)][0]))
    return out


def touches(row: dict) -> tuple[int, int]:
    """(tricks the partner won with a setter winning before he played or a trick he led,
    points of his own count on tricks a setter won)."""
    _, decl, _ = book_hand(row["hand"])
    took = lost = 0
    for t, winner in tricks(row):
        place = next(i for i, (seat, _) in enumerate(t) if seat == 2)
        before = t[winning([tile for _, tile in t[:place]], decl)][0] if place else 1
        took += winner == 2 and before % 2 == 1
        lost += COUNT.get(t[place][1], 0) if winner % 2 == 1 else 0
    return took, lost


def named_run(row: dict) -> bool:
    """The one way the book says Hand 25 is set (W42 p. 82, in our words): a setter
    plays the 6-4 on one of the bidder's offs, late, and the other setter wins that trick."""
    offs = {ID["5-0"], ID["2-1"]}
    for k, (t, winner) in enumerate(tricks(row)):
        holder = next((seat for seat, tile in t if tile == ID["6-4"]), 0)
        if (k >= 4 and holder % 2 == 1 and winner == (holder + 2) % 4
                and any(seat == 0 and tile in offs for seat, tile in t)):
            return True
    return False


def share(k: int, n: int) -> list[float]:
    """A share with its Wilson 95% interval."""
    p, z = k / n, 1.96
    d = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(x, 4) for x in (p, mid - half, mid + half)]


def paired(a: list[bool], b: list[bool]) -> list[float]:
    """Mean of a - b over the same deals, with its 95% interval."""
    return mean_ci([int(x) - int(y) for x, y in zip(a, b, strict=True)])


def gain(a: dict, b: dict, bid: int) -> int:
    return int(a["points"] >= bid) - int(b["points"] >= bid)


def mean_ci(d: list[int]) -> list[float]:
    m = sum(d) / len(d)
    half = 1.96 * math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    return [round(x, 4) for x in (m, m - half, m + half)]


def read(rows: list[dict]) -> dict:
    out: dict = {}
    for number in HANDS:
        arms: dict[str, list[dict]] = {p: [] for p in PARTNERS}
        for r in rows:
            if r["hand"] == number:
                arms[r["partner"]].append(r)
        arms = {p: sorted(rs, key=lambda r: r["deal"]) for p, rs in arms.items() if rs}
        if not arms:
            continue
        indices = [[r["deal"] for r in rs] for rs in arms.values()]
        assert all(i == indices[0] and len(set(i)) == len(i) for i in indices), "arms on different deals"
        table = {}
        for p, rs in arms.items():
            n, touched = len(rs), [touches(r) for r in rs]
            made = [r["points"] >= 30 for r in rs]
            table[p] = {
                "deals": n, "makes_30": share(sum(made), n),
                "makes_35": share(sum(r["points"] >= 35 for r in rs), n),
                "points": round(sum(r["points"] for r in rs) / n, 2),
                "tricks_he_took_from_setters": round(sum(t for t, _ in touched) / n, 3),
                "his_count_lost": round(sum(c for _, c in touched) / n, 3),
                "sets_he_did_not_touch": share(sum(not m and t == (0, 0) for m, t in zip(made, touched)), n),
            }
            if number == 25:
                table[p]["set_otherwise_than_named"] = share(
                    sum(not m and not named_run(r) for m, r in zip(made, rs)), n)
        vs = {f"{a} - {b} at {bid}": paired([r["points"] >= bid for r in arms[a]], [r["points"] >= bid for r in arms[b]])
              for a, b in (("book", "quiet"), ("book", "random"), ("quiet", "random"), ("quiet", "hoard"))
              if a in arms and b in arms for bid in (30, 35)}
        if "book" in arms and "quiet" in arms:
            vs["(book - quiet) at 35 less at 30"] = mean_ci(
                [gain(b, q, 35) - gain(b, q, 30) for b, q in zip(arms["book"], arms["quiet"], strict=True)])
        out[f"hand-{number}"] = {"partners": table, "paired": vs}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--hand", type=int, choices=HANDS, required=True)
    p.add_argument("--partner", choices=PARTNERS, required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "play":
        book = BookPlay("lowest", "least")
        rows = [play_out(a.hand, i, a.partner, book) for i in range(a.first, a.first + a.deals)]
        part = a.out.with_suffix(".part")
        part.write_text("".join(json.dumps(r) + "\n" for r in rows))
        part.rename(a.out)
    else:
        rows = [json.loads(line) for f in sorted(a.runs.glob("*.jsonl")) for line in f.read_text().splitlines()]
        result = read(rows)
        a.out.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
