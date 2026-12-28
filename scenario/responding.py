# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The regular who answers ([[book-responding-regular-2026-12-28]], assumption A1):
does it pay to vary your bidding when the opponents learn it and act on it?

`arena.responding` has the players. This file fits the regular's answers, then
seats him.

**The answers** (`probe`, `fit`). Random deals; one side bids by the plain
style, the other by a style drawn per seat from `STYLES`. Wherever the
plain side faces an opponent's standing bid with a suit of three, the auction is
finished twice, he raises and he passes, and both contracts are played out. The
difference in marks is summed by situation and by the standing bidder's style.
Since [[book-partners-turn-2026-12-28]] the plain side answers too: both its seats bid
by the answers of `--partner` files, told each bidder's style, and a situation holds the
partner's turn. The study registered below ran on the earlier answers (at 5f3c04ed).

**The table** (`arena`, `queue`, `summarize`). Team A bids with a style:
  F   one style a seat, kept all game
  V   a style drawn afresh every hand; hand for hand the same mixture as F
Team B is the regular, with a belief about the style of the seat he faces:
  0   flat (no memory)       L   learned within the game
  K   known                  X   a random style held as known (chance baseline)
A known style is a fixed seat's, so K and X meet F only.
Every seat plays Zeb's plan on 16 worlds (`cheap`); game to 7 marks, paired halves.

PRE-REGISTRATION (committed before any batch of `SEEDS`; the answers come from
`PROBE_SEEDS` and the timing pilot is `PILOT`, both excluded).
Values are team A's marks a game, over game pairs, 95% bootstrap intervals.
  Primary    I = (V.L - F.L) - (V.0 - F.0): what varying is worth against a
             learner, beyond what it is worth against no memory. The book
             (p. 56) predicts I > 0.
  Its parts  S = F.0 - F.L, what learning a fixed bidder earns the regular;
             D = V.L - V.0, what learning a bidder who has no style costs him.
             I = S + D. A wiser learner could avoid D, never S.
  Bound      B = F.0 - F.K, what knowing the style outright earns him.
  Baseline   F.0 - F.X, what a random belief earns him (below 0 expected).
  Check      C = V.0 - F.0, varying at a table with no memory (0 expected).
Expected size: on held-out calibration deals knowing the style is worth 0.006
marks a deal to one side, about 0.07 a game, so B should be near that and S under
it. Batches: 80 of 100 pairs an arm (8,000 pairs), F.X the first 20 (2,000).
Styles were first cautions of -10, 0 and +10 on the count at risk, as in #149:
the calibration's answers hardly moved with them, so there was nothing to learn.
The styles were changed to suit length before this registration.
Amended 01:10 on 2026-12-28, 63 of 420 batches in, no effect read: the Mac is
shared and the queue slow, so the run stops at 01:40 at whatever seeds are then
complete in every arm registered for them, and those are the sample.
The bar: I's interval above 0, the lesson is visible here; below 0, varying
costs; else a null with its interval. All batches run before any effect is read;
a failed batch is dropped, not rerun.

*Fence.* Raising and passing are compared by playing both out with seats that
see their own hands, and averaged over deals; no clairvoyant value is used
([[strategy-fusion-fence]]).

    python -u -m scenario.responding probe --seed S --deals N --out FILE.json [--two] [--partner SUITS TWO]
    python -u -m scenario.responding fit --runs FILE... [--out arena/responding_answers.json]
    python -u -m scenario.responding arena --arm F.L --seed S --games G --out DIR
    python -u -m scenario.responding queue --root DIR [--pilot]
    python -u -m scenario.responding summarize --runs DIR... --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Iterator, Sequence

from arena.responding import (ANSWERS, KEYS, NAMES, STYLES, TWO_ANSWERS, Answers, PlainBidder, RespondingBidder, StyledBidder,
                              situation, two_trump_hands)
from scenario import book_batches
from scenario.regulars import NET
from scenario.small_n import _games, _meta, contrast, pairs

BELIEF = {"0": "flat", "L": "learned", "K": "known", "X": "chance"}
ARMS = ("F.0", "V.0", "F.L", "V.L", "F.K", "F.X")
PROBE_SEEDS = tuple(range(9000, 9040))
PILOT = (9100,)
GAMES = 100                              # game pairs per batch
SEEDS = tuple(range(9201, 9281))         # 80 batches per arm, 8,000 game pairs (F.X: 20)


def cheap(worlds: int = 16):
    """Zeb's plan on 16 worlds: about 20 ms of CPU a hand."""
    from arena.walt_play import WaltPlay
    from scenario.field import FieldNet

    return WaltPlay(level=0, n_outer=worlds, floor=4, field=FieldNet.from_bytes(NET.read_bytes()), tie="margin")


# -- the answers ----------------------------------------------------------------------

class Held(PlainBidder):
    """A bidder of one style, `name`."""

    def __init__(self, name: str):
        self.name = name

    def style(self, ctx, rng):
        return STYLES[self.name]


class Told:
    """A belief that is right on a dealt hand (`flat`: that knows nothing): `believes` as `Memory` has it."""

    def __init__(self, styles: Sequence[str], flat: bool = False):
        self.styles, self.flat = styles, flat

    def believes(self, game, seat: int) -> list[float]:
        return [1 / len(NAMES) if self.flat else float(c == self.styles[seat]) for c in NAMES]


class Answering(RespondingBidder):
    """A regular on one deal, his belief handed to him."""

    def __init__(self, answers: Answers, told: Told):
        self.answers, self.memory, self.two = answers, told, True


class Dealt:
    """One deal: the regulars on `side`, a bidder of `styles[seat]` in each other seat."""

    def __init__(self, hands, shaker: int, side: int, styles: Sequence[str], zeb):
        self.hands, self.shaker, self.side, self.styles, self.zeb = hands, shaker, side, styles, zeb
        self.played: dict = {}

    def auction(self, regular: PlainBidder):
        from arena.auction import run_auction

        seats = tuple(regular if s % 2 == self.side else Held(self.styles[s]) for s in range(4))
        return run_auction(self.hands, self.shaker, seats, random.Random(0))

    def marks(self, a) -> int:
        """The regulars' marks less the others', the contract of auction `a` played out once."""
        from arena.auction import score_hand
        from scenario.doubles_table import play, start

        key = (a.bids, a.winner, a.decl_id)
        if key not in self.played:
            end = play(start(self.hands, self.shaker, a.bids, a.winner, a.high_bid, a.decl_id), a.high_bid, self.zeb, self.zeb)
            got = score_hand(a.high_bid, a.winner % 2, end.team_points).marks
            self.played[key] = got[self.side] - got[1 - self.side]
        return self.played[key]


def dealt(seed: int, deals: int, two: bool, zeb) -> Iterator[Dealt]:
    """`deals` random deals; with `two`, one regular is dealt a hand of `arena.responding.two_trumps`,
    drawn uniformly."""
    from scenario.doubles_table import deal

    rng, fitting = random.Random(seed), two_trump_hands() if two else []
    for _ in range(deals):
        if two:
            mine, seat = rng.choice(fitting), rng.randrange(4)
            rest = [t for t in range(28) if t not in mine]
            rng.shuffle(rest)
            others = [tuple(rest[7 * k:7 * k + 7]) for k in range(3)]
            hands, side = tuple(others[:seat] + [mine] + others[seat:]), seat % 2
        else:
            hands, side = deal(rng), rng.randrange(2)
        yield Dealt(hands, rng.randrange(4), side, [rng.choice(NAMES) for _ in range(4)], zeb)


def probe(seed: int, deals: int, out: Path, partner: Answers, two: bool = False) -> None:
    """The regulars' choices on `deals` deals, each partner answering by `partner` with the styles known.
    With `two`, the deals of `dealt(two=True)`, and only the two-trump choices are kept."""
    from arena.auction import PASS

    class Forced(Answering):
        """The regular, noting the situations met; at `at` he does as told."""

        at, raises = None, False

        def bid(self, ctx, rng):
            if (where := situation(ctx, two)) is not None and (where[1] == 2) == two:
                self.met.append((ctx.seat, ctx.high_seat, where))
            if ctx.seat == self.at:
                return ctx.high_bid + 1 if self.raises else PASS
            return super().bid(ctx, rng)

    rows = []
    for index, d in enumerate(dealt(seed, deals, two, cheap())):
        regular = Forced(partner, Told(d.styles))
        regular.met = []
        if d.auction(regular) is None:
            continue
        for seat, holder, where in list(regular.met):
            regular.at, got = seat, []
            for regular.raises in (True, False):
                got.append(d.marks(d.auction(regular)))
            rows.append([index, *where, (seat - d.shaker - 1) % 4, d.styles[holder], *got])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": seed, "deals": deals, "rows": rows}) + "\n")


def fit(runs: Sequence[str], out: Path) -> None:
    total: dict[tuple, list[float]] = {}
    count: dict[tuple, list[int]] = {}
    deals = 0
    for run in runs:
        r = json.loads(Path(run).read_text())
        deals += r["deals"]
        for _, *w, _place, style, up, down in r["rows"]:
            k, w = NAMES.index(style), tuple(w)
            total.setdefault(w, [0.0] * len(NAMES))[k] += up - down
            count.setdefault(w, [0] * len(NAMES))[k] += 1
    rows = [{**dict(zip(KEYS, w)), "met": count[w], "total": total[w]} for w in sorted(total)]
    out.write_text('{"deals": %d, "styles": %s, "situations": [\n' % (deals, json.dumps(NAMES))
                   + ",\n".join(json.dumps(r) for r in rows) + "\n]}\n")


# -- the table ------------------------------------------------------------------------

def seats(arm: str) -> tuple:
    """(bid_a, play_a, bid_b, play_b) for an arm."""
    style, belief = arm.split(".")
    return StyledBidder(fixed=style == "F"), cheap(), RespondingBidder(BELIEF[belief]), cheap()


def summarize(runs: Sequence[str]) -> dict:
    by: dict[str, list[str]] = {}
    for run in runs:
        by.setdefault(_meta(run)["arm"], []).append(run)
    marks = {a: pairs(rs, "marks") for a, rs in by.items()}
    won = {a: pairs(rs, "won") for a, rs in by.items()}
    out: dict = {"arms": {}, "registered": {}}
    for arm, rs in sorted(by.items()):
        hands = [h for r in rs for g in _games(r) for h in g["hands"] if not h["forced"]]
        bids = {s: [h for h in hands if (h["bidder_team"] == h["a_team"]) == (s == "a")] for s in "ab"}
        out["arms"][arm] = {
            "batches": len(rs), "hands": len(hands), "a_margin": contrast(marks, [(1.0, arm)]),
            "contracts_per_hand": {s: len(v) / len(hands) for s, v in bids.items()},
            "made": {s: sum(h["made"] for h in v) / len(v) for s, v in bids.items()},
            "mean_bid": {s: sum(h["bid"] for h in v) / len(v) for s, v in bids.items()}}
    effects = {
        "I = (V.L - F.L) - (V.0 - F.0)": [(1, "V.L"), (-1, "F.L"), (-1, "V.0"), (1, "F.0")],
        "S = F.0 - F.L": [(1, "F.0"), (-1, "F.L")],
        "D = V.L - V.0": [(1, "V.L"), (-1, "V.0")],
        "B = F.0 - F.K": [(1, "F.0"), (-1, "F.K")],
        "baseline F.0 - F.X": [(1, "F.0"), (-1, "F.X")],
        "C = V.0 - F.0": [(1, "V.0"), (-1, "F.0")],
        "V.L - F.L": [(1, "V.L"), (-1, "F.L")]}
    for name, terms in effects.items():
        out["registered"][name] = {"marks": contrast(marks, terms), "games won": contrast(won, terms)}
    return out


def jobs(pilot: bool = False) -> list[tuple[str, int]]:
    return [(a, s) for s in (PILOT if pilot else SEEDS) for a in ARMS if a != "F.X" or s < SEEDS[20]]


def main() -> None:
    if sys.argv[1:2] not in (["probe"], ["fit"]):
        return book_batches.main(__doc__, "scenario.responding", ARMS, seats, jobs, summarize, GAMES)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--two", action="store_true", help="two-trump hands over a 30 ([[book-two-trump-raiser-2026-12-28]])")
    p.add_argument("--partner", type=Path, nargs=2, default=(ANSWERS, TWO_ANSWERS), help="the answers both regulars bid by")
    p = sub.add_parser("fit")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", type=Path, default=ANSWERS)
    a = ap.parse_args()
    probe(a.seed, a.deals, a.out, Answers.load(a.partner[0]) | Answers.load(a.partner[1]), a.two) if a.cmd == "probe" else fit(a.runs, a.out)


if __name__ == "__main__":
    main()
