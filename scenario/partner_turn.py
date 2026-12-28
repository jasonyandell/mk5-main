# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Does the regular gain by asking whose turn is next ([[book-partners-turn-2026-12-28]])?

`arena.responding.situation` says whether his partner has had his turn. Here the regular
who uses that is set against two who do not, on deals the answers were not fitted on:
  turn    the fitted answers
  blind   the same fit, both turns summed together, so the turn is all that differs
  today   the answers before this study: no turn, and fitted beside a partner who bid plainly
  coin    `turn`, but told the wrong turn on every other deal, by a coin: the chance baseline
Both regulars of a deal bid by the same arm. The other side has a style a seat.

`worth` bids each deal once for each arm and belief (known style, or flat: no memory).
Where the arms reach one contract their difference is exactly zero and nothing is played;
otherwise each contract is played out by `scenario.responding.cheap` in all four seats.
The zeros stay in every mean. `games` does the same for `turn` and `today`, with whole games
to 7 marks and a learned belief: a game whose auctions all agree is the same game twice.

    python -m scenario.partner_turn worth --today DIR --seed S --deals N --out FILE.json [--two]
    python -m scenario.partner_turn games --today DIR --seed S --games N --out FILE.json
    python -m scenario.partner_turn read --runs DIR --out FILE.json

DIR holds the two answer files of commit 5f3c04ed (`git show 5f3c04ed:arena/responding_answers.json`).
*Fence.* As `scenario.responding`: contracts are played out by seats that see their own hands.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from arena.engine import ArenaConfig, _LiveGame, run_half
from arena.play import LowestPlay
from arena.responding import ANSWERS, NAMES, TWO_ANSWERS, Answers, RespondingBidder, StyledBidder
from scenario.responding import Answering, Told, cheap, dealt
from scenario.two_trump_raiser import MOST_HANDS, per_thousand, shown

ARMS = ("turn", "blind", "today", "coin")
SEATED = ("turn", "today")              # the arms that play whole games
BELIEFS = ("known", "flat")


def flipped(a: Answers) -> Answers:
    return Answers({(*w, not spoken): t for (*w, spoken), t in a.total.items()})


def blind(a: Answers) -> Answers:
    """Both turns summed: the answer of one who does not ask."""
    other, none = flipped(a).total, [0.0] * len(NAMES)
    return Answers({w: [x + y for x, y in zip(a.total.get(w, none), other.get(w, none))] for w in a.total | other})


def before(today: Path) -> Answers:
    """The answers of 5f3c04ed, which hold no turn, given at either."""
    old = [Answers.load(today / p.name, ("ceiling", "trumps", "raise")).total for p in (ANSWERS, TWO_ANSWERS)]
    return Answers({(*w, spoken): t for total in old for w, t in total.items() for spoken in (False, True)})


def arms(today: Path) -> dict[str, Answers]:
    fitted = Answers.load() | Answers.load(TWO_ANSWERS)
    return {"turn": fitted, "blind": blind(fitted), "today": before(today)}


def worth(today: Path, seed: int, deals: int, out: Path, two: bool = False) -> None:
    """A row for each deal and belief whose contract depends on the arm: the marks of each arm, and
    where `turn` and `blind` part, the place of the bidder (0 opens, 3 shakes) and who of the two raised."""
    by, coin, rows = arms(today), random.Random(f"coin {seed}"), []
    wrong = flipped(by["turn"])
    for index, d in enumerate(dealt(seed, deals, two, cheap())):
        by["coin"] = by["turn"] if coin.random() < 0.5 else wrong
        for belief in BELIEFS:
            told = Told(d.styles, flat=belief == "flat")
            ended = {arm: d.auction(Answering(by[arm], told)) for arm in ARMS}
            if ended["turn"] is None:
                break                    # nobody opened, and every arm opens alike
            if len({(a.bids, a.winner, a.decl_id) for a in ended.values()}) == 1:
                continue
            order = [(d.shaker + 1 + k) % 4 for k in range(4)]
            t, b = ended["turn"].bids, ended["blind"].bids
            place = next((k for k, s in enumerate(order) if t[s] != b[s]), None)
            rows.append({"deal": index, "belief": belief, "marks": {arm: d.marks(a) for arm, a in ended.items()},
                         "place": place, "turn raises": None if place is None else t[order[place]] > b[order[place]]})
    write(out, {"kind": "two" if two else "deals", "seed": seed, "n": deals, "rows": rows})


def calls(seed: int, game: int, a_team: int, answers: Answers) -> list[tuple[int, ...]]:
    """The bids of the first `MOST_HANDS` hands of a game, which do not depend on how hands are played."""
    styled, regular, lowest = StyledBidder(fixed=True), RespondingBidder("learned", answers, two=True), LowestPlay()
    g = _LiveGame(game, a_team, ArenaConfig(base_seed=seed, marks_to_win=99),
                  tuple(styled if s % 2 == a_team else regular for s in range(4)))
    heard: list[tuple[int, ...]] = []
    while True:
        hand = g.hand_idx
        heard.append(tuple(g._auction.bids))
        if len(heard) == MOST_HANDS:
            return heard
        while g.hand_idx == hand:
            g.apply(lowest.choose([g.state], [g.bid_value])[0])


def games(today: Path, seed: int, n: int, out: Path) -> None:
    """The first `n` games of base seed `seed`, the regular as team 0 in odd ones: a row for each
    whose auctions depend on the arm, with his marks less the others' and whether he won, by arm."""
    by, zeb, rows = {arm: a for arm, a in arms(today).items() if arm in SEATED}, cheap(), []
    for a_team in (0, 1):
        only = [g for g in range(a_team, n, 2)
                if len({tuple(calls(seed, g, a_team, a)) for a in by.values()}) > 1]
        if not only:
            continue
        ended = {arm: run_half(a_team=a_team, cfg=ArenaConfig(base_seed=seed), only=only, play_a=zeb, play_b=zeb,
                               bid_a=StyledBidder(fixed=True), bid_b=RespondingBidder("learned", a, two=True))
                 for arm, a in by.items()}
        for i, g in enumerate(only):
            rows.append({"game": g, "marks": {arm: r[i].b_marks - r[i].a_marks for arm, r in ended.items()},
                         "won": {arm: int(not r[i].a_won) for arm, r in ended.items()}})
    write(out, {"kind": "games", "seed": seed, "n": n, "rows": rows})


def write(out: Path, run: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run) + "\n")


# -- the reads ------------------------------------------------------------------------

PAIRS = (("turn", "blind"), ("turn", "today"), ("blind", "today"), ("coin", "blind"))


def read(runs: Path) -> dict:
    """Differences in marks: per 1,000 deals, per choice on which `turn` and `blind` part, per 1,000 games."""
    rng = np.random.default_rng(0)
    n: dict[str, int] = {}
    rows: dict[str, list[dict]] = {}
    for f in sorted(runs.glob("*.json")):
        r = json.loads(f.read_text())
        n[r["kind"]] = n.get(r["kind"], 0) + r["n"]
        rows.setdefault(r["kind"], []).extend(r["rows"])

    def per(rs: list[dict], a: str, b: str, total: int, key: str = "marks") -> dict:
        x = np.array([float(r[key][a] - r[key][b]) for r in rs])
        return shown(per_thousand(x[x != 0], total, rng))

    out: dict = {"n": n}
    for kind in ("deals", "two"):
        for belief in BELIEFS if kind in n else ():
            mine = [r for r in rows[kind] if r["belief"] == belief]
            cell = out[f"{kind}, {belief}"] = {f"{a} - {b}": per(mine, a, b, n[kind]) for a, b in PAIRS}
            for name, places in (("partner still to bid", (0, 1)), ("partner has bid", (2, 3))):
                for raised in (True, False):
                    met = [r for r in mine if r["place"] in places and r["turn raises"] == raised]
                    if len(met) > 1:
                        x = np.array([float(r["marks"]["turn"] - r["marks"]["blind"]) for r in met])
                        means = x[rng.integers(0, len(x), (2000, len(x)))].mean(axis=1)
                        cell[f"{name}, turn {'raises' if raised else 'passes'}"] = {
                            "choices": len(x), "marks a choice": shown(np.array([x.mean(), *means]))}
    if "games" in n:
        out["games, learned, turn - today"] = {key: per(rows["games"], *SEATED, n["games"], key) for key in ("marks", "won")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, count in (("worth", "--deals"), ("games", "--games")):
        p = sub.add_parser(cmd)
        p.add_argument("--today", type=Path, required=True)
        p.add_argument("--seed", type=int, required=True)
        p.add_argument(count, dest="n", type=int, required=True)
        p.add_argument("--out", type=Path, required=True)
        if cmd == "worth":
            p.add_argument("--two", action="store_true", help="one regular is dealt a two-trump hand")
    r = sub.add_parser("read")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "worth":
        worth(a.today, a.seed, a.n, a.out, a.two)
    elif a.cmd == "games":
        games(a.today, a.seed, a.n, a.out)
    else:
        text = json.dumps(read(a.runs), indent=1)
        a.out.write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
