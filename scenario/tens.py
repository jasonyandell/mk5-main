# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The lead at an overbidder's tens ([[book-lead-at-the-tens-2026-12-28]], assumption A1 in play).

`arena.tens` has the bidders and the regular. This file prices his two leads against
each style, then seats him.

**The leads** (`probe`, `read`, `fit`). Random deals; team 0 bids by `thirty_five` with a style drawn
per seat, team 1 plainly, and the deal is kept when team 0 wins at 35 or more. It is played
by Zeb's plan on 16 worlds. At every lead where a setter could call for a ten or
not (`arena.tens.options`), the hand is played out both ways. `d` is how much oftener the
ten-calling lead sets him.

**The table** (`arena`, `queue`, `summarize`). As `scenario.responding`: team A bids with a style, F
(one a seat, kept all game) or V (afresh every hand); team B bids plainly and leads by the answers,
with a belief about the bidder: 0 flat, L learned in the game, K known, X random held as known.

PRE-REGISTRATION (committed before any batch of the seeds below; a 600-deal timing probe on seed 1 is
excluded). The answers are fitted on `FIT_SEEDS` alone.
  The leads  on `TEST_SEEDS`, 40 files of 5,000 deals; intervals are bootstraps over contracts.
             Primary: for a low tile (not a double) that calls for a ten, d(loose) - d(sound). The
             book predicts it is above 0: the same tile is a better lead at a known overbidder.
             Second: d(loose) > 0 for the low tile, "go for those ten-counts first" (p. 48);
             d(sound) < 0, "think twice" (p. 47). Doubles, first leads and all leads are reported too.
  The table  team A's marks a game, over game pairs, 95% bootstrap; I, S, D, B, the baseline
             F.0 - F.X and the check V.0 - F.0 as `scenario.responding` defines them.
             Primary: S = F.0 - F.L > 0, what learning a fixed bidder earns by the lead alone. Then
             I = S + D. A knower's bound is B = F.0 - F.K. All are likely small: at most one lead or so
             in three hands turns on the style.
An interval that covers 0 is a null and is reported with its interval. A failed batch is dropped, not rerun.
All batches run before any effect is read.
Amended after the fit and before any test file was read: the table is not run. On the fitted deals the
answers for the two styles agree in sign nearly everywhere, so knowing the style changes 1,788 leads of 34,015
and is worth 18 marks in 200,000 deals, in the very sample it was fitted to. B is therefore about 0.001 marks
a game, far under what 4,000 pairs can see. The leads on `TEST_SEEDS` stand as registered.

**The double** (`probe --doubles`, `doubles`; [[book-double-for-a-ten-2026-12-28]]). Page 47: lead a double that calls
for a ten, to make the bidder trump in and come to his off. That is the 6-6 or the 4-4 while the 6-4 is out.
On the files above always leading it set 0.022 more than Zeb's own tile, unregistered, at 35 and up on 16 worlds.

PRE-REGISTRATION OF THE DOUBLE (committed before any file of `DOUBLE_SEEDS`; the timing seed 1 is excluded).
  Deals      as for the leads, kept from 30 up (`--least 30`); 40 files of 5,000 deals. Three Zebs meet the same deals and
             contracts, each in all four seats: `16` and `160` worlds, else alike, and `deployed`, Zeb 0.3.0 as the package
             plays it (160 worlds drawn by reading the plays). Seeds are disjoint from every set above.
  Estimate   d = the share set when the double is always led less the share set by Zeb's own tile, over the leads where the
             best ten-calling tile is a double (`options`); 0 at a lead where Zeb plays the double himself. 95%
             bootstrap over contracts, 4,000 draws. Zeb's own tile is the baseline: a Zeb with no gap has d <= 0.
  Primary    d > 0 at 160 worlds, at 30-34 and at 35+, two tests, each read alone. It holds in a range if
             the interval is above 0.
  Second     d(160) - d(16) in each range, resampling the shared contracts together; d for `deployed`, which decides
             whether Players hears of a gap in Zeb; d(30-34) - d(35+); first and later leads of his side.
  An interval that covers 0 is a null and is reported with its interval. A failed file is dropped from all three Zebs, not
  rerun. No effect is read until every file has run.
Amended at 04:32 on 2026-12-28, about 20 of 120 files in, no effect read: the Mac is crowded, so `16` and `160` run
first, `deployed` after them, and no file starts after 05:15. `160` is read beside `16` on the seeds both finished, and
`deployed` beside `16` on the seeds those two finished. Files an interrupted queue never wrote were run again.

*Fence.* Both leads are played out by seats that see their own hands, and averaged
over deals; no clairvoyant value is used ([[strategy-fusion-fence]]).

    python -u -m scenario.tens probe --seed S --deals N --out FILE.json
    python -u -m scenario.tens fit --runs FILE... [--out arena/tens_answers.json]
    python -u -m scenario.tens read --runs FILE... --out FILE.json
    python -u -m scenario.tens probe --doubles --least 30 --zeb 160 --seed S --out DIR/160/S.json
    python -u -m scenario.tens doubles --runs DIR --out FILE.json
    python -u -m scenario.tens arena --arm F.L --seed S --games G --out DIR
    python -u -m scenario.tens queue --root DIR [--pilot]
    python -u -m scenario.tens summarize --runs DIR... --out FILE.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from arena.responding import NAMES, PlainBidder
from arena.tens import ANSWERS, JUMP, TensPlay, ThirtyFiveBidder, calls_ten, options, thirty_five
from scenario import book_batches, responding
from scenario.responding import ARMS, BELIEF, cheap
from scenario.small_n import player

FIT_SEEDS = tuple(range(9400, 9440))
TEST_SEEDS = tuple(range(9500, 9540))
DOUBLE_SEEDS = tuple(range(9700, 9740))
DEALS = 5000                             # random deals a probe file
PILOT = (9600,)
SEEDS = tuple(range(9601, 9641))         # 40 batches an arm, 4,000 game pairs (F.X: 20)
GAMES = 100
KEYS = ("double", "first", "price")
ZEBS = {"16": cheap, "160": lambda: cheap(160), "deployed": player}


# -- the two leads --------------------------------------------------------------------

def finish(states: list, bids: list[int], zeb, forks: list | None = None, least: int = JUMP) -> list[bool]:
    """Play every state out by `zeb`; whether each bid was set. With `forks`, note each
    choice of lead met: [index, situation, the state, the ten-calling tile, the other, the tile played]."""
    from forge.zeb.game import apply_action, is_terminal

    states = list(states)
    while live := [i for i, s in enumerate(states) if not is_terminal(s)]:
        slots = zeb.choose([states[i] for i in live], [bids[i] for i in live])
        for i, slot, q in zip(live, slots, zeb.last_values):
            s = states[i]
            tile = s.hands[(s.trick_leader + len(s.current_trick)) % 4][slot]
            if forks is not None and (met := options(s, bids[i], tile, q, least)) is not None:
                forks.append([i, *met[:1], s, *met[1:], tile])
            states[i] = apply_action(s, slot)
    return [s.team_points[s.bidder % 2] < b for s, b in zip(states, bids)]


def probe(seed: int, deals: int, out: Path, zeb, least: int = JUMP, doubles: bool = False) -> None:
    """Kept contracts are counted in `kept`; those played are in `table`. With `doubles` only the leads whose
    ten-calling tile is a double are played both ways, and a contract that cannot hold one is not played."""
    from arena.auction import MIN_BID, ONE_MARK, PASS, run_auction
    from arena.hand_metrics import DOMINO_IS_DOUBLE
    from forge.zeb.game import apply_action
    from scenario.doubles_table import deal, start

    class Held(PlainBidder):
        def __init__(self, name):
            self.name = name

        def bid(self, ctx, rng):
            target = max(MIN_BID, ctx.high_bid + 1)
            return thirty_five(self.name, ctx.hand, target) if target <= ONE_MARK else PASS

    rng, plain = random.Random(seed), PlainBidder()
    states, bids, styles, kept = [], [], [], []
    for _ in range(deals):
        hands, shaker, held = deal(rng), rng.randrange(4), [rng.choice(NAMES) for _ in range(4)]
        a = run_auction(hands, shaker, tuple(plain if s % 2 else Held(held[s]) for s in range(4)), random.Random(0))
        if a is None or a.winner % 2 or not least <= a.high_bid <= ONE_MARK:
            continue
        kept.append([a.high_bid, held[a.winner]])
        s = start(hands, shaker, a.bids, a.winner, a.high_bid, a.decl_id)
        # Tiles only leave a hand, so a setter who has no such double now never leads one.
        if doubles and not any(DOMINO_IS_DOUBLE[t] and calls_ten(replace(s, trick_leader=seat), t)
                               for seat in ((a.winner + 1) % 4, (a.winner + 3) % 4) for t in hands[seat]):
            continue
        states.append(s)
        bids.append(a.high_bid)
        styles.append(held[a.winner])
    forks: list = []
    base = finish(states, bids, zeb, forks, least)
    forks = [f for f in forks if f[1][0] or not doubles]
    # Zeb is deterministic, so the lead he chose ends as the hand did; only the other is played.
    turned = [apply_action(s, s.hands[s.trick_leader].index(other if tile == ten else ten))
              for _, _, s, ten, other, tile in forks]
    ends = finish(turned, [bids[f[0]] for f in forks], zeb)
    rows = []
    for (i, where, _, ten, other, tile), end in zip(forks, ends):
        by_ten, by_other = (base[i], end) if tile == ten else (end, base[i])
        rows.append([i, *where, styles[i], int(by_ten), int(by_other), int(tile == ten), ten, other])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seed": seed, "deals": deals, "contracts": {n: styles.count(n) for n in NAMES},
                               "set": {n: sum(b for b, s in zip(base, styles) if s == n) for n in NAMES},
                               "kept": kept, "table": [[b, n, int(s)] for b, n, s in zip(bids, styles, base)],
                               "rows": rows}) + "\n")


def fit(runs: Sequence[str], out: Path) -> None:
    """The summed marks (two a set) of calling for the ten over not, by situation and style."""
    total: dict[tuple, list[int]] = {}
    count: dict[tuple, list[int]] = {}
    for run in runs:
        for _, double, first, price, style, ten, other, *_ in json.loads(Path(run).read_text())["rows"]:
            k, w = NAMES.index(style), (double, first, price)
            total.setdefault(w, [0] * len(NAMES))[k] += 2 * (ten - other)
            count.setdefault(w, [0] * len(NAMES))[k] += 1
    rows = [{**dict(zip(KEYS, w)), "met": count[w], "total": total[w]} for w in sorted(total)]
    out.write_text('{"styles": %s, "situations": [\n' % json.dumps(NAMES)
                   + ",\n".join(json.dumps(r) for r in rows) + "\n]}\n")


def read(runs: Sequence[str]) -> dict:
    """d by style, and loose less sound, with 95% intervals over contracts, for all leads and by kind."""
    rows, contracts, sets = [], dict.fromkeys(NAMES, 0), dict.fromkeys(NAMES, 0)
    for run in runs:
        r = json.loads(Path(run).read_text())
        rows += [((r["seed"], i), double, first, price, style, ten, other, his)
                 for i, double, first, price, style, ten, other, his, *_ in r["rows"]]
        for n in NAMES:
            contracts[n] += r["contracts"][n]
            sets[n] += r["set"][n]
    rng = np.random.default_rng(42)

    def boot(kept: list) -> dict:
        """Ratio of sums over contracts, resampling contracts within a style."""
        out, draws = {}, {}
        for name in NAMES:
            by: dict = {}
            for key, *_, style, ten, other, his in kept:
                if style == name:
                    c = by.setdefault(key, [0, 0, 0, 0, 0])
                    for j, v in enumerate((1, ten, other, his, ten - other)):
                        c[j] += v
            if len(by) < 2:
                return {"leads": len(kept)}
            m = np.array(list(by.values()), float)
            weight = np.array([rng.multinomial(len(m), [1 / len(m)] * len(m)) for _ in range(4000)])
            sums = weight @ m
            draws[name] = sums[:, 4] / sums[:, 0]
            s = m.sum(axis=0)
            out[name] = {"leads": int(s[0]), "set by ten": s[1] / s[0], "set by other": s[2] / s[0],
                         "Zeb calls the ten": s[3] / s[0], "d": s[4] / s[0],
                         "ci": np.percentile(draws[name], [2.5, 97.5]).tolist()}
        gap = draws["loose"] - draws["sound"]
        out["loose - sound"] = {"d": out["loose"]["d"] - out["sound"]["d"], "ci": np.percentile(gap, [2.5, 97.5]).tolist()}
        return out

    kinds = {"all": lambda r: True, "low tile": lambda r: not r[1], "double": lambda r: r[1],
             "first lead": lambda r: r[2], "low tile, first lead": lambda r: not r[1] and r[2]}
    return {"files": len(runs), "contracts": contracts, "set": sets,
            "d": {k: boot([r for r in rows if keep(r)]) for k, keep in kinds.items()}}


def doubles(root: Path, zebs: tuple[str, str]) -> dict:
    """Always leading the double less Zeb's own tile, by Zeb, bid and lead, on the seeds both `zebs` finished."""
    seeds = [s for s in DOUBLE_SEEDS if all((root / z / f"{s}.json").exists() for z in zebs)]
    files = {z: {s: json.loads((root / z / f"{s}.json").read_text()) for s in seeds} for z in zebs}
    ranges = {"30-34": lambda b: b < JUMP, "35+": lambda b: b >= JUMP, "all": lambda b: True}
    leads = {"all": lambda first: True, "first": lambda first: first, "later": lambda first: not first}
    rng, out = np.random.default_rng(42), {"seeds": seeds, "contracts": {}, "d": {}, "less": {}}
    draws: dict = {}

    def note(value: float, drawn: np.ndarray) -> dict:
        return {"d": value, "ci": np.percentile(drawn, [2.5, 97.5]).tolist()}

    for name, inside in ranges.items():
        shared = files[zebs[0]].values()
        out["contracts"][name] = {
            "kept": sum(inside(b) for r in shared for b, _ in r["kept"]),
            "played": sum(inside(b) for r in shared for b, *_ in r["table"]),
            "set": {z: sum(s for r in files[z].values() for b, _, s in r["table"] if inside(b)) for z in zebs}}
        for when, keep in leads.items():
            # Per contract and Zeb: the leads, those set by the double, by his own tile, and those where it is the double.
            by: dict = {}
            for k, z in enumerate(zebs):
                for s, r in files[z].items():
                    for i, double, first, _, _, ten, other, his, *_ in r["rows"]:
                        if double and keep(first) and inside(r["table"][i][0]):
                            c = by.setdefault((s, i), np.zeros((len(zebs), 4)))
                            c[k] += (1, ten, ten if his else other, his)
            m = np.array(list(by.values()))
            sums = np.array([np.tensordot(rng.multinomial(len(m), [1 / len(m)] * len(m)), m, 1) for _ in range(4000)])
            total, drawn = m.sum(axis=0), (sums[..., 1] - sums[..., 2]) / sums[..., 0]
            draws[name, when] = drawn
            for k, z in enumerate(zebs):
                n, ten, own, his = total[k]
                out["d"][f"{z}, {name}, {when} leads"] = {
                    "contracts": int((m[:, k, 0] > 0).sum()), "leads": int(n), "set by the double": ten / n,
                    "set by Zeb's tile": own / n, "Zeb leads it": his / n, **note((ten - own) / n, drawn[:, k])}
    for when in leads:
        def d(z, name):
            return out["d"][f"{z}, {name}, {when} leads"]["d"]
        for name in ranges:
            for k, z in list(enumerate(zebs))[1:]:
                gap = draws[name, when][:, k] - draws[name, when][:, 0]
                out["less"][f"{z} - {zebs[0]}, {name}, {when} leads"] = note(d(z, name) - d(zebs[0], name), gap)
        for k, z in enumerate(zebs):   # the two ranges share no contract
            gap = draws["30-34", when][:, k] - draws["35+", when][:, k]
            out["less"][f"30-34 - 35+, {z}, {when} leads"] = note(d(z, "30-34") - d(z, "35+"), gap)
    return out


# -- the table ------------------------------------------------------------------------

def seats(arm: str) -> tuple:
    """(bid_a, play_a, bid_b, play_b) for an arm."""
    style, belief = arm.split(".")
    return ThirtyFiveBidder(fixed=style == "F"), cheap(), PlainBidder(), TensPlay(cheap(), BELIEF[belief])


def jobs(pilot: bool = False) -> list[tuple[str, int]]:
    return [(a, s) for s in (PILOT if pilot else SEEDS) for a in ARMS if a != "F.X" or s < SEEDS[20]]


def main() -> None:
    if sys.argv[1:2] not in (["probe"], ["fit"], ["read"], ["doubles"]):
        return book_batches.main(__doc__, "scenario.tens", ARMS, seats, jobs, responding.summarize, GAMES)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--deals", type=int, default=DEALS)
    p.add_argument("--zeb", choices=ZEBS, default="16")
    p.add_argument("--least", type=int, default=JUMP)
    p.add_argument("--doubles", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    for name in ("fit", "read"):
        p = sub.add_parser(name)
        p.add_argument("--runs", nargs="+", required=True)
        p.add_argument("--out", type=Path, default=ANSWERS)
    p = sub.add_parser("doubles")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.seed, a.deals, a.out, ZEBS[a.zeb](), a.least, a.doubles)
    elif a.cmd == "fit":
        fit(a.runs, a.out)
    elif a.cmd == "doubles":
        a.out.write_text(json.dumps({z: doubles(a.runs, ("16", z)) for z in ("160", "deployed")}, indent=1) + "\n")
    else:
        a.out.write_text(json.dumps(read(a.runs), indent=1) + "\n")


if __name__ == "__main__":
    main()
