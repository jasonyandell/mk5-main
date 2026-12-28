# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Zeb's price on each of the book's rules, over the 250,000-deal pour ([[repaired-book]]).

`walk` asks every rule of the page (`silas/examples/book/exceptions.json` names them) at each
position Zeb planned, for the tiles it allows. One file a part: a row a position, the pour's own
`actions` and `q` (the bidder's side's estimated chance to make, per legal tile), and for each
rule the mask of the tiles it allows, 0 where it is silent.

`read` prices them. A row counts for a rule where the rule speaks and the score has not decided
the bid. Zeb's best set B is every tile of the highest value to the mover's side.
  random            |book| / |legal|
  Zeb               |B and book| / |B|
  chance-corrected  (Zeb - random) / (1 - random)
  for, indifferent, against   B inside the rule's set, on both sides of it (or every legal tile
                    ties), outside it
  price             the best value in the rule's set less the best value of all
Intervals: 95%, bootstrap over deals. `--before DIR` reads an earlier walk of the same pour and
says where each rule now speaks or allows something else, and Zeb's price on those rows.

The rules are compiled into `scenario_core`, so build it from this checkout first:

    uv pip install --python scratch/venv/bin/python --reinstall-package scenario_core --no-deps ./scenario/core
    P=scratch/venv/bin/python
    for c in 0 1 2 3 4; do for p in 0 1 2 3 4 5; do
      scripts/cpu-slot --threads 1 -- $P -u -m scenario.book_prices walk --atlas DIR --chunk $c --part $p --out OUT &
    done; done; wait
    scripts/cpu-slot --threads 1 -- $P -u -m scenario.book_prices read --runs OUT --out OUT/prices.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BOOK = Path(__file__).resolve().parents[1] / "silas" / "examples" / "book"
CHUNKS = ("pour_make_netfield_s100001_d50000", "zeb200k/pour_s200001_d50000", "zeb200k/pour_s250001_d50000",
          "zeb200k/pour_s300001_d50000", "zeb200k/pour_s350001_d50000")
BIDDER, BID = 0, 30
BUDGET = 10_000_000
REPS = 1000
ROW = ("deal", "k", "seat", "banked", "actions", "q")


def rules() -> list[str]:
    """The page's eighteen. `first-lead` has its exception deals elsewhere."""
    exceptions = json.loads((BOOK / "exceptions.json").read_text())["exceptions"]
    return sorted({"first-lead"} | {e["policy"] for e in exceptions})


def seed(chunk: int) -> str:
    return CHUNKS[chunk].split("_")[-2]


def walk(pour: Path, part: int, parts: int, names: list[str]) -> dict[str, np.ndarray]:
    from scenario_core import SilasFrame, SilasPolicy

    texts = [(BOOK / f"{n}.silas").read_text() for n in names]
    policies = [[SilasPolicy(t, d) for t in texts] for d in range(7)]
    with np.load(pour / "pour.npz") as z:
        col = {c: z[c] for c in ("hands", "decl", "plays", "deal", "n_plays", "n_actions", "actions", "q")}
    total = len(col["hands"])
    lo, hi = part * total // parts, (part + 1) * total // parts
    end = np.cumsum(col["n_actions"].astype(np.int64))
    rows = np.lexsort((col["n_plays"], col["deal"]))
    rows = rows[(col["deal"][rows] >= lo) & (col["deal"][rows] < hi)]
    out = dict(deal=col["deal"][rows].astype(np.int32), k=col["n_plays"][rows].astype(np.int8),
               seat=np.zeros(len(rows), np.int8), banked=np.zeros((len(rows), 2), np.int16),
               actions=np.full((len(rows), 7), -1, np.int8), q=np.full((len(rows), 7), np.nan),
               allowed=np.zeros((len(rows), len(names)), np.uint32))
    for i, p in enumerate(rows):
        d, k = int(col["deal"][p]), int(col["n_plays"][p])
        plays = [(int(s), int(t)) for s, t in col["plays"][d]]
        seat, decl = plays[k][0], int(col["decl"][d])
        hand = int(col["hands"][d][seat]) & ~sum(1 << t for s, t in plays[:k] if s == seat)
        n = int(col["n_actions"][p])
        legal = col["actions"][end[p] - n:end[p]]
        frame = SilasFrame(decl, seat, hand, BIDDER, BID, plays[:k])
        out["seat"][i], out["banked"][i] = seat, frame.banked
        out["actions"][i, :n], out["q"][i, :n] = legal, col["q"][end[p] - n:end[p]]
        may = sum(1 << int(t) for t in legal)
        for j, policy in enumerate(policies[decl]):
            layer, tiles = policy.allowed(frame, BUDGET)
            if layer in ("fallback", "exact"):
                continue
            mask = sum(1 << t for t in tiles)
            assert mask and not mask & ~may, f"{names[j]} at deal {d}, play {k}: {tiles} of {legal.tolist()}"
            out["allowed"][i, j] = mask
    return out


def load(runs: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Every part joined: the positions, and each rule's masks. Reads the walk of 2026-10-13 too,
    whose policies were named `book:RULE` beside the older gates."""
    parts, masks = [], []
    names = None
    for chunk in range(len(CHUNKS)):
        files = sorted(runs.glob(f"{seed(chunk)}.p*.npz"), key=lambda at: int(at.stem.split(".p")[1]))
        assert files, f"no walk of {CHUNKS[chunk]} in {runs}"
        for at in files:
            policies = [p.removeprefix("book:") for p in json.loads(at.with_suffix(".json").read_text())["policies"]]
            assert names in (None, policies), f"{at}: other rules"
            names = policies
            with np.load(at) as z:
                row = {c: z[c] for c in ROW}
                masks.append(np.where(z["rule"] >= 0, z["allowed"], 0) if "rule" in z else z["allowed"])
            row["cluster"] = row["deal"].astype(np.int64) + 1_000_000 * chunk
            parts.append(row)
    allowed = np.concatenate(masks).astype(np.int64)
    return ({c: np.concatenate([p[c] for p in parts]) for c in parts[0]},
            {n: allowed[:, names.index(n)] for n in rules()})


def measures(rows: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """What each row says of a rule that speaks there."""
    actions = rows["actions"].astype(np.int64)
    legal = actions >= 0
    value = np.where(legal, np.where(rows["seat"][:, None] % 2 == BIDDER % 2, rows["q"], 1.0 - rows["q"]), -np.inf)
    best = value.max(1)
    top = legal & (value == best[:, None])
    book = legal & ((mask[:, None] >> np.where(legal, actions, 0)) & 1).astype(bool)
    both, tied = (top & book).sum(1), top.sum(1)
    dead = tied == legal.sum(1)
    inside = ~dead & (both == tied)
    outside = ~dead & (both == 0)
    return {"random": book.sum(1) / legal.sum(1), "zeb": both / tied, "for": inside,
            "indifferent": ~inside & ~outside, "against": outside,
            "price": np.where(book, value, -np.inf).max(1) - best}


def live(rows: dict[str, np.ndarray]) -> np.ndarray:
    return (rows["banked"][:, 0] < BID) & (rows["banked"][:, 1] <= 42 - BID)


def price(rows: dict[str, np.ndarray], mask: np.ndarray, reps: int = REPS) -> dict:
    """One rule over the live rows where it speaks (`mask` is not 0)."""
    keep = (mask != 0) & live(rows)
    n = int(keep.sum())
    out: dict = {"spoke": int((mask != 0).sum()), "n": n}
    if not n:
        return out
    m = measures({c: rows[c][keep] for c in ("actions", "seat", "q")}, mask[keep])
    out |= {k: float(v.mean()) for k, v in m.items()}
    out["chance_corrected"] = (out["zeb"] - out["random"]) / (1 - out["random"]) if out["random"] < 1 else None
    if reps:
        deals, at = np.unique(rows["cluster"][keep], return_inverse=True)
        sums = np.stack([np.bincount(at, v) for v in (np.ones(n), m["random"], m["zeb"], m["price"])])
        rng = np.random.default_rng(20261013)
        draws = np.stack([sums @ np.bincount(rng.integers(0, len(deals), len(deals)), minlength=len(deals))
                          for _ in range(reps)])
        r, z, p = (draws[:, 1:] / draws[:, :1]).T
        out["price_ci"] = np.percentile(p, [2.5, 97.5]).tolist()
        out["chance_corrected_ci"] = np.percentile((z - r) / (1 - r), [2.5, 97.5]).tolist()
    return out


def moved(rows: dict[str, np.ndarray], old: np.ndarray, new: np.ndarray) -> dict:
    """Where a rule changed, over every row, and Zeb's price on the changed live rows, old set and new."""
    both = (old != 0) & (new != 0)
    out: dict = {"same": int((both & (old == new)).sum())}
    for kind, at in (("silent now", (old != 0) & (new == 0)), ("speaks now", (old == 0) & (new != 0)),
                     ("other tiles", both & (old != new))):
        out[kind] = {"rows": int(at.sum())}
        for when, mask in (("old", old), ("new", new)):
            if (at & (mask != 0)).any():
                out[kind][when] = price(rows, np.where(at, mask, 0), reps=0)
    return out


def number(x: float, digits: int) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def table(prices: dict[str, dict]) -> str:
    """The page's table, the rules Zeb sides with first."""
    lines = ["| rule | positions | chance-corrected | for / indifferent / against, % | price |", "|---|---|---|---|---|"]
    for rule, p in sorted(prices.items(), key=lambda e: -e[1].get("chance_corrected", -9)):
        if not p["n"]:
            lines.append(f"| `{rule}` | none | | | the pour has no bid of marks |")
            continue
        cells = [" ".join((number(p[c], d), "[" + ", ".join(number(x, d) for x in p[f"{c}_ci"]) + "]"))
                 for c, d in (("chance_corrected", 2), ("price", 3))]
        split = " / ".join(f"{100 * p[s]:.0f}" for s in ("for", "indifferent", "against"))
        lines.append(f"| `{rule}` | {p['n']:,} | {cells[0]} | {split} | {cells[1]}{'†' if p['price'] > -0.015 else ''} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="do", required=True)
    w = sub.add_parser("walk")
    w.add_argument("--atlas", type=Path, required=True, help="the directory that holds the five pours")
    w.add_argument("--chunk", type=int, choices=range(len(CHUNKS)), required=True)
    w.add_argument("--part", type=int, required=True)
    w.add_argument("--parts", type=int, default=6)
    w.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("read")
    r.add_argument("--runs", type=Path, required=True)
    r.add_argument("--before", type=Path)
    r.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.do == "walk":
        a.out.mkdir(parents=True, exist_ok=True)
        names = rules()
        rows = walk(a.atlas / CHUNKS[a.chunk], a.part, a.parts, names)
        at = a.out / f"{seed(a.chunk)}.p{a.part}.npz"
        np.savez_compressed(at, **rows)
        at.with_suffix(".json").write_text(json.dumps({"policies": names, "positions": len(rows["deal"])}) + "\n")
        print(at, len(rows["deal"]), "positions", flush=True)
        return
    rows, now = load(a.runs)
    out: dict = {"positions": len(rows["deal"]), "prices": {n: price(rows, m) for n, m in now.items()}}
    print(table(out["prices"]))
    if a.before:
        old_rows, old = load(a.before)
        for c in ("cluster", "k", "seat", "banked", "actions"):
            assert np.array_equal(rows[c], old_rows[c]), f"another walk: {c}"
        assert np.array_equal(rows["q"], old_rows["q"], equal_nan=True), "another pour: q"
        out["before"] = {n: price(old_rows, m) for n, m in old.items()}
        out["moved"] = {n: moved(rows, old[n], now[n]) for n in now}
        print("\nbefore\n" + table(out["before"]) + "\n")
        for n, m in out["moved"].items():
            print(n, json.dumps(m))
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
