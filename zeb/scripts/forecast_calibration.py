# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: MIT

"""How well is Zeb's bid forecast calibrated under declaration 8?

Declaration 8 is doubles as their own suit with no trump power, 6-6 on top:
the Shaker game's "follow me: doubles a suit", which Zeb now plays as an
ordinary points contract. Declaration 9 (no trump, doubles high), shipped
since 0.1.0 and planned by the identical configuration, is measured the same
way as the reference.

PRE-REGISTRATION (written before any measured deal).

*Planner.* The package's non-pip plan, `config()` in
zeb/scripts/make_fixtures.py (the authority):
`Config((Rung(8, 4), Rung(160, None, 16)), "make", seed, tie="margin")`.
The study refuses to run if the authority's config differs from that.

*Deals.* `forge.zeb.game.new_game(seed)`, then `decl_id = D`, `bidder = 0`,
`trick_leader = 0`; the bid state is irrelevant and the contract is 30 for
everything. Seeds 70001 upward, disjoint from prior studies
(scenario/calibration.py used 5001-5480 and 6001-6480). Both declarations
play the same seeds, so the same hands, under their own rules.

*Forecast.* `CompiledWalt(config).analyze(state, 30)` at the opening lead,
seat 0 (the bidder): the chosen lead's tails, as the package's `forecast`.
pmake(t) is the share of belief weight whose margin is at least 2t - 42
(`tails()` in make_fixtures.py). Recorded: pmake at 30 and at 42 and the mean
margin.

*Play-out.* All four seats play the same planner through
`CompiledWalt.decide_batch`, contract 30 for every seat. One planner seed
per deal, the deal seed, shared by its four seats: every decision is a
function of (seed, situation), so the study replays bit-identically. Deals
run in parallel on threads, each with its own core at threads=1, because a
core holds one seed. The play-out's opening lead must equal the forecast's
chosen lead; a deal where it does not stops the run. Realized: the bidding
side (team 0, seats 0 and 2) ends with at least 30 points; also whether it
took all 42.

*Registered reads, per declaration.*
1. Reliability: five bins of pmake30, [0,.2) [.2,.4) [.4,.6) [.6,.8)
   [.8,1], each with N, mean forecast, realized rate and its Wilson 95%
   interval.
2. Brier score of pmake30 against the realized make; chance baselines: the
   Brier of the constant base rate (the realized rate, in sample) and 0.25,
   the Brier of p = 0.5. Skill = base-rate Brier minus Brier (positive means
   the forecast beats the base rate). 95% percentile bootstrap over deals,
   2000 resamples, seed 42, for Brier, base-rate Brier and skill.
3. Calibration in the large: mean forecast minus mean realized, with the
   same bootstrap.
4. Descriptive only, flagged: mean pmake42 against the realized all-42 rate,
   and the forecast's mean margin against the realized margin. The play-out
   targets 30, not 42, and the analysis plays past a decided contract from
   its tape, so neither is a calibration read.

*Size.* A pilot of 24 deals per declaration is timed (wall, cpu-slot's
instructions) and is the first batch: the design does not change after it,
only the batch size. Target 400 deals per declaration; N is reported. Every
batch runs through `scripts/cpu-slot --threads 12`. Rows are written as each
deal finishes; a rerun skips seeds already in its file.

    python -u -m zeb.scripts.forecast_calibration run --decl 8 --first 70001 --n 24 \\
        --out scratch/followme/8-00.jsonl
    python -u -m zeb.scripts.forecast_calibration summarize --out scratch/followme/summary.json \\
        scratch/followme/8-*.jsonl scratch/followme/9-*.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

from forge.zeb.game import apply_action, current_player, is_terminal, new_game
from scenario.compiled import CompiledWalt
from scenario.planner import Config, Rung
from zeb.scripts.make_fixtures import TARGETS, config, tails

BID = 30
WORLDS = 160
EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
RESAMPLES = 2000
Z = 1.959963984540054


def plan(decl: int, seed: int) -> Config:
    """The package's plan for `decl`, held to the registered literal."""
    cfg = config(decl, WORLDS, seed, None)
    registered = Config((Rung(8, 4), Rung(WORLDS, None, 16)), "make", seed, tie="margin")
    if cfg != registered:
        raise SystemExit(f"make_fixtures.config({decl}) is no longer the registered plan: {cfg}")
    return cfg


def deal(decl: int, seed: int, minimum: float = 0.0) -> dict:
    """Forecast at the opening lead, then play the hand out, every seat Zeb."""
    t0 = time.perf_counter()
    state = replace(new_game(seed), decl_id=decl, bidder=0, trick_leader=0)
    walt = CompiledWalt(plan(decl, seed), threads=1)
    a = walt.analyze(state, BID)
    chosen = a.outcomes[a.tile]
    p = dict(zip(TARGETS, tails(chosen, a.weights)))
    row = {"decl": decl, "seed": seed, "lead": a.tile, "pmake30": p[30], "pmake42": p[42],
           "mean": sum(m * w for m, w in zip(chosen, a.weights)) / sum(a.weights)}
    if p[30] < minimum:
        return row
    nodes, asked = walt.nodes, 0
    while not is_terminal(state):
        seat = current_player(state)
        tile, _ = walt.decide_batch([state], [BID])[0]
        if not state.play_history and tile != a.tile:
            raise AssertionError(f"seed {seed} decl {decl}: played lead {tile}, forecast lead {a.tile}")
        nodes, asked = nodes + walt.nodes, asked + (walt.nodes > 0)
        state = apply_action(state, state.hands[seat].index(tile))
    points = state.team_points
    assert sum(points) == 42, points
    return row | {"points": points[0], "made": points[0] >= BID, "all42": points[0] == 42,
                  "nodes": nodes, "planned": asked, "wall": time.perf_counter() - t0}


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done ={json.loads(line)["seed"] for line in out.read_text().splitlines()} if out.exists() else set()
    seeds = [s for s in range(args.first, args.first + args.n) if s not in done]
    workers = args.workers or int(os.environ.get("MK5_CPU_SLOT_THREADS") or 12)
    print(f"decl {args.decl}: {len(seeds)} deals to play ({len(done)} already in {out}), {workers} threads",
          flush=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool, out.open("a") as f:
        futures = [pool.submit(deal, args.decl, s) for s in seeds]
        for k, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            f.write(json.dumps(row) + "\n")
            f.flush()
            if k % 12 == 0 or k == len(seeds):
                print(f"  {k}/{len(seeds)} deals, {time.perf_counter() - t0:.0f}s", flush=True)


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p, z2 = k / n, Z * Z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


def reads(rows: list[dict]) -> dict:
    p = np.array([r["pmake30"] for r in rows])
    y = np.array([r["made"] for r in rows], dtype=float)
    n = len(rows)
    bins = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1.0 else (p <= hi))
        k, nb = int(y[m].sum()), int(m.sum())
        bins.append({"bin": [lo, hi], "n": nb, "forecast": float(p[m].mean()) if nb else None,
                     "realized": k / nb if nb else None, "wilson95": list(wilson(k, nb))})
    idx = np.random.default_rng(42).integers(0, n, size=(RESAMPLES, n))
    pb, yb = p[idx], y[idx]
    boot = {"brier": ((pb - yb) ** 2).mean(1), "base": yb.mean(1) * (1 - yb.mean(1)),
            "gap": pb.mean(1) - yb.mean(1)}
    boot["skill"] = boot["base"] - boot["brier"]
    point = {"brier": float(((p - y) ** 2).mean()), "base": float(y.mean() * (1 - y.mean())),
             "gap": float(p.mean() - y.mean())}
    point["skill"] = point["base"] - point["brier"]
    ci = {k: [float(v) for v in np.percentile(boot[k], [2.5, 97.5])] for k in boot}
    all42 = int(sum(r["all42"] for r in rows))
    return {
        "n": n, "seeds": [min(r["seed"] for r in rows), max(r["seed"] for r in rows)],
        "base_rate": float(y.mean()), "base_rate_wilson95": list(wilson(int(y.sum()), n)),
        "mean_forecast": float(p.mean()), "reliability": bins,
        "brier": point["brier"], "brier95": ci["brier"],
        "base_brier": point["base"], "base_brier95": ci["base"], "coin_brier": 0.25,
        "skill": point["skill"], "skill95": ci["skill"],
        "gap": point["gap"], "gap95": ci["gap"],
        "descriptive": {
            "mean_pmake42": float(np.mean([r["pmake42"] for r in rows])),
            "all42_rate": all42 / n, "all42_wilson95": list(wilson(all42, n)),
            "mean_forecast_margin": float(np.mean([r["mean"] for r in rows])),
            "mean_realized_margin": float(np.mean([2 * r["points"] - 42 for r in rows])),
            "nodes_per_deal": float(np.mean([r["nodes"] for r in rows])),
            "planned_decisions_per_deal": float(np.mean([r["planned"] for r in rows])),
        },
    }


def summarize(args: argparse.Namespace) -> None:
    by: dict[int, dict[int, dict]] = {}
    for path in args.rows:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            old = by.setdefault(row["decl"], {}).get(row["seed"])
            if old is not None and {k: v for k, v in old.items() if k != "wall"} != \
                    {k: v for k, v in row.items() if k != "wall"}:
                raise SystemExit(f"seed {row['seed']} decl {row['decl']} disagrees with itself across files")
            by[row["decl"]][row["seed"]] = row
    summary = {"config": "Config((Rung(8, 4), Rung(160, None, 16)), 'make', seed=deal seed, tie='margin')",
               "contract": BID, "decls": {d: reads([rows[s] for s in sorted(rows)]) for d, rows in sorted(by.items())}}
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    f2 = lambda x: f"{x:.3f}"
    for d, r in summary["decls"].items():
        lo, hi = r["base_rate_wilson95"]
        print(f"\n### Declaration {d}: N = {r['n']} deals (seeds {r['seeds'][0]}-{r['seeds'][1]})\n")
        print(f"Base rate of making 30: {f2(r['base_rate'])} [{f2(lo)}, {f2(hi)}]; "
              f"mean pmake30: {f2(r['mean_forecast'])}\n")
        print("| pmake30 bin | N | mean forecast | realized | Wilson 95% |")
        print("|---|---|---|---|---|")
        for b in r["reliability"]:
            if b["n"]:
                print(f"| [{b['bin'][0]:.1f}, {b['bin'][1]:.1f}{']' if b['bin'][1] == 1.0 else ')'} | {b['n']} | "
                      f"{f2(b['forecast'])} | {f2(b['realized'])} | [{f2(b['wilson95'][0])}, {f2(b['wilson95'][1])}] |")
            else:
                print(f"| [{b['bin'][0]:.1f}, {b['bin'][1]:.1f}{']' if b['bin'][1] == 1.0 else ')'} | 0 | - | - | - |")
        print("\n| read | value | 95% bootstrap |")
        print("|---|---|---|")
        for name, key in (("Brier", "brier"), ("Brier of the base rate", "base_brier"),
                          ("skill (base-rate Brier minus Brier)", "skill"),
                          ("mean forecast minus realized", "gap")):
            print(f"| {name} | {r[key]:+.4f} | [{r[key + '95'][0]:+.4f}, {r[key + '95'][1]:+.4f}] |")
        print("| Brier of p = 0.5 | 0.2500 | - |")
        x = r["descriptive"]
        print(f"\nDescriptive: mean pmake42 {f2(x['mean_pmake42'])} vs all-42 rate {f2(x['all42_rate'])} "
              f"[{f2(x['all42_wilson95'][0])}, {f2(x['all42_wilson95'][1])}]; mean forecast margin "
              f"{x['mean_forecast_margin']:+.2f} vs realized {x['mean_realized_margin']:+.2f}; "
              f"{x['planned_decisions_per_deal']:.1f} planned decisions and {x['nodes_per_deal']:.3g} nodes per deal.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--decl", type=int, required=True, choices=(8, 9, 10))
    r.add_argument("--first", type=int, required=True)
    r.add_argument("--n", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=0, help="threads; default cpu-slot's --threads, else 12")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    s.add_argument("rows", nargs="+")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else summarize(args)


if __name__ == "__main__":
    main()
