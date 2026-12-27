#!/usr/bin/env python3
# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Test Jason's '<3 real decisions per player per hand' hypothesis on Walt pours.

Reads one or more pour directories (each containing `pour.npz` and `manifest.json`)
using only the Python standard library. For every deal, replays the 28 plays under
the deal's declaration (`decl`) to derive the acting seat from actual trick winners
(never assuming `n_plays % 4`), cross-checking against the recorded seat in `plays`.

For each non-forced position (`n_actions > 1`), compares Walt's best legal action
against the second-best action in mover units (`sign * q`, where `sign = +1` for
bidder/partner and `-1` for opponents) and tests whether the gap exceeds:
  - paired per-world sampling noise: `gap > 2 * SE` from `outcomes` and `weights`
    (reported both exact-aware, where enumerated fibers with `n_worlds < sampled_n`
    have `SE = 0`, and raw, applying the paired SE formula to every position),
  - fixed Q-gap thresholds (default: 0.02, 0.05, 0.10).

Counts are aggregated per (deal, seat) and broken down by seat role (bidder,
partner, opponents — plus left/right opponent and overall per-player) and by
declaration family (`pip` vs `dtnt`).

Usage:
    python3 -u scripts/decisions_per_hand.py scratch/research-night/empirical/pour40
    python3 -u scripts/decisions_per_hand.py --chunks-dir scratch/lem/pour-a/chunks --sample-chunks 20 --seed 20261227
"""
from __future__ import annotations

import argparse
import array
import ast
import json
import math
import random
import re
import struct
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

N_TILES = 28
N_PLAYS = 28
HAND_TOTAL = 42

DOUBLES_TRUMP = 7
DOUBLES_SUIT = 8
NO_TRUMP = 9
NO_TRUMP_DOUBLES_LOW = 10
N_DECLS = 11
CALLED = 7

DEFAULT_THRESHOLDS = (0.02, 0.05, 0.10)
BAR_SE = 2.0
DEFAULT_SAMPLED_N = 512


# -- Texas 42 trick-winner rules (mirrors scenario/core/src/rules.rs) ----------------


def pips(tile_id: int) -> tuple[int, int]:
    """(high, low) pips for triangular tile id 0..27."""
    high = 0
    while (high + 1) * (high + 2) // 2 <= tile_id:
        high += 1
    return high, tile_id - high * (high + 1) // 2


class DeclRules:
    """Minimal trick-resolution tables for one declaration (0..10)."""

    __slots__ = ("decl", "led_suit", "rank")

    def __init__(self, decl: int) -> None:
        if not 0 <= decl < N_DECLS:
            raise ValueError(f"invalid declaration id: {decl}")
        self.decl = decl
        tile_pips = [pips(t) for t in range(N_TILES)]

        def called(t: int) -> bool:
            hi, lo = tile_pips[t]
            if decl in (DOUBLES_TRUMP, DOUBLES_SUIT):
                return hi == lo
            if decl in (NO_TRUMP, NO_TRUMP_DOUBLES_LOW):
                return False
            return hi == decl or lo == decl

        def follows(t: int, led: int) -> bool:
            hi, lo = tile_pips[t]
            if led == CALLED:
                return called(t)
            return (hi == led or lo == led) and not called(t)

        def in_pips(t: int) -> int:
            hi, lo = tile_pips[t]
            if hi != lo:
                return hi + lo
            return 0 if decl == NO_TRUMP_DOUBLES_LOW else 14

        def rank_of(t: int, led: int) -> int:
            if decl <= DOUBLES_TRUMP and called(t):
                return 32 + (tile_pips[t][0] if decl == DOUBLES_TRUMP else in_pips(t))
            if follows(t, led):
                return 16 + (tile_pips[t][0] if led == CALLED else in_pips(t))
            return 0

        self.led_suit = tuple(
            CALLED if called(t) else tile_pips[t][0] for t in range(N_TILES)
        )
        self.rank = tuple(
            tuple(rank_of(t, led) for t in range(N_TILES)) for led in range(8)
        )

    def winner_offset(self, t0: int, t1: int, t2: int, t3: int) -> int:
        """Index (0..3) in play order of the winning tile; first max wins ties."""
        ranks = self.rank[self.led_suit[t0]]
        best_i = 0
        best_r = ranks[t0]
        r1 = ranks[t1]
        if r1 > best_r:
            best_i, best_r = 1, r1
        r2 = ranks[t2]
        if r2 > best_r:
            best_i, best_r = 2, r2
        r3 = ranks[t3]
        if r3 > best_r:
            best_i = 3
        return best_i


_RULES_CACHE: dict[int, DeclRules] = {}


def rules_for(decl: int) -> DeclRules:
    r = _RULES_CACHE.get(decl)
    if r is None:
        r = DeclRules(decl)
        _RULES_CACHE[decl] = r
    return r


def derive_seats_for_deal(
    tiles: Sequence[int],
    decl: int,
    bidder: int,
    recorded_seats: Sequence[int] | None = None,
) -> list[int]:
    """Derive the acting seat for all 28 plays from trick winners in plays + decl.

    If `recorded_seats` is provided, verifies every play's derived seat matches it.
    """
    if len(tiles) != N_PLAYS:
        raise ValueError(f"expected {N_PLAYS} plays, got {len(tiles)}")
    rules = rules_for(decl)
    seats = [0] * N_PLAYS
    leader = bidder
    for trick_idx in range(7):
        base = trick_idx * 4
        t0, t1, t2, t3 = tiles[base], tiles[base + 1], tiles[base + 2], tiles[base + 3]
        for off in range(4):
            s = (leader + off) % 4
            k = base + off
            if recorded_seats is not None and recorded_seats[k] != s:
                raise ValueError(
                    f"derived seat {s} != recorded seat {recorded_seats[k]} "
                    f"at play {k} (decl={decl}, trick={trick_idx})"
                )
            seats[k] = s
        leader = (leader + rules.winner_offset(t0, t1, t2, t3)) % 4
    return seats


# -- Pure-stdlib .npy / .npz reader --------------------------------------------------

_DTYPE_TO_TYPECODE = {
    "|i1": "b",
    "<i1": "b",
    "|u1": "B",
    "<u1": "B",
    "<i2": "h",
    "<u2": "H",
    "<i4": "i",
    "<u4": "I",
    "<i8": "q",
    "<u8": "Q",
    "<f4": "f",
    "<f8": "d",
}


def read_npy_from_stream(stream) -> tuple[tuple[int, ...], array.array]:
    """Read a C-contiguous little-endian .npy array from a binary stream."""
    magic = stream.read(6)
    if magic != b"\x93NUMPY":
        raise ValueError(f"not a .npy stream: {magic!r}")
    major, minor = struct.unpack("<BB", stream.read(2))
    if major == 1:
        hlen = struct.unpack("<H", stream.read(2))[0]
    elif major in (2, 3):
        hlen = struct.unpack("<I", stream.read(4))[0]
    else:
        raise ValueError(f"unsupported .npy version {major}.{minor}")
    header = ast.literal_eval(stream.read(hlen).decode("latin1").strip())
    if header.get("fortran_order"):
        raise ValueError("Fortran-ordered .npy arrays are not supported")
    descr = header["descr"]
    tc = _DTYPE_TO_TYPECODE.get(descr)
    if tc is None:
        raise ValueError(f"unsupported .npy dtype: {descr}")
    shape = tuple(int(x) for x in header["shape"])
    arr = array.array(tc)
    arr.frombytes(stream.read())
    if sys.byteorder != "little" and arr.itemsize > 1:
        arr.byteswap()
    expected = 1
    for dim in shape:
        expected *= dim
    if len(arr) != expected:
        raise ValueError(f"array length {len(arr)} != shape product {expected}")
    return shape, arr


def _parse_sampled_n(manifest: dict, fallback: int = DEFAULT_SAMPLED_N) -> int:
    spec = manifest.get("spec")
    if isinstance(spec, str):
        m = re.search(r"(?:^|,)n(\d+)(?:,|$)", spec)
        if m:
            return int(m.group(1))
    return fallback


# -- Paired SE and decision classification -------------------------------------------


def paired_gap_and_se(
    out1: Sequence[int],
    out2: Sequence[int],
    weights: Sequence[float],
    sign: int,
    bid: int,
    utility: str,
) -> tuple[float, float]:
    """Compute weighted paired mean difference (best - second-best) and its SE.

    Uses mover-side utility per world:
      - `make`: 1.0 if bidder margin >= 2*bid - 42 else 0.0, multiplied by `sign`
      - `points`: bidder margin, multiplied by `sign`

    For uniform weights this matches `sqrt(s^2 / n)` with Bessel's correction.
    For general positive weights it uses the unbiased reliability-weight variance
    and Kish's effective sample size `n_eff = (sum w)^2 / sum(w^2)`.
    """
    nw = len(out1)
    if nw == 0:
        return 0.0, 0.0
    threshold = 2 * bid - HAND_TOTAL
    is_make = utility == "make"

    w_sum = 0.0
    w_sq_sum = 0.0
    wd_sum = 0.0
    wd_sq_sum = 0.0

    if is_make:
        for i in range(nw):
            w = weights[i]
            m1 = 1 if out1[i] >= threshold else 0
            m2 = 1 if out2[i] >= threshold else 0
            d = sign * (m1 - m2)
            w_sum += w
            w_sq_sum += w * w
            if d != 0:
                wd_sum += w * d
                wd_sq_sum += w * d * d
    else:
        for i in range(nw):
            w = weights[i]
            d = sign * (out1[i] - out2[i])
            w_sum += w
            w_sq_sum += w * w
            if d != 0:
                wd_sum += w * d
                wd_sq_sum += w * d * d

    if w_sum <= 0.0:
        return 0.0, 0.0
    mean = wd_sum / w_sum
    denom = w_sum * w_sum - w_sq_sum
    if nw < 2 or denom <= 0.0:
        return mean, 0.0
    # Weighted sum of squared deviations: sum w_i (d_i - mean)^2 = sum w_i d_i^2 - w_sum * mean^2
    ss = max(wd_sq_sum - w_sum * mean * mean, 0.0)
    # Var(mean) = (sum w_i^2 / w_sum^2) * (ss / (w_sum - sum w_i^2 / w_sum))
    #           = (w_sq_sum * ss) / (w_sum * (w_sum^2 - w_sq_sum))
    var_mean = (w_sq_sum * ss) / (w_sum * denom)
    return mean, math.sqrt(var_mean)


def top_two_actions(q_vals: Sequence[float], sign: int) -> tuple[int, int, float]:
    """Return (best_idx, second_idx, gap) maximizing `sign * q`."""
    best_i = 0
    best_v = sign * q_vals[0]
    second_i = 1
    second_v = sign * q_vals[1]
    if second_v > best_v:
        best_i, second_i = second_i, best_i
        best_v, second_v = second_v, best_v
    for i in range(2, len(q_vals)):
        v = sign * q_vals[i]
        if v > best_v:
            second_i, second_v = best_i, best_v
            best_i, best_v = i, v
        elif v > second_v:
            second_i, second_v = i, v
    return best_i, second_i, best_v - second_v


# -- Aggregation ---------------------------------------------------------------------

METRIC_KEYS_BASE = ("non_forced", "se_exact", "se_raw", "gap_gt_0")


def gap_key(t: float) -> str:
    label = f"{t:.2f}"
    if float(label) != t:
        label = str(t)
    return f"gap_gt_{label}"


def metric_names(thresholds: Sequence[float]) -> tuple[str, ...]:
    return METRIC_KEYS_BASE + tuple(gap_key(t) for t in thresholds)


@dataclass
class GroupStats:
    """Per-(deal, seat) count histograms for one role or family."""

    thresholds: tuple[float, ...]
    n_seat_hands: int = 0
    # metric -> list of length 8 (counts 0..7 per hand, since each seat plays 7 tiles)
    hist: dict[str, list[int]] = field(default_factory=dict)
    # Also track enumerated vs sampled non-forced positions
    n_enumerated: int = 0
    n_sampled: int = 0

    def __post_init__(self) -> None:
        if not self.hist:
            for m in metric_names(self.thresholds):
                self.hist[m] = [0] * 8

    def add_seat_hand(self, counts: dict[str, int]) -> None:
        self.n_seat_hands += 1
        for m, c in counts.items():
            idx = c if c < 8 else 7
            self.hist[m][idx] += 1

    def merge(self, other: "GroupStats") -> None:
        self.n_seat_hands += other.n_seat_hands
        self.n_enumerated += other.n_enumerated
        self.n_sampled += other.n_sampled
        for m, h in other.hist.items():
            dst = self.hist[m]
            for i in range(8):
                dst[i] += h[i]

    def summary(self, metric: str) -> dict[str, float]:
        n = self.n_seat_hands
        if n == 0:
            return {"n": 0, "mean": 0.0, "sd": 0.0, "se": 0.0, "median": 0.0, "frac_lt_3": 0.0}
        h = self.hist[metric]
        total = sum(i * h[i] for i in range(8))
        mean = total / n
        var = sum(h[i] * (i - mean) ** 2 for i in range(8)) / n
        sd = math.sqrt(var)
        se = sd / math.sqrt(n)
        # Median from discrete histogram
        half = (n - 1) / 2.0
        cum = 0
        med_lo = med_hi = 0
        for i in range(8):
            prev = cum
            cum += h[i]
            if prev <= math.floor(half) < cum:
                med_lo = i
            if prev <= math.ceil(half) < cum:
                med_hi = i
                break
        median = 0.5 * (med_lo + med_hi)
        lt3 = (h[0] + h[1] + h[2]) / n
        return {
            "n": n,
            "mean": mean,
            "sd": sd,
            "se": se,
            "median": median,
            "frac_lt_3": lt3,
            "hist": list(h),
        }


ROLES = ("bidder", "partner", "opp_left", "opp_right", "opponents", "all")


@dataclass
class AnalysisResult:
    thresholds: tuple[float, ...]
    n_deals: int = 0
    n_positions: int = 0
    by_role: dict[str, GroupStats] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.by_role:
            for r in ROLES:
                self.by_role[r] = GroupStats(self.thresholds)

    def merge(self, other: "AnalysisResult") -> None:
        self.n_deals += other.n_deals
        self.n_positions += other.n_positions
        for r in ROLES:
            self.by_role[r].merge(other.by_role[r])


def analyze_pour_dir(
    pour_dir: Path,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    bar_se: float = BAR_SE,
    sampled_n: int | None = None,
    verify_seats: bool = True,
    decl_filter: set[int] | None = None,
) -> AnalysisResult:
    """Analyze a single pour directory (`pour.npz` + `manifest.json`)."""
    pour_dir = Path(pour_dir)
    manifest = json.loads((pour_dir / "manifest.json").read_text())
    bidder = int(manifest.get("bidder", 0))
    bid = int(manifest.get("bid", 30))
    utility = str(manifest.get("utility", "make"))
    eff_sampled_n = sampled_n if sampled_n is not None else _parse_sampled_n(manifest)
    thresh_tuple = tuple(float(t) for t in thresholds)
    if len(set(thresh_tuple)) != len(thresh_tuple):
        raise ValueError("thresholds must be distinct")
    m_names = metric_names(thresh_tuple)

    npz_path = pour_dir / "pour.npz"
    with zipfile.ZipFile(npz_path, "r") as zf:
        _, decl = read_npy_from_stream(zf.open("decl.npy"))
        sh_plays, plays = read_npy_from_stream(zf.open("plays.npy"))
        _, deal_arr = read_npy_from_stream(zf.open("deal.npy"))
        _, n_plays_arr = read_npy_from_stream(zf.open("n_plays.npy"))
        _, n_actions_arr = read_npy_from_stream(zf.open("n_actions.npy"))
        _, n_worlds_arr = read_npy_from_stream(zf.open("n_worlds.npy"))
        _, q_arr = read_npy_from_stream(zf.open("q.npy"))
        _, weights_arr = read_npy_from_stream(zf.open("weights.npy"))
        _, outcomes_arr = read_npy_from_stream(zf.open("outcomes.npy"))

    n_deals = len(decl)
    if sh_plays != (n_deals, N_PLAYS, 2):
        raise ValueError(f"unexpected plays shape {sh_plays} for {n_deals} deals")

    # Derive acting seats for every deal from plays + decl
    derived_seats: list[list[int]] = []
    deal_included = [True] * n_deals
    for d in range(n_deals):
        d_decl = int(decl[d])
        if decl_filter is not None and d_decl not in decl_filter:
            deal_included[d] = False
            derived_seats.append([])
            continue
        base = d * N_PLAYS * 2
        rec_seats = [int(plays[base + 2 * k]) for k in range(N_PLAYS)]
        tiles = [int(plays[base + 2 * k + 1]) for k in range(N_PLAYS)]
        derived_seats.append(
            derive_seats_for_deal(
                tiles, d_decl, bidder, rec_seats if verify_seats else None
            )
        )

    # Per (deal, seat) counters: dict[metric -> list[int] of length 4*n_deals]
    counts: dict[str, list[int]] = {m: [0] * (n_deals * 4) for m in m_names}
    role_enum = [0, 0, 0, 0]
    role_samp = [0, 0, 0, 0]

    ao = 0
    wo = 0
    oo = 0
    n_pos = len(deal_arr)
    n_included_pos = 0
    thresh_keys = tuple((t, gap_key(t)) for t in thresh_tuple)

    for p in range(n_pos):
        d = int(deal_arr[p])
        na = int(n_actions_arr[p])
        nw = int(n_worlds_arr[p])
        if not deal_included[d] or na <= 1:
            ao += na
            wo += nw
            oo += na * nw
            continue

        n_included_pos += 1
        k = int(n_plays_arr[p])
        seat = derived_seats[d][k]
        rel = (seat - bidder) % 4
        sign = 1 if (rel % 2 == 0) else -1

        q_slice = q_arr[ao : ao + na]
        a1, a2, gap = top_two_actions(q_slice, sign)

        idx = d * 4 + seat
        counts["non_forced"][idx] += 1
        if gap > 0.0:
            counts["gap_gt_0"][idx] += 1
        for t, key in thresh_keys:
            if gap > t:
                counts[key][idx] += 1

        is_exact = nw < eff_sampled_n
        if is_exact:
            role_enum[rel] += 1
        else:
            role_samp[rel] += 1

        if gap > 0.0:
            out1 = outcomes_arr[oo + a1 * nw : oo + (a1 + 1) * nw]
            out2 = outcomes_arr[oo + a2 * nw : oo + (a2 + 1) * nw]
            w_slice = weights_arr[wo : wo + nw]
            paired_mean, se = paired_gap_and_se(out1, out2, w_slice, sign, bid, utility)
            if paired_mean > bar_se * se:
                counts["se_raw"][idx] += 1
                counts["se_exact"][idx] += 1
            elif is_exact and paired_mean > 0.0:
                counts["se_exact"][idx] += 1

        ao += na
        wo += nw
        oo += na * nw

    res = AnalysisResult(thresholds=thresh_tuple, n_positions=n_included_pos)
    rel_to_role = ("bidder", "opp_left", "partner", "opp_right")
    for rel, rname in enumerate(rel_to_role):
        res.by_role[rname].n_enumerated = role_enum[rel]
        res.by_role[rname].n_sampled = role_samp[rel]
    res.by_role["opponents"].n_enumerated = role_enum[1] + role_enum[3]
    res.by_role["opponents"].n_sampled = role_samp[1] + role_samp[3]
    res.by_role["all"].n_enumerated = sum(role_enum)
    res.by_role["all"].n_sampled = sum(role_samp)

    for d in range(n_deals):
        if not deal_included[d]:
            continue
        res.n_deals += 1
        for rel, rname in enumerate(rel_to_role):
            seat = (bidder + rel) % 4
            idx = d * 4 + seat
            c_map = {m: counts[m][idx] for m in m_names}
            res.by_role[rname].add_seat_hand(c_map)
            if rel in (1, 3):
                res.by_role["opponents"].add_seat_hand(c_map)
            res.by_role["all"].add_seat_hand(c_map)

    return res


def select_chunks(
    chunks_dir: Path,
    sample_chunks: int | None,
    seed: int,
) -> list[Path]:
    """Deterministically list (and optionally sample) chunk directories `cNNN`."""
    all_chunks = sorted(
        p for p in Path(chunks_dir).iterdir()
        if p.is_dir() and re.fullmatch(r"c\d+", p.name)
    )
    if sample_chunks is None or sample_chunks >= len(all_chunks):
        return all_chunks
    rng = random.Random(seed)
    chosen = rng.sample(all_chunks, sample_chunks)
    return sorted(chosen, key=lambda p: p.name)


def analyze_chunks(
    chunks_dir: Path,
    sample_chunks: int | None = None,
    seed: int = 20261227,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    bar_se: float = BAR_SE,
    sampled_n: int | None = None,
) -> tuple[list[str], dict[str, AnalysisResult]]:
    """Analyze `pip` and `dtnt` halves across selected chunks."""
    chosen = select_chunks(chunks_dir, sample_chunks, seed)
    thresh_tuple = tuple(float(t) for t in thresholds)
    results = {
        "pip": AnalysisResult(thresholds=thresh_tuple),
        "dtnt": AnalysisResult(thresholds=thresh_tuple),
    }
    for chunk in chosen:
        for half in ("pip", "dtnt"):
            hdir = chunk / half
            if (hdir / "pour.npz").exists():
                part = analyze_pour_dir(
                    hdir,
                    thresholds=thresh_tuple,
                    bar_se=bar_se,
                    sampled_n=sampled_n,
                )
                results[half].merge(part)
    return [c.name for c in chosen], results


# -- Formatting ----------------------------------------------------------------------


def format_markdown_table(label: str, res: AnalysisResult) -> str:
    """Format an AnalysisResult as a readable Markdown table."""
    thresh_cols = [gap_key(t) for t in res.thresholds]
    cols = ["non_forced", "se_exact", "se_raw"] + thresh_cols
    col_labels = {
        "non_forced": "non-forced",
        "se_exact": ">2*SE (exact)",
        "se_raw": ">2*SE (raw)",
        **{gap_key(t): f"gap>{t:.2f}" for t in res.thresholds},
    }
    lines = [
        f"### {label} ({res.n_deals} deals, {res.n_positions} non-forced positions)",
        "",
        "| role | seat-hands | " + " | ".join(col_labels[c] for c in cols) + " | <3 (se_exact) | <3 (gap>0.05) |",
        "|---|---:|" + "---:|" * len(cols) + "---:|---:|",
    ]
    for role in ("bidder", "partner", "opponents", "opp_left", "opp_right", "all"):
        gs = res.by_role[role]
        vals = []
        for c in cols:
            s = gs.summary(c)
            vals.append(f"{s['mean']:.3f} ± {s['se']:.3f}")
        lt3_se = gs.summary("se_exact")["frac_lt_3"] * 100.0
        g05_key = "gap_gt_0.05" if "gap_gt_0.05" in gs.hist else cols[-1]
        lt3_05 = gs.summary(g05_key)["frac_lt_3"] * 100.0
        lines.append(
            f"| {role} | {gs.n_seat_hands} | " + " | ".join(vals) + f" | {lt3_se:.1f}% | {lt3_05:.1f}% |"
        )
    all_gs = res.by_role["all"]
    total_pos = all_gs.n_enumerated + all_gs.n_sampled
    enum_pct = (100.0 * all_gs.n_enumerated / total_pos) if total_pos else 0.0
    lines.append("")
    lines.append(
        f"Enumerated fibers (`n_worlds < sampled_n`): {all_gs.n_enumerated}/{total_pos} ({enum_pct:.1f}%)."
    )
    return "\n".join(lines)


def result_to_dict(res: AnalysisResult) -> dict:
    m_names = metric_names(res.thresholds)
    return {
        "n_deals": res.n_deals,
        "n_positions": res.n_positions,
        "thresholds": list(res.thresholds),
        "by_role": {
            role: {
                "n_seat_hands": gs.n_seat_hands,
                "n_enumerated": gs.n_enumerated,
                "n_sampled": gs.n_sampled,
                "metrics": {m: gs.summary(m) for m in m_names},
            }
            for role, gs in res.by_role.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pour_dirs", nargs="*", type=Path, help="Pour directories (pour.npz + manifest.json)")
    ap.add_argument("--chunks-dir", type=Path, default=None, help="Directory of pour-a chunks (c000, c001, ...)")
    ap.add_argument("--sample-chunks", type=int, default=None, help="Deterministic sample size of chunks")
    ap.add_argument("--seed", type=int, default=20261227, help="RNG seed for --sample-chunks")
    ap.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="Fixed Q-gap thresholds (default: 0.02 0.05 0.10)",
    )
    ap.add_argument("--bar-se", type=float, default=BAR_SE, help="Paired SE multiplier (default: 2.0)")
    ap.add_argument("--sampled-n", type=int, default=None, help="Override sampled fiber size n (default: from spec or 512)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON summary")
    args = ap.parse_args(argv)

    if not args.pour_dirs and args.chunks_dir is None:
        ap.error("provide at least one pour_dir or --chunks-dir")

    out_json: dict = {"thresholds": args.thresholds, "bar_se": args.bar_se, "runs": {}}
    sections: list[str] = []

    for pdir in args.pour_dirs:
        res = analyze_pour_dir(
            pdir,
            thresholds=args.thresholds,
            bar_se=args.bar_se,
            sampled_n=args.sampled_n,
        )
        label = str(pdir)
        sections.append(format_markdown_table(label, res))
        out_json["runs"][label] = result_to_dict(res)

    if args.chunks_dir is not None:
        chunk_names, halves = analyze_chunks(
            args.chunks_dir,
            sample_chunks=args.sample_chunks,
            seed=args.seed,
            thresholds=args.thresholds,
            bar_se=args.bar_se,
            sampled_n=args.sampled_n,
        )
        out_json["chunks"] = {
            "dir": str(args.chunks_dir),
            "seed": args.seed,
            "selected": chunk_names,
        }
        for half in ("pip", "dtnt"):
            label = f"pour-a/{half} ({len(chunk_names)} chunks, seed={args.seed})"
            sections.append(format_markdown_table(label, halves[half]))
            out_json["runs"][f"pour-a/{half}"] = result_to_dict(halves[half])

    print("\n\n".join(sections))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out_json, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
