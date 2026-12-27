# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Unit tests for scripts/decisions_per_hand.py."""
from __future__ import annotations

import array
import io
import json
import math
import struct
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import decisions_per_hand as dph  # noqa: E402


def tile_id(high: int, low: int) -> int:
    assert high >= low
    return high * (high + 1) // 2 + low


def write_npy_bytes(arr: array.array, shape: tuple[int, ...], descr: str) -> bytes:
    header = str({"descr": descr, "fortran_order": False, "shape": shape}).encode("latin1")
    # Pad header + newline to 64-byte alignment (version 1.0 uses 10-byte prefix)
    pad = (64 - (10 + len(header) + 1) % 64) % 64
    header_bytes = header + b" " * pad + b"\n"
    prefix = b"\x93NUMPY" + struct.pack("<BBH", 1, 0, len(header_bytes))
    data = array.array(arr.typecode, arr)
    if sys.byteorder != "little" and data.itemsize > 1:
        data.byteswap()
    return prefix + header_bytes + data.tobytes()


def write_pour_dir(
    out_dir: Path,
    *,
    bidder: int,
    bid: int,
    utility: str,
    spec: str,
    decl: list[int],
    plays: list[list[tuple[int, int]]],
    positions: list[dict],
) -> Path:
    """Write a minimal valid pour directory (`pour.npz` + `manifest.json`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_deals = len(decl)
    flat_plays: list[int] = []
    for deal_plays in plays:
        assert len(deal_plays) == 28
        for s, t in deal_plays:
            flat_plays.extend((s, t))

    deal_col: list[int] = []
    n_plays_col: list[int] = []
    n_actions_col: list[int] = []
    n_worlds_col: list[int] = []
    actions_col: list[int] = []
    q_col: list[float] = []
    weights_col: list[float] = []
    outcomes_col: list[int] = []

    for pos in positions:
        deal_col.append(pos["deal"])
        n_plays_col.append(pos["n_plays"])
        acts = pos["actions"]
        qs = pos["q"]
        ws = pos["weights"]
        outs = pos["outcomes"]  # [A][W]
        assert len(acts) == len(qs) == len(outs)
        nw = len(ws)
        n_actions_col.append(len(acts))
        n_worlds_col.append(nw)
        actions_col.extend(acts)
        q_col.extend(qs)
        weights_col.extend(ws)
        for row in outs:
            assert len(row) == nw
            outcomes_col.extend(row)

    arrays = {
        "decl.npy": (array.array("b", decl), (n_deals,), "|i1"),
        "plays.npy": (array.array("b", flat_plays), (n_deals, 28, 2), "|i1"),
        "deal.npy": (array.array("i", deal_col), (len(deal_col),), "<i4"),
        "n_plays.npy": (array.array("b", n_plays_col), (len(n_plays_col),), "|i1"),
        "n_actions.npy": (array.array("b", n_actions_col), (len(n_actions_col),), "|i1"),
        "n_worlds.npy": (array.array("i", n_worlds_col), (len(n_worlds_col),), "<i4"),
        "actions.npy": (array.array("b", actions_col), (len(actions_col),), "|i1"),
        "q.npy": (array.array("d", q_col), (len(q_col),), "<f8"),
        "weights.npy": (array.array("d", weights_col), (len(weights_col),), "<f8"),
        "outcomes.npy": (array.array("b", outcomes_col), (len(outcomes_col),), "|i1"),
    }
    with zipfile.ZipFile(out_dir / "pour.npz", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, (arr, shape, descr) in arrays.items():
            zf.writestr(name, write_npy_bytes(arr, shape, descr))

    manifest = {
        "bidder": bidder,
        "bid": bid,
        "utility": utility,
        "spec": spec,
        "deals": n_deals,
        "positions": len(positions),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest) + "\n")
    return out_dir


def make_deal_plays(decl: int, bidder: int, tile_order: list[int]) -> list[tuple[int, int]]:
    """Assign exact trick-winner-derived seats to a 28-tile play order."""
    seats = dph.derive_seats_for_deal(tile_order, decl, bidder)
    return list(zip(seats, tile_order))


class TestRulesAndSeats(unittest.TestCase):
    def test_pip_trump_trick_winners(self) -> None:
        r = dph.rules_for(6)  # sixes trump
        # Off-suit 6-0 trumps led 5-5
        self.assertEqual(
            r.winner_offset(tile_id(5, 5), tile_id(5, 4), tile_id(6, 0), tile_id(5, 3)),
            2,
        )
        # Double-6 beats 6-5 when sixes trump
        self.assertEqual(
            r.winner_offset(tile_id(6, 5), tile_id(6, 6), tile_id(6, 4), tile_id(6, 0)),
            1,
        )
        # Non-trump led suit: double-4 beats 4-3 beats 4-2, slough 3-3 loses
        self.assertEqual(
            r.winner_offset(tile_id(4, 2), tile_id(3, 3), tile_id(4, 3), tile_id(4, 4)),
            3,
        )

    def test_doubles_trump_and_no_trump(self) -> None:
        dt = dph.rules_for(dph.DOUBLES_TRUMP)
        # 0-0 (trump) beats led 6-5; 2-2 beats 0-0
        self.assertEqual(
            dt.winner_offset(tile_id(6, 5), tile_id(0, 0), tile_id(6, 4), tile_id(2, 2)),
            3,
        )
        nt = dph.rules_for(dph.NO_TRUMP)
        # In no-trump, 5-5 is highest in fives
        self.assertEqual(
            nt.winner_offset(tile_id(5, 4), tile_id(5, 5), tile_id(6, 6), tile_id(5, 0)),
            1,
        )
        nt_low = dph.rules_for(dph.NO_TRUMP_DOUBLES_LOW)
        # In no-trump doubles low, 5-5 is lowest in fives (loses to 5-0)
        self.assertEqual(
            nt_low.winner_offset(tile_id(5, 5), tile_id(5, 0), tile_id(4, 4), tile_id(3, 2)),
            1,
        )

    def test_derive_seats_non_trivial_rotation_and_mismatch_error(self) -> None:
        # Trick 0 (decl=6, bidder=0): seat 0 leads 5-4, seat 1 plays 5-3,
        # seat 2 plays 6-0 (wins!), seat 3 plays 5-2 -> trick 1 leader must be seat 2!
        trick0 = [tile_id(5, 4), tile_id(5, 3), tile_id(6, 0), tile_id(5, 2)]
        rest = [t for t in range(28) if t not in trick0]
        tiles = trick0 + rest
        seats = dph.derive_seats_for_deal(tiles, decl=6, bidder=0)
        self.assertEqual(seats[:4], [0, 1, 2, 3])
        # Trick 1 must start at seat 2 (NOT 4 % 4 == 0!)
        self.assertEqual(seats[4:8], [2, 3, 0, 1])

        # Corrupted recorded seat triggers ValueError
        bad = list(seats)
        bad[4] = 0
        with self.assertRaises(ValueError):
            dph.derive_seats_for_deal(tiles, decl=6, bidder=0, recorded_seats=bad)


class TestPairedSE(unittest.TestCase):
    def test_uniform_weights_exact_formula(self) -> None:
        # 4 worlds, make threshold for bid=30 is margin >= 18.
        # out1 makes in 3 worlds [20, 20, 20, 10], out2 makes in 1 world [20, 10, 10, 10]
        # paired diffs d = [0, 1, 1, 0], mean = 0.5, s^2 = (0.25*4)/3 = 1/3, SE = sqrt(1/12)
        out1 = [20, 20, 20, 10]
        out2 = [20, 10, 10, 10]
        w = [1.0, 1.0, 1.0, 1.0]
        mean, se = dph.paired_gap_and_se(out1, out2, w, sign=1, bid=30, utility="make")
        self.assertAlmostEqual(mean, 0.5, places=12)
        self.assertAlmostEqual(se, math.sqrt(1.0 / 12.0), places=12)

        # Defender sign=-1 reverses direction: out2 (fewer bidder makes) is better for defender
        mean_def, se_def = dph.paired_gap_and_se(out2, out1, w, sign=-1, bid=30, utility="make")
        self.assertAlmostEqual(mean_def, 0.5, places=12)
        self.assertAlmostEqual(se_def, se, places=12)

    def test_non_uniform_weights_and_scale_invariance(self) -> None:
        out1 = [20, 20, 10, 10]
        out2 = [10, 20, 10, 20]
        # d = [1, 0, 0, -1]
        w = [3.0, 1.0, 1.0, 1.0]
        mean1, se1 = dph.paired_gap_and_se(out1, out2, w, sign=1, bid=30, utility="make")
        mean2, se2 = dph.paired_gap_and_se(out1, out2, [5.0 * x for x in w], sign=1, bid=30, utility="make")
        self.assertAlmostEqual(mean1, (3.0 - 1.0) / 6.0, places=12)
        self.assertAlmostEqual(mean1, mean2, places=12)
        self.assertAlmostEqual(se1, se2, places=12)
        self.assertGreater(se1, 0.0)

    def test_points_utility(self) -> None:
        out1 = [10, 20, 30, 40]
        out2 = [6, 16, 26, 36]
        # Constant diff of +4 in every world -> mean=4, SE=0
        mean, se = dph.paired_gap_and_se(out1, out2, [1.0] * 4, sign=1, bid=30, utility="points")
        self.assertAlmostEqual(mean, 4.0, places=12)
        self.assertAlmostEqual(se, 0.0, places=12)


class TestSyntheticPourAndChunks(unittest.TestCase):
    def test_synthetic_pour_end_to_end(self) -> None:
        # Deal 0 (decl=6, bidder=0): trick 0 won by seat 2, so play 4 is seat 2 (partner),
        # play 5 is seat 3 (opp_right).
        trick0 = [tile_id(5, 4), tile_id(5, 3), tile_id(6, 0), tile_id(5, 2)]
        tiles = trick0 + [t for t in range(28) if t not in trick0]
        plays0 = make_deal_plays(decl=6, bidder=0, tile_order=tiles)
        self.assertEqual(plays0[0][0], 0)  # bidder
        self.assertEqual(plays0[4][0], 2)  # partner (NOT seat 0!)
        self.assertEqual(plays0[5][0], 3)  # opp_right

        # Use sampled_n = 10 in spec so nw=10 is sampled and nw=4 is enumerated.
        positions = [
            # Pos 0: play 0 (bidder), sampled (nw=10), strong gap: 6/10 vs 0/10 -> gap=0.60, >2*SE
            {
                "deal": 0, "n_plays": 0, "actions": [0, 1], "q": [0.6, 0.0],
                "weights": [1.0] * 10,
                "outcomes": [[20] * 6 + [0] * 4, [0] * 10],
            },
            # Pos 1: play 4 (partner), enumerated (nw=4 < 10), tiny gap: 1/4 vs 0/4 -> gap=0.25
            # raw paired SE: d=[1,0,0,0], mean=0.25, SE=0.25 -> mean <= 2*SE (fails raw, passes exact!)
            {
                "deal": 0, "n_plays": 4, "actions": [2, 3], "q": [0.25, 0.0],
                "weights": [1.0] * 4,
                "outcomes": [[20, 0, 0, 0], [0, 0, 0, 0]],
            },
            # Pos 2: play 5 (opp_right, sign=-1), sampled (nw=10), flat tie: q=[0.5, 0.5]
            {
                "deal": 0, "n_plays": 5, "actions": [4, 5], "q": [0.5, 0.5],
                "weights": [1.0] * 10,
                "outcomes": [[20] * 5 + [0] * 5, [20] * 5 + [0] * 5],
            },
            # Pos 3: play 1 (opp_left, sign=-1), sampled (nw=10), noise gap: q=[0.4, 0.5]
            # Defender prefers q=0.4 (sets 6/10 vs 5/10): d=[1,0,...,0], mean=0.1, SE=0.1 -> fails 2*SE
            {
                "deal": 0, "n_plays": 1, "actions": [6, 7], "q": [0.4, 0.5],
                "weights": [1.0] * 10,
                "outcomes": [[20] * 4 + [0] * 6, [20] * 5 + [0] * 5],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            pdir = write_pour_dir(
                Path(tmp) / "pour",
                bidder=0, bid=30, utility="make", spec="k0,n10",
                decl=[6], plays=[plays0], positions=positions,
            )
            res = dph.analyze_pour_dir(pdir, thresholds=(0.02, 0.05, 0.10))
            close = dph.analyze_pour_dir(pdir, thresholds=(0.099, 0.101))
            left = close.by_role["opp_left"]
            self.assertEqual(left.summary("gap_gt_0.099")["mean"], 1.0)
            self.assertEqual(left.summary("gap_gt_0.101")["mean"], 0.0)

        self.assertEqual(res.n_deals, 1)
        self.assertEqual(res.n_positions, 4)

        # Bidder: 1 non-forced, passes se_exact, se_raw, and all thresholds
        b = res.by_role["bidder"]
        self.assertEqual(b.summary("non_forced")["mean"], 1.0)
        self.assertEqual(b.summary("se_exact")["mean"], 1.0)
        self.assertEqual(b.summary("se_raw")["mean"], 1.0)
        self.assertEqual(b.summary("gap_gt_0.10")["mean"], 1.0)

        # Partner (derived from trick 0 winner!): passes se_exact (enumerated), fails se_raw
        p = res.by_role["partner"]
        self.assertEqual(p.summary("non_forced")["mean"], 1.0)
        self.assertEqual(p.summary("se_exact")["mean"], 1.0)
        self.assertEqual(p.summary("se_raw")["mean"], 0.0)
        self.assertEqual(p.n_enumerated, 1)
        self.assertEqual(p.n_sampled, 0)

        # opp_left: gap=0.10 (strict > 0.10 is False, > 0.05 is True), fails 2*SE
        ol = res.by_role["opp_left"]
        self.assertEqual(ol.summary("se_exact")["mean"], 0.0)
        self.assertEqual(ol.summary("gap_gt_0.05")["mean"], 1.0)
        self.assertEqual(ol.summary("gap_gt_0.10")["mean"], 0.0)

        # opp_right: flat tie -> 0 real decisions
        orr = res.by_role["opp_right"]
        self.assertEqual(orr.summary("non_forced")["mean"], 1.0)
        self.assertEqual(orr.summary("gap_gt_0")["mean"], 0.0)

        # All 4 seat-hands have < 3 real decisions
        self.assertEqual(res.by_role["all"].summary("se_exact")["frac_lt_3"], 1.0)

    def test_chunks_and_cli_determinism(self) -> None:
        tiles = list(range(28))
        plays_pip = make_deal_plays(decl=5, bidder=0, tile_order=tiles)
        plays_dt = make_deal_plays(decl=7, bidder=0, tile_order=tiles)
        pos = [{
            "deal": 0, "n_plays": 0, "actions": [0, 1], "q": [0.8, 0.2],
            "weights": [1.0] * 10,
            "outcomes": [[20] * 8 + [0] * 2, [20] * 2 + [0] * 8],
        }]

        with tempfile.TemporaryDirectory() as tmp:
            chunks = Path(tmp) / "chunks"
            for i in range(6):
                cdir = chunks / f"c{i:03d}"
                write_pour_dir(
                    cdir / "pip", bidder=0, bid=30, utility="make", spec="k0,n10",
                    decl=[5], plays=[plays_pip], positions=pos,
                )
                write_pour_dir(
                    cdir / "dtnt", bidder=0, bid=30, utility="make", spec="k1,n10",
                    decl=[7], plays=[plays_dt], positions=pos,
                )

            buf1, buf2 = io.StringIO(), io.StringIO()
            json1, json2 = Path(tmp) / "out1.json", Path(tmp) / "out2.json"
            with redirect_stdout(buf1):
                rc1 = dph.main(["--chunks-dir", str(chunks), "--sample-chunks", "3", "--seed", "99", "--json-out", str(json1)])
            with redirect_stdout(buf2):
                rc2 = dph.main(["--chunks-dir", str(chunks), "--sample-chunks", "3", "--seed", "99", "--json-out", str(json2)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            self.assertEqual(buf1.getvalue(), buf2.getvalue())
            self.assertEqual(json1.read_text(), json2.read_text())

            # Verify different seed selects a different subset (with 6 choose 3 = 20)
            names_a = [p.name for p in dph.select_chunks(chunks, 3, seed=99)]
            names_b = [p.name for p in dph.select_chunks(chunks, 3, seed=100)]
            self.assertEqual(len(names_a), 3)
            self.assertNotEqual(names_a, names_b)


class TestPour40Fixture(unittest.TestCase):
    def test_pour40_invariants_and_reproducibility(self) -> None:
        candidates = (
            Path(__file__).resolve().parents[2] / "scratch/research-night/empirical/pour40",
            Path("/Users/jason/code/mk5-main/scratch/research-night/empirical/pour40"),
        )
        pour40 = next((p for p in candidates if (p / "pour.npz").exists()), None)
        if pour40 is None:
            return
        res1 = dph.analyze_pour_dir(pour40, thresholds=(0.02, 0.05, 0.10), verify_seats=True)
        res2 = dph.analyze_pour_dir(pour40, thresholds=(0.02, 0.05, 0.10), verify_seats=True)
        self.assertEqual(res1.n_deals, 40)
        self.assertEqual(res1.n_positions, 714)
        self.assertEqual(
            dph.format_markdown_table("pour40", res1),
            dph.format_markdown_table("pour40", res2),
        )
        all_gs = res1.by_role["all"]
        self.assertAlmostEqual(all_gs.summary("non_forced")["mean"], 714 / 160, places=12)
        self.assertAlmostEqual(all_gs.summary("se_exact")["mean"], 205 / 160, places=12)
        self.assertAlmostEqual(all_gs.summary("se_raw")["mean"], 176 / 160, places=12)
        self.assertAlmostEqual(all_gs.summary("gap_gt_0.02")["mean"], 209 / 160, places=12)
        self.assertAlmostEqual(all_gs.summary("gap_gt_0.05")["mean"], 119 / 160, places=12)
        self.assertAlmostEqual(all_gs.summary("gap_gt_0.10")["mean"], 68 / 160, places=12)


if __name__ == "__main__":
    unittest.main()
