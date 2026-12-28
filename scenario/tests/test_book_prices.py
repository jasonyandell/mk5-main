# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The book's prices: the page's eighteen rules, a pour walked, and the measures by hand."""
import numpy as np

from scenario.book_prices import BOOK, measures, moved, price, rules, walk


def rows(q, seat=0, banked=(0, 0), actions=(3, 5, 9)):
    pad = [-1] * (7 - len(actions))
    return dict(actions=np.array([[*actions, *pad]]), q=np.array([[*q, *[np.nan] * len(pad)]]), seat=np.array([seat]),
                banked=np.array([banked]), cluster=np.array([0]))


def says(row, *tiles):
    return {k: float(v[0]) for k, v in measures(row, np.array([sum(1 << t for t in tiles)])).items()}


def test_the_page_has_eighteen_rules():
    assert len(rules()) == 18
    assert all((BOOK / f"{r}.silas").exists() for r in rules())


def test_the_measures_by_hand():
    row = rows((0.5, 0.75, 0.75))
    assert says(row, 3) == {"random": 1 / 3, "zeb": 0, "for": 0, "indifferent": 0, "against": 1, "price": -0.25}
    assert says(row, 3, 5) == {"random": 2 / 3, "zeb": 0.5, "for": 0, "indifferent": 1, "against": 0, "price": 0}
    assert says(row, 5, 9) == {"random": 2 / 3, "zeb": 1, "for": 1, "indifferent": 0, "against": 0, "price": 0}
    # A setter wants the bidder's side's chance low.
    assert says(rows((0.5, 0.75, 0.75), seat=1), 3)["for"] == 1
    # Every tile the same: a tie is not agreement.
    assert says(rows((0.5, 0.5, 0.5)), 3, 5)["indifferent"] == 1


def test_a_decided_bid_is_not_priced():
    mask = np.array([1 << 3])
    for banked, n in (((29, 12), 1), ((30, 0), 0), ((0, 13), 0)):
        assert price(rows((0.5, 0.7, 0.7), banked=banked), mask)["n"] == n


def test_what_moved():
    row = rows((0.5, 0.75, 0.75))
    old, new = np.array([1 << 3]), np.array([1 << 5])
    assert moved(row, old, old)["same"] == 1
    m = moved(row, old, new)["other tiles"]
    assert (m["rows"], m["old"]["price"], m["new"]["price"]) == (1, -0.25, 0)
    assert moved(row, old, 0 * new)["silent now"]["rows"] == 1


def test_a_walk_asks_each_rule_at_the_dealt_hand(tmp_path):
    """One deal, sixes trump, the bidder with the four top sixes: at his lead `first-lead` draws with
    one of them, and the partner, following, is asked at a hand without the tile he has played."""
    hands = [[27, 26, 25, 24, 0, 2, 5], [23, 1, 3, 4, 6, 7, 8], [22, 9, 10, 11, 12, 13, 14], [21, 15, 16, 17, 18, 19, 20]]
    plays = [[0, 27], [1, 23], [2, 22], [3, 21], [0, 26], [1, 1], [2, 9]]
    plays += [[0, 0]] * (28 - len(plays))
    legal = [hands[0], [t for t in hands[2] if t != 22]]
    np.savez(tmp_path / "pour.npz", hands=[[sum(1 << t for t in h) for h in hands]], decl=[6], plays=[plays],
             deal=[0, 0], n_plays=[6, 0], n_actions=[6, 7], actions=legal[1] + legal[0], q=np.arange(13) / 13)
    out = walk(tmp_path, 0, 1, rules())
    assert out["k"].tolist() == [0, 6] and out["seat"].tolist() == [0, 2]
    assert out["banked"].tolist() == [[0, 0], [1, 0]]
    assert out["actions"][0].tolist() == legal[0] and out["actions"][1].tolist() == [*legal[1], -1]
    first = int(out["allowed"][0, rules().index("first-lead")])
    assert first and not first & ~sum(1 << t for t in (27, 26, 25, 24))
