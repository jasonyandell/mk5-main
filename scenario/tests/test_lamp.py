# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

from scenario.lamp import CUT, GLANCE, pooled, voc
from scenario.planner import Analysis


def look(*made, sign=1, n=GLANCE):
    """A glance at bid 30 where move i makes in made[i]'s worlds."""
    o = {i: tuple(42 if (r in m) == (sign == 1) else -42 for r in range(n)) for i, m in enumerate(made)}
    q = {i: sum(x > 0 for x in v) / n for i, v in o.items()}
    return Analysis(max(q, key=lambda t: sign * q[t]), q, [None] * n, [1.0] * n, o)


FIRST, SECOND = set(range(16)), set(range(16, 32))


def test_close_and_different_is_worth_digging():
    assert voc(look(FIRST, SECOND), 30, 1) > CUT


def test_the_same_move_twice_is_not():
    assert voc(look(FIRST, FIRST), 30, 1) < CUT


def test_a_clear_winner_is_not():
    assert voc(look(FIRST | SECOND, set()), 30, 1) < 1e-6


def test_every_deal_seen_leaves_nothing_to_learn():
    assert voc(look({0}, {1}, n=2), 30, 1) == 0.0


def test_a_defender_reads_the_same_question():
    assert voc(look(FIRST, SECOND, sign=-1), 30, -1) == voc(look(FIRST, SECOND), 30, 1)


def test_pooling_weighs_the_looks_by_their_worlds():
    a, b = look(FIRST | SECOND, set()), look(FIRST, SECOND | {0, 1})
    assert b.tile == 1 and pooled(a, b, 1) == 0
