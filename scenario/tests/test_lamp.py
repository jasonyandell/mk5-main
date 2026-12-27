# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

from scenario.lamp import glance

W = [1.0] * 16


def test_equal_moves_are_unsure_but_worth_little():
    same = glance({1: (42,) * 16, 2: (42,) * 16}, W, 1, 18, 1)
    split = glance({1: (42,) * 8 + (0,) * 8, 2: (0,) * 8 + (42,) * 8}, W, 1, 18, 1)
    assert same[1] == split[1] == 0.0 and same[0] < split[0] / 2


def test_a_clear_winner_is_not_worth_a_look():
    clear = glance({1: (42,) * 16, 2: (0,) * 16}, W, 1, 18, 1)
    close = glance({1: (42,) * 9 + (0,) * 7, 2: (42,) * 8 + (0,) * 8}, W, 1, 18, 1)
    assert clear[0] < 1e-6 < close[0]


def test_a_defender_reads_the_same_gap_from_the_other_side():
    o = {1: (0,) * 12 + (42,) * 4, 2: (42,) * 16}
    assert glance(o, W, 1, 18, -1) == glance({1: (42,) * 12 + (0,) * 4, 2: (0,) * 16}, W, 1, 18, 1)
