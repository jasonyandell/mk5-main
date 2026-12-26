# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

import numpy as np

from scenario.two_tilts import compare

RNG = np.random.default_rng(0)
U = np.array([[1, 1, 1, 0.0], [1, 1, 0, 1.0], [0, 1, 0, 0.0]])
TIE = np.array([2.0, 1.0, 0.0])


def test_flat_weights_move_nothing():
    r = compare(U, TIE, np.ones(4), RNG)
    assert (r["a"], r["best"], r["shift"], r["gain"], r["null_flip"]) == (0, 0, 0.0, 0.0, 0.0)
    assert r["pivotal"] == 0.5


def test_a_tilt_off_the_pivotal_worlds_cannot_flip():
    r = compare(U, TIE, np.array([9.0, 1.0, 5.0, 5.0]), RNG)
    assert abs(r["shift"]) < 1e-12 and r["best"] == 0


def test_a_tilt_on_a_pivotal_world_flips():
    r = compare(U, TIE, np.array([1.0, 1.0, 1.0, 5.0]), RNG)
    assert r["best"] == 1 and abs(r["gain"] - 0.5) < 1e-12
