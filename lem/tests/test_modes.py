# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The mode counter: exact profiles, damage shares, and readers that can or cannot tell modes apart."""
from __future__ import annotations

import numpy as np
import pytest

from lem import handnet
from lem.probe import modes
from lem.probe.causal import downstream
from lem.probe.net import forward
from lem.tests.test_handnet import _rows


@pytest.fixture(scope="module")
def hand():
    B = handnet.with_calibration(handnet.build())
    net = B.compile()
    _, x = _rows(net, 1500, seed=17)
    return B, net, x, forward(net, x)


def test_input_contributions_sum_to_the_unit(hand):
    B, net, x, acts = hand
    for layer, names, w, b, z in ((1, list(B.l1), net.w1, net.b1, acts.z1), (2, list(B.l2), net.w2.T, net.b2, acts.z2)):
        for name in ("cal-or-split", "cal-ctrl:bid-nearly-home", "tops:6-5/trump", "cal-ctrl:doubles-early", "pull"):
            if name not in names:
                continue
            j = names.index(name)
            c, read = modes.input_profile(net, x, acts.a1, layer, j)
            assert np.array_equal(c[:, :-1] @ np.sign(w[read, j]) + b[j], z[:, j]), name
            assert np.array_equal(c[:, -1] > 0, ~c[:, :-1].any(axis=1)), name


def test_ablation_is_downstreams_and_the_shift_explains_it(hand):
    B, net, x, acts = hand
    for spec in handnet.CALIBRATION_SPECS:
        layer = spec["layer"]
        j = list(B.l1 if layer == 1 else B.l2).index(spec["unit"])
        rows = np.flatnonzero((acts.a1 if layer == 1 else acts.a2)[:, j] > 0)
        out, shift = modes.ablate(net, acts, rows, layer, j)
        assert np.array_equal(out, downstream(net, x[rows], layer, j, 0)), spec["unit"]
        if layer == 1:
            assert [list(B.l2)[k] for k in np.flatnonzero(net.w2[:, j])] == list(spec["readers"])
            assert shift.any(axis=1).all()


def test_idf_quiets_a_common_input_and_plain_idf_silences_it():
    p = np.array([[1, 1, 0], [1, 0, 1], [1, 0, 0], [1, 0, 0]], np.float32)
    assert modes.idf(p)[0] == 1 and modes.idf(p)[1] > 1
    assert modes.idf(p, smooth=False)[0] == 0 and modes.idf(p, smooth=False)[1] == pytest.approx(np.log(4))


def test_damage_shares_and_n_eff():
    s = modes.shares(np.array([3.0, 3.0, 1.0, 1.0]), np.array([0, 0, 1, 2]), 3)
    assert s.tolist() == [0.75, 0.125, 0.125]
    assert modes.n_eff(s) == pytest.approx(1 / (0.75 ** 2 + 2 * 0.125 ** 2))
    assert modes.n_eff(np.array([0.5, 0.5])) == 2 and modes.n_eff(np.array([1.0])) == 1
    assert modes.shares(np.zeros(2), np.array([0, 1]), 2) is None


def test_kl_reads_only_legal_tiles():
    legal = np.array([[True, True, False]])
    p, q = np.array([[0.0, 0.0, 9.0]]), np.array([[0.0, np.log(3), -9.0]])
    lp, lq = modes.log_policy(p, legal, 1.0), modes.log_policy(q, legal, 1.0)
    want = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
    assert modes.kl(lp, lq, legal)[0] == pytest.approx(want)
    assert modes.kl(lp, lp, legal)[0] == 0


def _two_jobs(n: int = 300):
    job = np.arange(n) % 2
    return np.eye(2, dtype=np.float32)[job], job


def test_clusters_merge_only_when_inputs_and_readers_both_agree():
    u, job = _two_jobs()
    label = modes.communities(u)
    apart = modes.merge(u, np.ones_like(u), label, 0.6, 0.6)
    assert apart.max() == 1 and all(len(np.unique(apart[job == k])) == 1 for k in (0, 1))
    near = modes.unit_length(u + 1)                         # cosine 0.8 between the two jobs' inputs
    assert modes.merge(near, near, job, 0.7, 0.7).max() == 0
    assert modes.merge(near, near, job, 0.7, 0.9).max() == 1
    assert modes.merge(near, u, job, 0.7, 0.7).max() == 1


def test_a_seed_fixes_the_communities():
    rng = np.random.default_rng(0)
    u = (rng.random((2000, 14)) < 0.3).astype(np.float32)
    u[:, 0] = 5
    u = modes.unit_length(u)
    first = modes.communities(u, 1)
    assert all(np.array_equal(first, modes.communities(u, 1)) for _ in range(5))


def test_readers_separate_split_jobs_and_not_shared_ones():
    u, job = _two_jobs()
    rng = np.random.default_rng(0)
    split = modes.separation(u, job, u, job, 2, rng)
    assert split["auroc"] == 1 and split["f1"] == 1 and abs(split["null_auroc"] - 0.5) < 0.1
    shared = modes.separation(np.ones_like(u), job, np.ones_like(u), job, 2, rng)
    assert shared["auroc"] == shared["null_auroc"] == 0.5
    assert modes.separation(u, np.zeros_like(job), u, np.zeros_like(job), 1, rng) is None


def test_stratified_takes_every_band_and_leaves_a_boolean_whole():
    rng = np.random.default_rng(0)
    a = np.arange(1, 10_001)
    at = modes.stratified(a, rng, per_band=50)
    assert len(at) == 200 and (a[at] > 9_900).sum() == 50 and len(np.unique(at)) == 200
    assert len(modes.stratified(np.ones(10_000), rng, per_band=50)) == 200


def test_exclusive_alternatives_and_shared_damage():
    from lem.probe.modes2 import alternatives, memberships

    raw = np.array([[1, 0], [0, 1], [1, 1]])
    mode = np.array([0, 1, 0])
    fit = np.array([True, True, False])
    alike = np.ones((2, 1))
    assert alternatives(raw, fit, mode, alike).tolist() == [0, 0]
    split = alternatives(raw, fit, mode, np.eye(2))
    assert split.tolist() == [0, 1]
    assert alternatives(raw, ~np.zeros(3, bool), mode, alike).tolist() == [0, 1]
    assert np.allclose(memberships(raw, fit, mode, split), [[1, 0], [0, 1], [.5, .5]])


def test_second_gate_wiring():
    B = handnet.second_controls(handnet.build())
    net = B.compile()
    _, x = _rows(net, 1500, seed=17)
    a = forward(net, x)
    partner = x[:, handnet.f_winning("partner")]
    for name, other in [("exclusive-shared", handnet.f_open(1)), ("exclusive-split", handnet.f_open(1)),
                        ("lead-split", handnet.f_open(0)), ("overlap-split", handnet.f_ten(handnet.count_slots(5)[0][1]))]:
        value = a.a1[:, list(B.l1).index(name)]
        assert np.array_equal(value, partner + x[:, other])
        if name != "overlap-split":
            assert value.max() == 1
        else:
            assert value.max() == 2
        for reader in B.l2:
            if reader.startswith(name + ":"):
                gate = partner if reader.endswith(":partner-winning") else x[:, other]
                expected = value if reader.endswith(":shared") else value * gate
                assert np.array_equal(a.a2[:, list(B.l2).index(reader)], expected)


def test_pair_key_excludes_bias_column():
    from types import SimpleNamespace
    from lem.probe.modes2 import score_pair

    f = SimpleNamespace(fit=np.zeros(3, bool), raw_in=np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]]))
    c = SimpleNamespace(f=f, kl=np.array([1., 2., 3.]))
    row = {"shares": [1.]}
    score_pair(c, row, np.ones((3, 1)))
    assert row["overlap"] == .5
    assert np.allclose(row["key"], [2.5 / 6, 3.5 / 6])
