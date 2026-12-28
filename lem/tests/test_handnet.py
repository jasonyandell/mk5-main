# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The hand-written field net: it compiles, every rule unit is a truth value,
and the compiled core plays it exactly as the referee does."""
from __future__ import annotations

import numpy as np

from lem import handnet
from lem.probe.causal import downstream
from lem.probe.names import Facts, control
from lem.probe.net import forward, picks
from scenario.compiled import CompiledWalt
from scenario.field import CANON, FieldNet, features
from scenario.planner import Config, Rung, situation_from_state
from scenario.record import remaining_hand
from scenario.rules import rules_for, tiles_of
from scenario.tests.test_field import _pip_states, _req


def _rows(net: FieldNet, n: int, seed: int):
    states = _pip_states(n, seed=seed, unforced=False)
    xs = np.zeros((n, net.n_features), np.uint8)
    for i, s in enumerate(states):
        sit = situation_from_state(s, 30 + i % 13)
        xs[i, features(rules_for(s.decl_id), sit.viewer, remaining_hand(s, sit.viewer), sit.record,
                       30 + i % 13, sit.bidder_team, net.layout)] = 1
    return states, xs


def test_every_rule_unit_is_a_truth_value():
    B = handnet.build()
    net = B.compile()
    _, xs = _rows(net, 400, seed=11)
    a = forward(net, xs)
    for j, u in enumerate(B.l1.values()):
        if u.kind == "bool":
            assert set(np.unique(a.a1[:, j]).tolist()) <= {0, 1}, u.name
    for j, u in enumerate(B.l2.values()):
        assert set(np.unique(a.a2[:, j]).tolist()) <= {0, 1}, u.name


def test_the_core_plays_the_hand_net_as_the_referee_does():
    net = handnet.build().compile()
    fast = CompiledWalt(Config((Rung(4, None),), field=net))
    states = _pip_states(300, seed=5, unforced=False)
    got = fast._core.field_scores([_req(s) for s in states])
    for state, (tile, z) in zip(states, got):
        sit = situation_from_state(state, 30)
        rules = rules_for(state.decl_id)
        own = remaining_hand(state, sit.viewer)
        assert z == net.scores(features(rules, sit.viewer, own, sit.record, 30, sit.bidder_team, net.layout)).tolist()
        assert tile == net.move(rules, sit.viewer, own, sit.record, 30, sit.bidder_team)


def test_the_build_is_deterministic_and_round_trips():
    a, b = handnet.build().compile(), handnet.build().compile()
    assert a.to_bytes() == b.to_bytes()
    assert FieldNet.from_bytes(a.to_bytes()).to_bytes() == a.to_bytes()
    assert a.s1 == a.s2 == 0 and a.layout == "field-v2"


def _rows_with_actions(net: FieldNet, n: int, seed: int):
    states, xs = _rows(net, n, seed=seed)
    actions = np.full((n, 7), -1, np.int64)
    canon = np.zeros((n, 28), np.int64)
    for i, s in enumerate(states):
        sit = situation_from_state(s, 30 + i % 13)
        rules = rules_for(s.decl_id)
        legal = sorted(tiles_of(rules.legal(remaining_hand(s, sit.viewer), sit.record.led)))
        actions[i, :len(legal)] = legal
        canon[i] = CANON[s.decl_id]
    return states, xs, actions, canon


def test_build_and_with_decoys_are_unchanged():
    base_b = handnet.build()
    decoy_b = handnet.with_decoys(handnet.build())
    base = base_b.compile()
    decoy = decoy_b.compile()
    assert list(decoy_b.l1) == list(base_b.l1) + ["decoy-offshoot", "decoy-unrelated", "decoy-near-miss"]
    assert list(decoy_b.l2) == list(base_b.l2)
    assert np.all(decoy.w2[:, len(base_b.l1):] == 0)
    _, xs = _rows(base, 300, seed=13)
    assert np.array_equal(forward(base, xs).out, forward(decoy, xs).out)

    cal = handnet.with_calibration(handnet.build()).compile()
    assert FieldNet.from_bytes(cal.to_bytes()).to_bytes() == cal.to_bytes()
    assert cal.s1 == cal.s2 == 0 and cal.layout == "field-v2"


def test_calibration_controls_match_names_and_ablation_damage():
    B = handnet.with_calibration(handnet.build())
    net = B.compile()
    l1_names, l2_names = list(B.l1), list(B.l2)
    _, xs, actions, canon = _rows_with_actions(net, 1500, seed=17)
    acts = forward(net, xs)
    base_pick = picks(acts.out, actions, canon)
    facts = Facts(xs)

    tens6, _ = handnet.count_slots(5)
    pwin = xs[:, handnet.f_winning("partner")].astype(bool)
    fives = xs[:, handnet.f_ten(tens6[1])].astype(bool)

    for spec in handnet.CALIBRATION_SPECS:
        layer = spec["layer"]
        unit_name = spec["unit"]
        j = l1_names.index(unit_name) if layer == 1 else l2_names.index(unit_name)
        act = acts.a1[:, j] if layer == 1 else acts.a2[:, j]

        if spec["control"] is not None:
            want = control(spec["control"], facts).astype(np.int64)
            assert np.array_equal(act, want), unit_name
        else:
            want = pwin.astype(np.int64) + fives.astype(np.int64)
            assert np.array_equal(act, want), unit_name

        on = act > 0
        off = ~on
        assert on.any() and off.any(), unit_name

        abl = downstream(net, xs, layer, j, 0)
        abl_pick = picks(abl, actions, canon)

        # Off-support: zero logit and pick damage
        assert np.array_equal(abl[off], acts.out[off]), f"{unit_name}: off-support logit change"
        assert np.array_equal(abl_pick[off], base_pick[off]), f"{unit_name}: off-support pick change"

        # On-support: nonzero logit damage on every active row, and nonzero pick damage
        diff = np.abs(abl[on] - acts.out[on])
        assert (diff.sum(axis=1) > 0).all(), f"{unit_name}: missing on-support logit damage"
        assert (abl_pick[on] != base_pick[on]).any(), f"{unit_name}: no on-support pick damage"

    # Branch separation on cal-or-split vs shared effect on cal-or-shared
    even = np.array(handnet.EVEN_TILES)
    odd = np.array(handnet.ODD_TILES)
    only_pwin = pwin & ~fives
    only_fives = ~pwin & fives
    assert only_pwin.any() and only_fives.any()

    abl_split = downstream(net, xs, 1, l1_names.index("cal-or-split"), 0)
    d_split = acts.out - abl_split
    assert (d_split[only_pwin][:, even] == 5000).all()
    assert (d_split[only_pwin][:, odd] == 0).all()
    assert (d_split[only_fives][:, odd] == 5000).all()
    assert (d_split[only_fives][:, even] == 0).all()

    abl_shared = downstream(net, xs, 1, l1_names.index("cal-or-shared"), 0)
    d_shared = acts.out - abl_shared
    assert (d_shared[only_pwin][:, even] == 5000).all()
    assert (d_shared[only_pwin][:, odd] == 0).all()
    assert (d_shared[only_fives][:, even] == 5000).all()
    assert (d_shared[only_fives][:, odd] == 0).all()


def test_graded_controls_have_non_degenerate_activation_bands():
    B = handnet.with_calibration(handnet.build())
    net = B.compile()
    l1_names, l2_names = list(B.l1), list(B.l2)
    _, xs = _rows(net, 1500, seed=17)
    acts = forward(net, xs)

    for spec in handnet.CALIBRATION_SPECS:
        if spec["kind"] != "graded":
            continue
        layer = spec["layer"]
        unit_name = spec["unit"]
        j = l1_names.index(unit_name) if layer == 1 else l2_names.index(unit_name)
        act = acts.a1[:, j] if layer == 1 else acts.a2[:, j]
        pos = act[act > 0]
        uniq = np.unique(pos)
        assert len(uniq) >= 2, unit_name
        q10, q50, q90, q99 = np.quantile(pos, [0.1, 0.5, 0.9, 0.99])
        assert q99 > q50 and q99 > q10, f"{unit_name}: degenerate quantiles {(q10, q50, q90, q99)}"
        if len(uniq) >= 3:
            assert q90 > q10, f"{unit_name}: degenerate p10..p90 {(q10, q50, q90)}"
