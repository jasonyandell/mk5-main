# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

from dataclasses import replace

import numpy as np
import pytest

from lem.probe.names import CONTROLS, SEATS, SUIT, Facts, auc, clutter, compile_position, control, mcc, midranks, tile_id
from scenario.field import CANON, features
from scenario.record import empty_record
from scenario.rules import mask_of, rules_for, tiles_of

RULES = rules_for(6)
OPEN = dict(hand=["6-6", "6-5", "5-5", "4-1", "3-3", "2-0", "1-0"], trick=[], earlier=[], bid=30, we_bid=True, us=0)


def _deal(seed, rules=RULES):
    """A random hand played to a random point: (seat, own, record, bidder)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(28)
    hands = [set(order[7 * s:7 * s + 7].tolist()) for s in range(4)]
    bidder = int(rng.integers(4))
    rec = empty_record(bidder)
    for _ in range(int(rng.integers(0, 27))):
        s = rec.seat
        t = int(rng.choice(tiles_of(rules.legal(mask_of(hands[s]), rec.led))))
        hands[s].remove(t)
        rec = rec.advance(t, rules)
    return rec.seat, hands[rec.seat], rec, bidder


def _name(t):
    from forge.oracle.tables import DOMINO_HIGH, DOMINO_LOW
    return f"{DOMINO_HIGH[t]}-{DOMINO_LOW[t]}"


@pytest.mark.parametrize("seed", range(210))
def test_a_written_position_is_the_played_one(seed):
    """Play with any pip trump; write the position with its tiles renamed; read the same features."""
    pip = seed % 7
    real = rules_for(pip)
    seat, own, rec, bidder = _deal(seed, real)
    want = np.zeros(len(compile_position(OPEN)), np.uint8)
    want[features(real, seat, mask_of(own), rec, 31, bidder % 2, "field-v2")] = 1
    new = CANON[pip]
    own = [new[t] for t in own]
    rec = replace(rec, played=mask_of(new[t] for t in tiles_of(rec.played)), trick=tuple(new[t] for t in rec.trick),
                  forbid=tuple(mask_of(new[t] for t in tiles_of(f)) for f in rec.forbid))
    earlier = [t for t in tiles_of(rec.played) if t not in rec.trick]
    voids = {}
    for name, rel in SEATS.items():
        shown = rec.forbid[(seat + rel) % 4]
        i = (seat + rel - rec.leader) % 4
        now = i < len(rec.trick) and not RULES.follows(rec.trick[i], rec.trick[0])
        led = RULES.follow_bits[RULES.led_suit[rec.trick[0]]] if rec.trick else 0
        suits = [s for s in range(7) if shown & mask_of(SUIT[s]) == mask_of(SUIT[s])]
        voids[name] = [s for s in suits if earlier and not (now and mask_of(SUIT[s]) == led)]
    p = dict(hand=[_name(t) for t in own], trick=[_name(t) for t in rec.trick], earlier=[_name(t) for t in earlier],
             voids=voids, bid=31, we_bid=seat % 2 == bidder % 2, us=rec.banked[seat % 2], trump=pip)
    assert np.array_equal(compile_position(p), want)


@pytest.mark.parametrize("change, why", [
    (dict(trick=["6-6"]), "twice"), (dict(hand=["6-6"]), "tiles"), (dict(us=3), "points"), (dict(bid=29), "bid"),
    (dict(voids={"left": [6]}), "before"), (dict(earlier=["0-0"]), "fours"), (dict(hand=["7-7"]), "read"), (dict(trump=7), "read"),
])
def test_an_impossible_position_is_refused(change, why):
    with pytest.raises(ValueError, match=why):
        compile_position(OPEN | change)


def test_a_predicate_reads_the_position():
    follow = OPEN | dict(trick=["4-2", "6-0"])                      # partner led 4-2, right trumped it
    f = Facts(np.stack([compile_position(OPEN), compile_position(follow)]))
    for text, want in {
        'lead & hand["6-6"]': [1, 0], "third & right_wins & led(4)": [0, 1], "n_hand(6) == 2": [1, 1],
        "n_hand(5) == 1": [1, 1], "void_right(4) | void_left(4)": [0, 1], "~lead & (n_trick(6) >= 1)": [0, 1],
        "count_in_hand == 15": [1, 1], "need >= 30": [1, 1], "slack == 12": [1, 1], 'partner["4-2"]': [0, 1],
        "trick_no == 1": [1, 1], "1 <= n_gone(6) < 2": [0, 1], "doubles + n_hand(6) > 4": [1, 1],
    }.items():
        assert f.eval(text).tolist() == [bool(w) for w in want], text


@pytest.mark.parametrize("text", ["__import__('os')", "lead.sum()", "lead and last", "n_hand(6)", "hand[0]", "led(9) ", "lead &"])
def test_anything_else_is_refused(text):
    with pytest.raises(ValueError):
        Facts(compile_position(OPEN)[None]).eval(text)


def test_auc():
    z = np.array([1, 2, 2, 5])
    assert auc(midranks(z), np.array([False, False, True, True])) == 0.875
    assert np.isnan(auc(midranks(z), np.zeros(4, bool)))
    assert tile_id("4-6") == tile_id("6-4")


def test_a_row_is_shown_and_words_are_read():
    follow = OPEN | dict(trick=["4-2", "6-0"])
    f = Facts(np.stack([compile_position(OPEN), compile_position(follow)]), {"holds-master": np.array([True, False])})
    assert f.eval('word("holds-master") & lead').tolist() == [True, False]
    with pytest.raises(ValueError):
        f.eval('word("made")')
    assert "I lead" in f.show(0) and "we bid 30, need 30, slack 12" in f.show(0)
    line = f.show(1)
    assert "open trick: partner 4-2, right 6-0 (right winning)" in line
    assert "my hand: 6-6 6-5 5-5** 4-1* 3-3 2-0 1-0" in line and "played: 6-0 4-2" in line


def test_mcc():
    a = np.array([True, True, False, False])
    assert mcc(a, a) == 1 and mcc(a, ~a) == -1 and mcc(a, np.ones(4, bool)) == 0
    assert mcc(a, np.array([True, False, True, False])) == 0


@pytest.fixture(scope="module")
def dealt():
    x = np.zeros((3000, len(compile_position(OPEN))), np.uint8)
    for i in range(len(x)):
        seat, own, rec, bidder = _deal(i)
        x[i, features(RULES, seat, mask_of(own), rec, 31, bidder % 2, "field-v2")] = 1
    return x, Facts(x)


@pytest.mark.parametrize("name", CONTROLS)
def test_the_ruler_knows_its_controls(dealt, name):
    """Its own rule reads a control as true through the clutter, and no other control's rule does as well."""
    x, facts = dealt
    v = control(name, facts)
    assert len(np.unique(v)) == 2 if name.startswith("unrelated OR") else len(np.unique(v)) > 2     # the rest are dials
    rank = midranks(clutter(v, x, np.random.default_rng(0)))
    own = auc(rank, facts.eval(CONTROLS[name][1]))
    assert own > 0.9
    assert all(auc(rank, facts.eval(key)) < own for other, (_, key) in CONTROLS.items() if other != name)
