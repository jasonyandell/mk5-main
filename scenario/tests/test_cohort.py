# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The top cohort (`Config.cohort`): referee = core to the bit in every arm,
each arm moves values, and the band is what it says it is."""
import pytest

from arena.walt_play import parse_walt_spec
from scenario.compiled import CompiledWalt
from scenario.planner import Config, Rung, Walt, _cohort
from scenario.tests.test_compiled import _same, _states

ARMS = [(1.0, True, False), (1.0, False, True), (1.0, True, True)]


@pytest.mark.parametrize("cohort", ARMS)
@pytest.mark.parametrize("floor", [1, 4])
def test_core_matches_the_referee_and_the_arm_is_not_idle(cohort, floor):
    rungs = (Rung(4, 4), Rung(12, None, floor))
    cfg = Config(rungs, seed=3, cohort=cohort)
    ref, fast, plain = Walt(cfg), CompiledWalt(cfg), CompiledWalt(Config(rungs, seed=3))
    moved = 0
    for state in _states(10, seed=77, min_plays=8):
        want = ref.decide(state, 30)
        _same(want, fast.decide(state, 30))
        assert ref.nodes == fast.nodes
        moved += want[1] != plain.decide(state, 30)[1]
    assert moved > 0


def test_the_band():
    q = {3: 0.50, 5: 0.60, 9: 0.45}
    # n = 100: p = 61/102, one standard error is 0.0490
    assert _cohort(q, True, 1.0, 100) == [5]
    assert _cohort(q, True, 2.1, 100) == [3, 5]
    assert _cohort(q, False, 1.1, 100) == [3, 9]
    assert _cohort(q, True, 0.0, 100) == [5]


def test_own_moves_at_z_zero_are_the_plain_max():
    """Exact ties share their value, so their mean is the max (to rounding)."""
    rungs = (Rung(4, 4), Rung(12, None))
    a, b = CompiledWalt(Config(rungs, cohort=(0.0, True, False))), CompiledWalt(Config(rungs))
    for state in _states(10, seed=5, min_plays=8):
        x, y = a.decide(state, 30)[1], b.decide(state, 30)[1]
        assert x == pytest.approx(y, abs=1e-9)


def test_the_spec():
    assert parse_walt_spec("k1,C=1:SF").walt.config.cohort == (1.0, True, True)
    with pytest.raises(ValueError):
        parse_walt_spec("k1,C=1:X")
    with pytest.raises(ValueError):
        parse_walt_spec("k1,C=1:S,t=margin")
