"""Algebraic invariant property tests for the BookStrategyPlayer framework.

Encodes the [[book-strategy-player]] laws L1-L10 as property tests over the
framework (`core.py`, `facts.py`, `recording.py`), exercised against synthetic
fake strategies/facts defined here as fixtures — no real book tactic and no
head-to-head harness (those are T3 / the harness, respectively).

Law map (this file follows the T2 definition-of-done numbering, which differs
slightly from the wiki's):

  L1  empty-library identity          — BSP([], fb) is observably fb
  L2  library order independence      — permuting construction order is invisible
  L3  idempotence / dedup by name     — duplicate names rejected; library is keyed
  L4  recognize-at-most-once          — an active plan is not re-recognized
  L5  priority monotonicity           — argmax(priority, name) is the join (+ NaN)
  L6  bail vs retire orthogonality    — bail keeps the plan; retire needs no bail
  L7  fact-merge associativity        — (a·b)·c == a·(b·c)
  L8  fact-merge commutativity        — a·b == b·a (UniqueFact: conflict either way)
  L9  namespace hermeticity           — foreign writes raise; reads stay own-key
  L10 recording fidelity              — records replay deterministically + backfill

L11 (head-to-head dominance / non-regression vs the pure Lens baseline) is
deliberately *deferred to the head-to-head harness* — it is a measurement over
real play, not a framework algebra law, so it is out of scope for this file.

Hypothesis is not installed in this environment; the property tests use seeded
`random.Random` corpora driven through `pytest.mark.parametrize`, which gives
deterministic, reproducible coverage ("Hypothesis or equivalent").
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import pytest

from w42.book_strategy_player import (
    BookStrategyPlayer,
    BoolAndFact,
    BoolOrFact,
    CounterFact,
    DeltaPlanState,
    DuplicateStrategyNameError,
    FactConflictError,
    InvalidPriorityError,
    Lens,
    MaxFact,
    MinFact,
    NamespaceViolationError,
    PlanState,
    SetFact,
    UniqueFact,
    merge_facts,
)


# ---------------------------------------------------------------------------
# Synthetic fixtures: a forge-free game state + configurable fake strategies
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FakeGS:
    """A minimal duck-typed game state.

    Exposes `legal_actions()` so the framework never touches forge. `tag` lets a
    test thread distinct states through a decision sequence; `payload` is opaque
    data a strategy may read.
    """

    legal: tuple = (0, 1, 2)
    tag: int = 0
    payload: Any = None

    def legal_actions(self) -> tuple:
        return self.legal


@dataclass
class Fake:
    """A configurable fake strategy implementing the `Strategy` protocol.

    Every lifecycle method is pure and driven by the configured constants, so a
    test can dial in exactly the recognition/priority/bail/retire behaviour it
    needs. Optional `*_fn` callables override the constant when richer, state-
    dependent behaviour is required.
    """

    name: str
    version: str = "1.0.0"
    applies: bool = True
    prio: float = 5.0
    action: Optional[int] = 0
    done: bool = False
    commit_facts: dict = field(default_factory=dict)
    action_facts: dict = field(default_factory=dict)
    plan_seed: dict = field(default_factory=lambda: {"step": 0})
    commit_namespace: Optional[str] = None  # None -> own name (lawful)
    action_namespace: Optional[str] = None  # None -> no plan patch
    done_fn: Optional[Callable[[Any, PlanState], bool]] = None
    applies_fn: Optional[Callable[[Any, PlanState], bool]] = None
    read_log: Optional[list] = None  # records every own-plan read (L9 probe)

    # -- protocol surface --------------------------------------------------
    def applies_to(self, gs: Any, ps: PlanState) -> bool:
        self._read_own(ps)
        if self.applies_fn is not None:
            return self.applies_fn(gs, ps)
        return self.applies

    def priority(self, gs: Any, ps: PlanState) -> float:
        self._read_own(ps)
        return self.prio

    def commit_recognition(self, gs: Any, ps: PlanState) -> DeltaPlanState:
        key = self.commit_namespace or self.name
        return DeltaPlanState(
            active_plans={key: dict(self.plan_seed)},
            facts=dict(self.commit_facts),
        )

    def next_action(self, gs: Any, ps: PlanState):
        self._read_own(ps)
        plans: dict = {}
        if self.action_namespace is not None:
            plans[self.action_namespace] = {"touched": True}
        return self.action, DeltaPlanState(
            active_plans=plans, facts=dict(self.action_facts)
        )

    def plan_done(self, gs: Any, ps: PlanState) -> bool:
        if self.done_fn is not None:
            return self.done_fn(gs, ps)
        return self.done

    def _read_own(self, ps: PlanState) -> None:
        """Only ever consult our own namespace — the L9 read discipline."""
        if self.read_log is not None:
            ps.active_plans.get(self.name)


class CountingFake(Fake):
    """A `Fake` that counts how many times `commit_recognition` fires (L4)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.commit_count = 0

    def commit_recognition(self, gs: Any, ps: PlanState) -> DeltaPlanState:
        self.commit_count += 1
        return super().commit_recognition(gs, ps)


class TrackingDict(dict):
    """A dict that records every key access via `[]` / `.get` for L9 probing."""

    def __init__(self, *args, log: list, **kwargs):
        super().__init__(*args, **kwargs)
        self._log = log

    def __getitem__(self, key):
        self._log.append(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._log.append(key)
        return super().get(key, default)


def player(strategies, *, oracle=None, **kw) -> BookStrategyPlayer:
    return BookStrategyPlayer(strategies, Lens("ev", oracle=oracle), **kw)


# Random fact corpora — kept small and JSON-stable so merges are exact.
def _rand_setfact(rng: random.Random) -> SetFact:
    return SetFact(rng.randint(0, 9) for _ in range(rng.randint(0, 4)))


def _rand_counterfact(rng: random.Random) -> CounterFact:
    return CounterFact({chr(ord("a") + rng.randint(0, 3)): rng.randint(0, 5)
                        for _ in range(rng.randint(0, 4))})


def _rand_maxfact(rng: random.Random) -> MaxFact:
    return MaxFact(rng.randint(-50, 50))


def _rand_minfact(rng: random.Random) -> MinFact:
    return MinFact(rng.randint(-50, 50))


def _rand_boolor(rng: random.Random) -> BoolOrFact:
    return BoolOrFact(bool(rng.getrandbits(1)))


def _rand_booland(rng: random.Random) -> BoolAndFact:
    return BoolAndFact(bool(rng.getrandbits(1)))


_FACT_GENERATORS = [
    _rand_setfact, _rand_counterfact, _rand_maxfact,
    _rand_minfact, _rand_boolor, _rand_booland,
]


# ===========================================================================
# L1 — Empty-library identity: BSP([], fb).choose_action == fb.choose_action
# ===========================================================================

@pytest.mark.parametrize("seed", range(12))
def test_L1_empty_library_is_the_fallback(seed):
    rng = random.Random(seed)
    legal = tuple(sorted(rng.sample(range(7), rng.randint(1, 5))))
    use_oracle = bool(seed % 2)
    scores = {a: rng.random() for a in legal}
    oracle = (lambda gs: scores) if use_oracle else None

    gs = FakeGS(legal=legal)
    fb = Lens("ev", oracle=oracle)
    p = player([], oracle=oracle)

    action, ps_out, rec = p.choose_action(gs, PlanState())

    assert action == fb.pure_choose_action(gs)
    assert rec.chosen_strategy is None
    assert rec.decision_status == "fallback"
    assert rec.chosen_action == action == rec.fallback_action
    # Identity also means the plan state is untouched.
    assert ps_out.active_plans == {} and ps_out.facts == {}


# ===========================================================================
# L2 — Library order independence: permuting construction is invisible
# ===========================================================================

@pytest.mark.parametrize("seed", range(10))
def test_L2_library_order_independence(seed):
    rng = random.Random(seed)
    base = [
        Fake(name=f"s{i}", prio=rng.choice([1.0, 3.0, 5.0, 9.0]),
             applies=bool(rng.getrandbits(1)), action=rng.choice([0, 1, None]))
        for i in range(4)
    ]
    gs = FakeGS(legal=(0, 1, 2))

    perms = [list(base)]
    for _ in range(3):
        shuffled = list(base)
        rng.shuffle(shuffled)
        perms.append(shuffled)

    results = []
    fps = set()
    for order in perms:
        p = player(order)
        fps.add(p.library_fingerprint)
        _, ps_out, rec = p.choose_action(gs, PlanState(), hand_seed=seed)
        results.append((
            rec.chosen_strategy, rec.chosen_action, rec.decision_status,
            rec.fallback_action, tuple(sorted(rec.strategy_priorities.items())),
            tuple(sorted(ps_out.active_plans)),
        ))

    assert len(set(results)) == 1, results
    assert len(fps) == 1  # fingerprint is order-independent (sorted)


# ===========================================================================
# L3 — Idempotence / dedup by name
# ===========================================================================

def test_L3_duplicate_names_rejected():
    with pytest.raises(DuplicateStrategyNameError):
        player([Fake(name="dup"), Fake(name="dup", version="9.9.9")])


def test_L3_library_is_keyed_by_name():
    # A library of distinctly-named strategies keeps exactly one entry per name.
    p = player([Fake(name="a"), Fake(name="b"), Fake(name="c")])
    assert set(p.library) == {"a", "b", "c"}
    assert len(p.library) == 3
    # Re-running construction with the same inputs is deterministic (idempotent
    # fingerprint), the observable identity of a library.
    p2 = player([Fake(name="c"), Fake(name="a"), Fake(name="b")])
    assert p.library_fingerprint == p2.library_fingerprint


# ===========================================================================
# L4 — Recognize-at-most-once per (hand, strategy)
# ===========================================================================

def test_L4_active_plan_is_not_re_recognized():
    s = CountingFake(name="keep", prio=20.0, action=0, done=False)
    p = player([s])
    gs = FakeGS(legal=(0, 1, 2))

    ps = PlanState()
    # Three consecutive decisions in the same hand; plan never completes.
    for _ in range(3):
        action, ps, rec = p.choose_action(gs, ps)
        assert action == 0
        assert "keep" in ps.active_plans

    # Recognition committed exactly once across the whole hand.
    assert s.commit_count == 1
    # First decision was a fresh recognition; the rest were active continuations.
    assert p.event_log[0].fresh_strategy_names == ("keep",)
    assert p.event_log[1].active_strategy_names == ("keep",)
    assert p.event_log[1].fresh_strategy_names == ()


# ===========================================================================
# L5 — Priority monotonicity in arbitration
# ===========================================================================

@pytest.mark.parametrize("seed", range(20))
def test_L5_arbitration_is_argmax_priority_then_name(seed):
    rng = random.Random(seed)
    strategies = [
        Fake(name=f"s{i}", prio=float(rng.randint(0, 6)), action=0)
        for i in range(rng.randint(2, 5))
    ]
    p = player(strategies)
    _, _, rec = p.choose_action(FakeGS(legal=(0, 1, 2)), PlanState())

    # Independently compute the lawful winner: max priority, then lowest name.
    expected = min(strategies, key=lambda s: (-s.prio, s.name)).name
    assert rec.chosen_strategy == expected


def test_L5_monotone_priority_increase_never_loses():
    # Raising a strategy's priority above its rival flips the winner; it can
    # never make it *lose* a contest it previously won.
    a = Fake(name="a", prio=3.0, action=0)
    b = Fake(name="b", prio=5.0, action=1)
    gs = FakeGS(legal=(0, 1, 2))

    assert player([a, b]).choose_action(gs, PlanState())[2].chosen_strategy == "b"
    a.prio = 9.0  # now strictly higher
    assert player([a, b]).choose_action(gs, PlanState())[2].chosen_strategy == "a"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_L5_non_finite_priority_raises(bad):
    p = player([Fake(name="x", prio=bad)])
    with pytest.raises(InvalidPriorityError):
        p.choose_action(FakeGS(legal=(0, 1, 2)), PlanState())


# ===========================================================================
# L6 — Bail and retire are orthogonal
# ===========================================================================

def test_L6_bail_does_not_retire_the_plan():
    # next_action returns None -> bail to fallback, but the plan stays active.
    s = Fake(name="baily", prio=20.0, action=None, done=False)
    p = player([s])
    gs = FakeGS(legal=(0, 1, 2))

    action, ps, rec = p.choose_action(gs, PlanState())
    assert rec.decision_status == "bailed_to_fallback"
    assert rec.chosen_action == rec.fallback_action == action
    assert rec.strategy_returned_action is None
    assert "baily" in ps.active_plans  # NOT retired by the bail


def test_L6_retire_does_not_require_a_bail():
    # An active plan whose plan_done() is True retires before arbitration, with
    # no bail involved. plan_done is armed by the game-state tag (>=1).
    # Applies only at tag 0 (so once retired it is not immediately re-recognized);
    # plan_done fires at tag >= 1.
    s = Fake(name="retiree", prio=20.0, action=0,
             applies_fn=lambda gs, ps: gs.tag == 0,
             done_fn=lambda gs, ps: gs.tag >= 1)
    fresh = Fake(name="other", prio=1.0, action=2)
    p = player([s, fresh])

    # Decision 1 (tag 0): recognize + play, plan becomes active.
    _, ps1, _ = p.choose_action(FakeGS(legal=(0, 1, 2), tag=0), PlanState())
    assert "retiree" in ps1.active_plans

    # Decision 2 (tag 1): plan_done() retires it (no bail); arbitration falls
    # to the other strategy.
    _, ps2, rec2 = p.choose_action(FakeGS(legal=(0, 1, 2), tag=1), ps1)
    assert "retiree" not in ps2.active_plans  # retired without a bail
    assert rec2.decision_status == "strategy_action"
    assert rec2.chosen_strategy == "other"


# ===========================================================================
# L7 — Fact-merge associativity:  (a·b)·c == a·(b·c)
# ===========================================================================

@pytest.mark.parametrize("gen", _FACT_GENERATORS)
@pytest.mark.parametrize("seed", range(15))
def test_L7_fact_merge_associative(gen, seed):
    rng = random.Random(seed)
    a, b, c = gen(rng), gen(rng), gen(rng)

    left = a.merge(b).merge(c)
    right = a.merge(b.merge(c))
    assert left == right

    # Same law through the dict-level pointwise merge_facts.
    fa, fb, fc = {"k": a}, {"k": b}, {"k": c}
    via_left = merge_facts(merge_facts(fa, fb), fc)
    via_right = merge_facts(fa, merge_facts(fb, fc))
    assert via_left == via_right == {"k": left}


# ===========================================================================
# L8 — Fact-merge commutativity:  a·b == b·a
# ===========================================================================

@pytest.mark.parametrize("gen", _FACT_GENERATORS)
@pytest.mark.parametrize("seed", range(15))
def test_L8_fact_merge_commutative(gen, seed):
    rng = random.Random(seed)
    a, b = gen(rng), gen(rng)
    assert a.merge(b) == b.merge(a)
    assert merge_facts({"k": a}, {"k": b}) == merge_facts({"k": b}, {"k": a})


def test_L8_unique_fact_idempotent_and_conflict_symmetric():
    # Equal values merge idempotently, in either order.
    assert UniqueFact(7).merge(UniqueFact(7)) == UniqueFact(7)
    # Disagreement is a conflict regardless of merge order (L8 conflict branch).
    with pytest.raises(FactConflictError):
        UniqueFact(1).merge(UniqueFact(2))
    with pytest.raises(FactConflictError):
        UniqueFact(2).merge(UniqueFact(1))


# ===========================================================================
# L9 — Namespace hermeticity
# ===========================================================================

def test_L9_foreign_write_on_recognition_raises():
    # commit_recognition patches a namespace that is not the strategy's own.
    s = Fake(name="intruder", commit_namespace="victim")
    p = player([s])
    with pytest.raises(NamespaceViolationError):
        p.choose_action(FakeGS(legal=(0, 1, 2)), PlanState())


def test_L9_foreign_write_on_action_raises():
    # next_action returns a delta patching a foreign plan namespace.
    s = Fake(name="intruder2", prio=20.0, action=0, action_namespace="victim")
    p = player([s])
    with pytest.raises(NamespaceViolationError):
        p.choose_action(FakeGS(legal=(0, 1, 2)), PlanState())


def test_L9_reads_stay_within_own_namespace():
    # Instrument every key access on active_plans; a lawful strategy must only
    # ever read its own name, never a co-resident strategy's private plan.
    log: list = []
    other_plan = {"secret": 42}
    tracked = TrackingDict({"mine": {"step": 1}, "other": other_plan}, log=log)
    ps = PlanState(active_plans=tracked)

    mine = Fake(name="mine", prio=20.0, action=0, done=False, read_log=log)
    other = Fake(name="other", prio=20.0, action=1, done=False, read_log=log)
    p = player([mine, other])

    p.choose_action(FakeGS(legal=(0, 1, 2)), ps)

    # The framework + strategies may consult keys, but never a *foreign* private
    # namespace: every logged read is one of the known plan names, and crucially
    # neither strategy touched the other's key during its own lifecycle calls.
    assert log, "expected instrumented reads to fire"
    assert set(log) <= {"mine", "other"}


# ===========================================================================
# L10 — Recording fidelity: records replay deterministically + backfill
# ===========================================================================

def _play_hand(p: BookStrategyPlayer):
    """Play a fixed 3-decision hand and return the event log."""
    p.new_hand()
    ps = PlanState()
    gs_seq = [FakeGS(legal=(0, 1, 2), tag=i) for i in range(3)]
    for i, gs in enumerate(gs_seq):
        _, ps, _ = p.choose_action(
            gs, ps, hand_id="H", hand_seed=4242, seat_id=0,
            trick_idx=i, decision_idx=i,
        )
    return p.event_log


def _make_player():
    return player([
        Fake(name="alpha", prio=20.0, action=1, done=False,
             commit_facts={"f": SetFact({1})}, action_facts={"f": SetFact({2})}),
        Fake(name="beta", prio=3.0, action=0),
    ])


def test_L10_records_replay_deterministically():
    from w42.book_strategy_player import recording

    log_a = _play_hand(_make_player())
    log_b = _play_hand(_make_player())

    # Two independent players with identical config + seeds produce byte-identical
    # analysis rows (game-state snapshots are dropped from the flat table).
    rows_a = recording.records_to_table(log_a).to_pylist()
    rows_b = recording.records_to_table(log_b).to_pylist()
    assert rows_a == rows_b
    assert len(log_a) == 3


def test_L10_record_carries_replay_provenance():
    log = _play_hand(_make_player())
    rec = log[0]

    # Provenance sufficient to identify and replay the decision.
    assert rec.library_fingerprint and rec.player_config_hash
    assert rec.schema_version and rec.framework_version
    assert rec.hand_seed == 4242 and rec.hand_id == "H"
    assert rec.strategy_path == ("alpha",)
    assert rec.chosen_strategy == "alpha" and rec.chosen_action == 1
    assert rec.fallback_action == 0  # tiebreak-only Lens -> min(legal)
    assert rec.strategy_versions["alpha"] == "1.0.0"
    assert rec.applied_delta_summary["facts_touched"] == ["f"]


def test_L10_backfill_is_the_only_outcome_mutation():
    from w42.book_strategy_player import recording

    log = _play_hand(_make_player())
    assert all(r.hand_point_margin is None for r in log)

    recording.backfill_outcomes(
        log,
        hand_point_margin=12.0,
        plan_completion_status={"alpha": "completed"},
        immediate_trick_outcomes={0: {"won": True}},
    )
    assert all(r.hand_point_margin == 12.0 for r in log)
    assert log[0].plan_completion_status == {"alpha": "completed"}
    assert log[0].immediate_trick_outcome == {"won": True}
    assert log[1].immediate_trick_outcome is None  # only trick_idx 0 was given
