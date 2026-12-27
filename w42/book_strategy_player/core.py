"""BookStrategyPlayer core — the strategy algebra (A1-A9) and decision loop.

This is the framework half of [[book-strategy-player]]: a player that plays
through a finite library of named multi-step strategies, falling back to a pure
one-step baseline (`Lens("ev")`) when no strategy controls a decision. The whole
decision logic is the pure function

    Env + GameState + PlanState -> Action + PlanState' + DecisionRecord

with no IO. Recording is Writer-only and never feeds back into action choice.

The carriers and laws implemented here:

  - Library          finite map name->Strategy, duplicate names rejected (A1/L2,L3)
  - Arbitration      bounded join: argmax (priority, canonical name) (A2/L2,L6)
  - PlanState        per-hand state, evolved by deltas, never mutated (A3)
  - DeltaPlanState   namespace-keyed plan patches + monoid fact patches (A7)
  - Strategy         Sigma-algebra: 5 lifecycle ops + optional observe (A6)
  - Fallback/Library Reader env, immutable after construction (A5)
  - DecisionRecord   Writer output, replay-sufficient (A4/L10)

Concrete strategies, property tests, and the head-to-head harness are NOT in
this module — only the framework they run on.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

from .facts import FactValue, merge_facts

# An action is a legal slot index (0-6 in the forge zeb encoding). The framework
# is agnostic to the concrete type; it only requires equality + ordering for the
# canonical lowest-index tie-break.
Action = int

FRAMEWORK_VERSION = "book-strategy-player/1.0.0"
SCHEMA_VERSION = "decision-record/1.0.0"


# ---------------------------------------------------------------------------
# Contract errors
# ---------------------------------------------------------------------------

class DuplicateStrategyNameError(ValueError):
    """A library was constructed with two strategies sharing a name (L2)."""


class InvalidPriorityError(ValueError):
    """A strategy returned a NaN or non-finite priority (L6)."""


class NamespaceViolationError(ValueError):
    """A strategy delta touched another strategy's private plan state (L9)."""


class IllegalStrategyActionError(ValueError):
    """A winning strategy returned an illegal action (strict mode)."""


class IllegalFallbackActionError(ValueError):
    """The fallback proposed an illegal action — always a hard failure."""


# ---------------------------------------------------------------------------
# A7 — DeltaPlanState (plan patches + monoid fact patches)
# ---------------------------------------------------------------------------

# A plan patch is the new private state (a dict) for a strategy, or None to
# retire/delete that strategy's plan. An absent key means "no change".
PlanPatch = Optional[dict]


@dataclass(frozen=True)
class DeltaPlanState:
    """A pure, namespace-local proposal for evolving `PlanState`.

    `active_plans` maps strategy name -> patch (dict to set, None to retire).
    A strategy may only key its own name (enforced by namespace validation).
    `facts` maps fact key -> monoid `FactValue`; merged pointwise via L7/L8.
    """

    active_plans: dict[str, PlanPatch] = field(default_factory=dict)
    facts: dict[str, FactValue] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# A3 — PlanState (per-hand; evolved by delta application, never mutated)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanState:
    """Per-hand state: namespaced private plans + shared monoid facts.

    `active_plans[name]` is private to the strategy named `name` (L9). `facts`
    is the only shared channel. Instances are immutable; `apply` returns a new
    `PlanState` rather than mutating in place (A3).
    """

    active_plans: dict[str, dict] = field(default_factory=dict)
    facts: dict[str, FactValue] = field(default_factory=dict)

    def apply(self, delta: DeltaPlanState) -> "PlanState":
        """Return a new PlanState with `delta` applied (plans then facts)."""
        new_plans = dict(self.active_plans)
        for name, patch in delta.active_plans.items():
            if patch is None:
                new_plans.pop(name, None)
            else:
                new_plans[name] = patch
        new_facts = merge_facts(self.facts, delta.facts)
        return PlanState(active_plans=new_plans, facts=new_facts)

    def snapshot(self) -> dict:
        """A plain, JSON-friendly copy of state for the decision record."""
        return {
            "active_plans": {k: dict(v) for k, v in self.active_plans.items()},
            "facts": {k: _fact_repr(v) for k, v in self.facts.items()},
        }


def _fact_repr(value: FactValue) -> dict:
    """Render a fact wrapper for the record (type + inner value)."""
    inner = getattr(value, "value", value)
    if isinstance(inner, frozenset):
        inner = sorted(inner)
    elif isinstance(inner, Mapping):
        inner = dict(inner)
    return {"type": type(value).__name__, "value": inner}


# ---------------------------------------------------------------------------
# A6 — Strategy protocol (Sigma-algebra of lifecycle operations)
# ---------------------------------------------------------------------------

@runtime_checkable
class Strategy(Protocol):
    """A named, pure, multi-step strategy.

    All five lifecycle methods are pure functions of `(game_state, plan_state)`.
    `observe` is an optional opponent-modeling hook (extension point); the
    player calls it only if a strategy defines it.

    Priority convention (a library contract, not a framework law): an active
    continuation returns high priority (>=10), a fresh recognition returns low
    (1-5), so committed plans are not flipped by newcomers.
    """

    name: str
    version: str

    def applies_to(self, gs: Any, ps: PlanState) -> bool:
        """True when a fresh plan instance may be recognized at this decision."""
        ...

    def priority(self, gs: Any, ps: PlanState) -> float:
        """Finite, non-NaN arbitration priority under the supplied state."""
        ...

    def commit_recognition(self, gs: Any, ps: PlanState) -> DeltaPlanState:
        """Pure proposal creating this strategy's private plan state."""
        ...

    def next_action(
        self, gs: Any, ps: PlanState
    ) -> tuple[Action | None, DeltaPlanState]:
        """Return one legal action plus a delta, or (None, delta) to bail."""
        ...

    def plan_done(self, gs: Any, ps: PlanState) -> bool:
        """True when an active plan should retire before arbitration."""
        ...

    # Optional extension hook (not part of the Phase 1 decision loop):
    # def observe(self, opp_action, opp_seat, gs, ps) -> DeltaPlanState | None: ...


# ---------------------------------------------------------------------------
# A5 — Fallback (pure one-step proposal); Lens adapter
# ---------------------------------------------------------------------------

@runtime_checkable
class Fallback(Protocol):
    """A pure local action proposal used when no strategy controls a decision.

    `pure_choose_action` must not mutate game/plan/recording state or consume a
    live RNG stream (recording purity contract).
    """

    def pure_choose_action(self, gs: Any) -> Action:
        ...


@dataclass(frozen=True)
class Lens:
    """The `Lens("ev")` fallback adapter — utility-greedy over legal actions.

    Production use injects an `oracle(gs)` that returns a per-action utility
    score (sequence indexed by action, or mapping action->score); the lens picks
    the legal action with the highest score, tie-breaking on lowest index — the
    Lens v1 convention. With no oracle wired (e.g. framework self-tests, where
    the forge oracle is unavailable), it degrades to the documented tie-break
    alone: the lowest legal slot index. Either way the choice is pure.

    The head-to-head harness (out of scope here) adapts the batched forge
    `argmax_under_utility` into the single-state `oracle` shape.
    """

    utility: str = "ev"
    oracle: Callable[[Any], Sequence[float] | Mapping[int, float]] | None = None
    legal_actions: Callable[[Any], Sequence[Action]] | None = None

    @property
    def fingerprint(self) -> str:
        flavor = "scored" if self.oracle is not None else "tiebreak-only"
        return f"lens-v1:{self.utility}:{flavor}"

    def pure_choose_action(self, gs: Any) -> Action:
        legal = tuple(_resolve_legal(gs, self.legal_actions))
        if not legal:
            raise IllegalFallbackActionError("no legal actions available")
        if self.oracle is None:
            return min(legal)
        scores = self.oracle(gs)
        return min(legal, key=lambda a: (-_score_of(scores, a), a))


def _score_of(scores: Sequence[float] | Mapping[int, float], action: Action) -> float:
    if isinstance(scores, Mapping):
        return float(scores.get(action, float("-inf")))
    return float(scores[action])


# ---------------------------------------------------------------------------
# Candidate (active or freshly recognized strategy prepared for arbitration)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    strategy: Strategy
    priority: float
    commit_delta: DeltaPlanState
    committed_state: PlanState
    is_fresh: bool


# ---------------------------------------------------------------------------
# A4 — DecisionRecord (Writer output; replay-sufficient, L10)
# ---------------------------------------------------------------------------

@dataclass
class DecisionRecord:
    """One decision's append-only record.

    Decision-time fields are set at construction. Outcome fields
    (`immediate_trick_outcome`, `hand_point_margin`, `plan_completion_status`)
    are backfilled at hand-end by `recording.backfill_outcomes` — the only
    sanctioned post-hoc mutation. Recording never feeds back into play (A4).
    """

    # Provenance / replay identity (L10)
    schema_version: str = SCHEMA_VERSION
    framework_version: str = FRAMEWORK_VERSION
    player_id: str = "bsp"
    player_config_hash: str = ""
    library_fingerprint: str = ""
    strategy_versions: dict[str, str] = field(default_factory=dict)
    fallback_fingerprint: str = ""
    forge_version: str = ""
    rules_version: str = ""

    hand_id: str = ""
    hand_seed: int | str | None = None
    seat_id: int = -1
    trick_idx: int = -1
    decision_idx: int = -1

    # Decision-time snapshots
    game_state_snapshot: Any = None
    game_state_tensor: Any = None
    plan_state_snapshot: dict = field(default_factory=dict)

    strategy_path: tuple[str, ...] = ()
    legal_actions: tuple[Action, ...] = ()
    applicable_strategy_names: tuple[str, ...] = ()
    active_strategy_names: tuple[str, ...] = ()
    fresh_strategy_names: tuple[str, ...] = ()
    strategy_priorities: dict[str, float] = field(default_factory=dict)

    chosen_strategy: str | None = None
    chosen_action: Action | None = None
    fallback_action: Action | None = None
    strategy_returned_action: Action | None = None

    decision_status: str = "fallback"
    applied_delta_summary: dict = field(default_factory=dict)

    # Outcome fields — backfilled at hand-end
    immediate_trick_outcome: dict | None = None
    hand_point_margin: float | None = None
    plan_completion_status: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Legal-actions resolution (decoupled from forge by default)
# ---------------------------------------------------------------------------

def _resolve_legal(
    gs: Any, override: Callable[[Any], Sequence[Action]] | None
) -> tuple[Action, ...]:
    if override is not None:
        return tuple(override(gs))
    return _default_legal_actions(gs)


def _default_legal_actions(gs: Any) -> tuple[Action, ...]:
    """Best-effort legal actions: a `gs.legal_actions()` method, else forge.

    A duck-typed game state may expose `legal_actions()`; otherwise we lazily
    import the forge zeb rule (`ZebGameState` carries no method of its own).
    Keeping the forge import lazy lets the package import cleanly without torch.
    """
    method = getattr(gs, "legal_actions", None)
    if callable(method):
        return tuple(method())
    from forge.zeb.game import legal_actions as _zeb_legal  # lazy

    return tuple(_zeb_legal(gs))


# ---------------------------------------------------------------------------
# A1/A2/A3/A4/A5 — the player
# ---------------------------------------------------------------------------

class BookStrategyPlayer:
    """A player over a library of strategies with a pure fallback (A9).

    `BookStrategyPlayer(strategies=[], fallback=Lens("ev"))` is observably the
    fallback itself (L1): with an empty library every decision falls through to
    `fallback.pure_choose_action`.
    """

    def __init__(
        self,
        strategies: Sequence[Strategy],
        fallback: Fallback,
        *,
        legal_actions: Callable[[Any], Sequence[Action]] | None = None,
        strict: bool = True,
        record: bool = True,
        player_id: str = "bsp",
        rules_version: str = "zeb-v1",
        forge_version: str = "",
    ) -> None:
        library: dict[str, Strategy] = {}
        for s in strategies:
            if s.name in library:
                raise DuplicateStrategyNameError(
                    f"duplicate strategy name {s.name!r} in library"
                )
            library[s.name] = s

        self.library = library
        self.fallback = fallback
        self.strict = strict
        self.record = record
        self.player_id = player_id
        self.rules_version = rules_version
        self.forge_version = forge_version
        self._legal_actions = legal_actions

        self.strategy_versions = {
            name: getattr(s, "version", "?") for name, s in library.items()
        }
        self.library_fingerprint = _fingerprint(
            sorted(f"{n}@{v}" for n, v in self.strategy_versions.items())
        )
        self.fallback_fingerprint = getattr(
            fallback, "fingerprint", type(fallback).__name__
        )
        self.player_config_hash = _fingerprint(
            [self.library_fingerprint, str(self.fallback_fingerprint),
             player_id, rules_version, forge_version, str(strict)]
        )

        # Per-hand Writer buffer (A4). Reset with `new_hand`.
        self.event_log: list[DecisionRecord] = []

    # -- hand lifecycle ----------------------------------------------------

    def new_hand(self) -> None:
        """Clear the per-hand event log before playing a new hand."""
        self.event_log = []

    @staticmethod
    def empty_plan_state() -> PlanState:
        return PlanState()

    # -- the decision loop (5 phases) -------------------------------------

    def choose_action(
        self,
        gs: Any,
        ps: PlanState,
        *,
        hand_id: str = "",
        hand_seed: int | str | None = None,
        seat_id: int = -1,
        trick_idx: int = -1,
        decision_idx: int = -1,
        game_state_tensor: Any = None,
    ) -> tuple[Action, PlanState, DecisionRecord]:
        """Choose one action: retire -> recognize -> arbitrate -> apply -> play.

        Returns `(action, new_plan_state, decision_record)`. The record is also
        appended to `event_log` when recording is enabled.
        """
        # Phase 1 — retire completed active plans.
        ps1 = self._retire_done(gs, ps)

        # Phase 2 — build candidates (active continuations + fresh recognizers).
        candidates = self._build_candidates(gs, ps1)

        # Pure counterfactual: always compute the fallback proposal (recording
        # purity), and treat an illegal fallback as a hard failure.
        legal = tuple(_resolve_legal(gs, self._legal_actions))
        fallback_action = self.fallback.pure_choose_action(gs)
        if fallback_action not in legal:
            raise IllegalFallbackActionError(
                f"fallback proposed illegal action {fallback_action!r}; "
                f"legal={legal}"
            )

        # Phase 3 — arbitrate.
        winner = self._join(candidates)

        meta = self._candidate_meta(candidates)
        base = dict(
            hand_id=hand_id, hand_seed=hand_seed, seat_id=seat_id,
            trick_idx=trick_idx, decision_idx=decision_idx,
            game_state_snapshot=gs, game_state_tensor=game_state_tensor,
            plan_state_snapshot=ps1.snapshot(),
            legal_actions=legal, fallback_action=fallback_action, **meta,
        )

        if winner is None:
            rec = self._record(
                **base, strategy_path=(), chosen_strategy=None,
                chosen_action=fallback_action, strategy_returned_action=None,
                decision_status="fallback", applied_delta_summary={},
            )
            return self._emit(fallback_action, ps1, rec)

        # Phase 4 — commit the winner (no-op delta for active continuations).
        ps2 = ps1.apply(winner.commit_delta)
        action, delta = winner.strategy.next_action(gs, ps2)
        self._validate_namespace(winner.strategy, delta)
        path = (winner.strategy.name,)

        # Phase 5 — bail or play.
        if action is None:
            ps3 = ps2.apply(delta)
            rec = self._record(
                **base, strategy_path=path,
                chosen_strategy=winner.strategy.name,
                chosen_action=fallback_action, strategy_returned_action=None,
                decision_status="bailed_to_fallback",
                applied_delta_summary=_delta_summary(delta),
            )
            return self._emit(fallback_action, ps3, rec)

        if action not in legal:
            if self.strict:
                raise IllegalStrategyActionError(
                    f"strategy {winner.strategy.name!r} returned illegal "
                    f"action {action!r}; legal={legal}"
                )
            rec = self._record(
                **base, strategy_path=path,
                chosen_strategy=winner.strategy.name,
                chosen_action=fallback_action, strategy_returned_action=action,
                decision_status="illegal_strategy_action_fallback",
                applied_delta_summary={},
            )
            return self._emit(fallback_action, ps2, rec)

        ps3 = ps2.apply(delta)
        rec = self._record(
            **base, strategy_path=path,
            chosen_strategy=winner.strategy.name,
            chosen_action=action, strategy_returned_action=action,
            decision_status="strategy_action",
            applied_delta_summary=_delta_summary(delta),
        )
        return self._emit(action, ps3, rec)

    # -- optional opponent-observation hook (extension point) -------------

    def observe(self, opp_action: Action, opp_seat: int, gs: Any, ps: PlanState) -> PlanState:
        """Dispatch an opponent action to strategies defining `observe`."""
        new_ps = ps
        for s in self.library.values():
            hook = getattr(s, "observe", None)
            if callable(hook):
                delta = hook(opp_action, opp_seat, gs, new_ps)
                if delta is not None:
                    self._validate_namespace(s, delta)
                    new_ps = new_ps.apply(delta)
        return new_ps

    # -- phase helpers -----------------------------------------------------

    def _retire_done(self, gs: Any, ps: PlanState) -> PlanState:
        to_retire = {}
        for name in list(ps.active_plans):
            s = self.library.get(name)
            if s is not None and s.plan_done(gs, ps):
                to_retire[name] = None
        if not to_retire:
            return ps
        return ps.apply(DeltaPlanState(active_plans=to_retire))

    def _build_candidates(self, gs: Any, ps: PlanState) -> list[Candidate]:
        candidates: list[Candidate] = []
        for s in self.library.values():
            if s.name in ps.active_plans:
                prio = self._checked_priority(s, gs, ps)
                candidates.append(Candidate(
                    strategy=s, priority=prio,
                    commit_delta=DeltaPlanState(), committed_state=ps,
                    is_fresh=False,
                ))
            elif s.applies_to(gs, ps):
                delta = s.commit_recognition(gs, ps)
                self._validate_namespace(s, delta)
                prio = self._checked_priority(s, gs, ps)
                candidates.append(Candidate(
                    strategy=s, priority=prio,
                    commit_delta=delta, committed_state=ps.apply(delta),
                    is_fresh=True,
                ))
        return candidates

    @staticmethod
    def _join(candidates: Sequence[Candidate]) -> Candidate | None:
        """Bounded join: highest priority, then canonical (lowest) name (A2)."""
        if not candidates:
            return None
        return min(candidates, key=lambda c: (-c.priority, c.strategy.name))

    @staticmethod
    def _checked_priority(s: Strategy, gs: Any, ps: PlanState) -> float:
        p = s.priority(gs, ps)
        if not math.isfinite(p):
            raise InvalidPriorityError(
                f"strategy {s.name!r} returned non-finite priority {p!r}"
            )
        return float(p)

    @staticmethod
    def _validate_namespace(s: Strategy, delta: DeltaPlanState) -> None:
        for key in delta.active_plans:
            if key != s.name:
                raise NamespaceViolationError(
                    f"strategy {s.name!r} patched foreign plan namespace {key!r}"
                )

    @staticmethod
    def _candidate_meta(candidates: Sequence[Candidate]) -> dict:
        return dict(
            applicable_strategy_names=tuple(sorted(c.strategy.name for c in candidates)),
            active_strategy_names=tuple(sorted(c.strategy.name for c in candidates if not c.is_fresh)),
            fresh_strategy_names=tuple(sorted(c.strategy.name for c in candidates if c.is_fresh)),
            strategy_priorities={c.strategy.name: c.priority for c in candidates},
        )

    def _record(self, **kwargs: Any) -> DecisionRecord:
        return DecisionRecord(
            schema_version=SCHEMA_VERSION,
            framework_version=FRAMEWORK_VERSION,
            player_id=self.player_id,
            player_config_hash=self.player_config_hash,
            library_fingerprint=self.library_fingerprint,
            strategy_versions=dict(self.strategy_versions),
            fallback_fingerprint=str(self.fallback_fingerprint),
            forge_version=self.forge_version,
            rules_version=self.rules_version,
            **kwargs,
        )

    def _emit(
        self, action: Action, ps_out: PlanState, rec: DecisionRecord
    ) -> tuple[Action, PlanState, DecisionRecord]:
        if self.record:
            self.event_log.append(rec)
        return action, ps_out, rec


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fingerprint(parts: Sequence[str]) -> str:
    h = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return h[:16]


def _delta_summary(delta: DeltaPlanState) -> dict:
    return {
        "plans_set": sorted(k for k, v in delta.active_plans.items() if v is not None),
        "plans_retired": sorted(k for k, v in delta.active_plans.items() if v is None),
        "facts_touched": sorted(delta.facts),
    }
