"""Monoid-valued facts for BookStrategyPlayer (algebra A7, laws L7/L8).

Shared cross-strategy `facts` are the only legal channel for inter-strategy
communication (L9 namespace hermeticity routes everything else through private
plan state). For fact accumulation to be order-independent across decisions and
across parallel hands, every fact value must live in a *commutative monoid*:

    merge(merge(a, b), c) == merge(a, merge(b, c))     # L7 associative
    merge(a, b)          == merge(b, a)                # L8 commutative

The type system enforces this. `merge_facts` rejects naked scalars: a fact must
be wrapped in one of the `FactValue` subclasses below, each of which carries a
declared, lawful `merge`. Wrapping is the contract that makes "facts are a
monoid" a checkable property rather than a hopeful comment.

Wrapper menu (from the [[book-strategy-player]] algebra):

    SetFact(frozenset(...))      # union
    CounterFact(Counter(...))    # addition
    MaxFact(value)               # max
    MinFact(value)               # min
    BoolOrFact(value)            # or
    BoolAndFact(value)           # and
    UniqueFact(value)            # equal values only, else FactConflictError

Use `UniqueFact` only when disagreement is a contract violation. If several
values can be true at once, use `SetFact`. Scalar facts that need a canonical
tie-break (timestamp/priority) must encode that order in the wrapper, never rely
on merge order.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


class FactConflictError(ValueError):
    """Two `UniqueFact` values disagreed during merge (L8 conflict branch)."""


class NakedFactError(TypeError):
    """A fact value was not wrapped in a `FactValue` monoid (A7 violation)."""


class FactValue:
    """Base class for monoid-valued facts.

    Subclasses must implement `merge` as a commutative, associative binary
    operation on values of the same concrete type.
    """

    def merge(self, other: "FactValue") -> "FactValue":  # pragma: no cover - abstract
        raise NotImplementedError

    def _require_same_type(self, other: "FactValue") -> None:
        if type(self) is not type(other):
            raise FactConflictError(
                f"cannot merge {type(self).__name__} with {type(other).__name__}"
            )


@dataclass(frozen=True)
class SetFact(FactValue):
    """Union monoid over a frozenset. identity = empty set."""

    value: frozenset

    def __init__(self, value: Iterable = ()):
        object.__setattr__(self, "value", frozenset(value))

    def merge(self, other: "FactValue") -> "SetFact":
        self._require_same_type(other)
        assert isinstance(other, SetFact)
        return SetFact(self.value | other.value)


@dataclass(frozen=True)
class CounterFact(FactValue):
    """Addition monoid over a Counter. identity = empty counter."""

    value: Counter

    def __init__(self, value: Mapping | Iterable | None = None):
        object.__setattr__(self, "value", Counter(value) if value is not None else Counter())

    def merge(self, other: "FactValue") -> "CounterFact":
        self._require_same_type(other)
        assert isinstance(other, CounterFact)
        return CounterFact(self.value + other.value)


@dataclass(frozen=True)
class MaxFact(FactValue):
    """Max monoid over a totally ordered value."""

    value: Any

    def merge(self, other: "FactValue") -> "MaxFact":
        self._require_same_type(other)
        assert isinstance(other, MaxFact)
        return MaxFact(self.value if self.value >= other.value else other.value)


@dataclass(frozen=True)
class MinFact(FactValue):
    """Min monoid over a totally ordered value."""

    value: Any

    def merge(self, other: "FactValue") -> "MinFact":
        self._require_same_type(other)
        assert isinstance(other, MinFact)
        return MinFact(self.value if self.value <= other.value else other.value)


@dataclass(frozen=True)
class BoolOrFact(FactValue):
    """Disjunction monoid. identity = False."""

    value: bool

    def merge(self, other: "FactValue") -> "BoolOrFact":
        self._require_same_type(other)
        assert isinstance(other, BoolOrFact)
        return BoolOrFact(bool(self.value or other.value))


@dataclass(frozen=True)
class BoolAndFact(FactValue):
    """Conjunction monoid. identity = True."""

    value: bool

    def merge(self, other: "FactValue") -> "BoolAndFact":
        self._require_same_type(other)
        assert isinstance(other, BoolAndFact)
        return BoolAndFact(bool(self.value and other.value))


@dataclass(frozen=True)
class UniqueFact(FactValue):
    """Idempotent monoid over a single value; disagreement is a contract error.

    Use only when two strategies publishing different values for the same fact
    key is a bug. Equal values merge to themselves (idempotent); unequal values
    raise `FactConflictError`.
    """

    value: Any

    def merge(self, other: "FactValue") -> "UniqueFact":
        self._require_same_type(other)
        assert isinstance(other, UniqueFact)
        if self.value != other.value:
            raise FactConflictError(
                f"UniqueFact disagreement: {self.value!r} != {other.value!r}"
            )
        return self


def merge_facts(
    base: Any,
    delta_facts: Mapping[str, FactValue] | None,
) -> dict[str, FactValue]:
    """Pointwise-merge `delta_facts` into the facts of `base`.

    `base` may be a `PlanState` (anything exposing a `.facts` mapping) or a raw
    facts mapping. Returns a fresh `dict[str, FactValue]`; never mutates inputs.

    Every value on both sides must be a `FactValue` — naked scalars raise
    `NakedFactError` (A7: facts must be monoid-valued). Keys present on both
    sides merge via the value's lawful `merge`; keys on one side carry through.
    """
    existing: Mapping = getattr(base, "facts", base) or {}
    delta_facts = delta_facts or {}

    merged: dict[str, FactValue] = {}
    for key, value in existing.items():
        _check_wrapped(key, value)
        merged[key] = value

    for key, value in delta_facts.items():
        _check_wrapped(key, value)
        if key in merged:
            merged[key] = merged[key].merge(value)
        else:
            merged[key] = value

    return merged


def _check_wrapped(key: str, value: Any) -> None:
    if not isinstance(value, FactValue):
        raise NakedFactError(
            f"fact {key!r} is a naked {type(value).__name__}; wrap it in a "
            f"FactValue monoid (SetFact/CounterFact/MaxFact/...)"
        )
