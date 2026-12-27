"""BookStrategyPlayer — a plan-shaped player framework for testing book advice.

Plays through a finite library of named multi-step strategies, falling back to a
pure one-step baseline (`Lens("ev")`) when no strategy controls a decision. The
decision logic is a pure function with Writer-only recording:

    Env + GameState + PlanState -> Action + PlanState' + DecisionRecord

See `wiki/entities/book-strategy-player.md` for the algebra (A1-A9) and laws
(L1-L10). This package is the framework only — concrete strategies live in
`w42/book_strategy_player/strategies/`, tests and head-to-head harness elsewhere.
"""
from __future__ import annotations

from .core import (
    Action,
    BookStrategyPlayer,
    Candidate,
    DecisionRecord,
    DeltaPlanState,
    DuplicateStrategyNameError,
    Fallback,
    FRAMEWORK_VERSION,
    IllegalFallbackActionError,
    IllegalStrategyActionError,
    InvalidPriorityError,
    Lens,
    NamespaceViolationError,
    PlanState,
    SCHEMA_VERSION,
    Strategy,
)
from .facts import (
    BoolAndFact,
    BoolOrFact,
    CounterFact,
    FactConflictError,
    FactValue,
    MaxFact,
    MinFact,
    NakedFactError,
    SetFact,
    UniqueFact,
    merge_facts,
)

__all__ = [
    "Action",
    "BookStrategyPlayer",
    "Candidate",
    "DecisionRecord",
    "DeltaPlanState",
    "Fallback",
    "Lens",
    "PlanState",
    "Strategy",
    "FRAMEWORK_VERSION",
    "SCHEMA_VERSION",
    # errors
    "DuplicateStrategyNameError",
    "IllegalFallbackActionError",
    "IllegalStrategyActionError",
    "InvalidPriorityError",
    "NamespaceViolationError",
    "FactConflictError",
    "NakedFactError",
    # facts
    "FactValue",
    "SetFact",
    "CounterFact",
    "MaxFact",
    "MinFact",
    "BoolOrFact",
    "BoolAndFact",
    "UniqueFact",
    "merge_facts",
]
