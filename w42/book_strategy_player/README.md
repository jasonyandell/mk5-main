# BookStrategyPlayer (framework)

A plan-shaped player for testing [Texas 42](../../docs/rules.md) book advice. It
plays through a finite library of named multi-step **strategies**, each with the
lifecycle `recognize → commit → execute → retire`. When no strategy controls a
decision it falls back to the strongest fixed one-step baseline, `Lens("ev")`.

The whole decision logic is a pure function with Writer-only recording:

```text
Env + GameState + PlanState → Action + PlanState' + DecisionRecord
```

Design of record: `wiki/entities/book-strategy-player.md` (algebra A1–A9, laws
L1–L10), plus satellites `book-strategy-player-recording.md` and
`book-strategy-player-phase-1-build.md`.

## Identity law

An empty library is exactly the fallback (L1):

```python
BookStrategyPlayer(strategies=[], fallback=Lens("ev"))  # ≡ Lens("ev")
```

Adding strategies *strictly extends* behavior; it never alters the baseline.

## Modules

| file | contents |
|------|----------|
| `core.py` | `Strategy` protocol, `PlanState`/`DeltaPlanState`, `Candidate`, `BookStrategyPlayer.choose_action` (5-phase loop), `Lens` fallback adapter, `DecisionRecord`, contract errors |
| `facts.py` | monoid `FactValue` wrappers (`SetFact`, `CounterFact`, `MaxFact`, …) and `merge_facts` (rejects naked scalars) |
| `recording.py` | `DecisionRecord` → parquet; `backfill_outcomes` at hand-end |
| `strategies/` | concrete book strategies (empty until the laws pass) |

## The decision loop (5 phases)

1. **Retire** completed active plans (`plan_done`).
2. **Recognize** fresh opportunities (`applies_to` → `commit_recognition`); only
   the arbitration winner actually commits.
3. **Arbitrate** — bounded join: highest priority, canonical (lowest) name
   tie-break. No candidate ⇒ fallback.
4. **Apply δ** — commit the winner, then `next_action` returns `(action, δ)`.
5. **Bail or play** — `action is None` ⇒ fallback (plan stays active unless the
   δ retires it); illegal action ⇒ raise (strict) or record+fallback
   (simulation); else play and record.

```python
from w42.book_strategy_player import BookStrategyPlayer, Lens, PlanState

player = BookStrategyPlayer(strategies=[], fallback=Lens("ev"))
action, ps2, record = player.choose_action(gs, PlanState())
```

## Facts (cross-strategy channel)

Strategies are namespace-hermetic (L9): a strategy reads/writes only its own
`active_plans[name]` and the shared `facts`. Facts must be monoid-valued so
accumulation is order-independent across decisions and parallel hands:

```python
from w42.book_strategy_player import SetFact, merge_facts

merge_facts(ps, {"void_suits": SetFact({3})})   # union-merged into ps.facts
merge_facts(ps, {"void_suits": 3})              # raises NakedFactError
```

## Fallback / oracle wiring

`Lens("ev")` is a pure utility-greedy proposal. With an injected
`oracle(gs) → per-action scores` it picks the highest-scoring legal action
(lowest-index tie-break — the Lens v1 convention). With no oracle (framework
self-tests, no forge/GPU) it degrades to the tie-break alone (lowest legal slot).
The head-to-head harness adapts the batched forge `argmax_under_utility` into the
single-state `oracle` shape.

## Scope

This package is the **framework**. Concrete strategies, the L1–L10 property
tests, and the head-to-head measurement harness are separate work.
