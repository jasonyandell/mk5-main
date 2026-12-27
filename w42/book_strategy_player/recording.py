"""DecisionRecord serialization — the Writer flush for BookStrategyPlayer.

Two responsibilities, both side-effect-only with respect to play (A4):

  1. `backfill_outcomes` — fill the hand-end outcome fields (trick outcome,
     point margin, per-plan completion status) once the hand resolves. This is
     the single sanctioned post-decision mutation of a record.
  2. `records_to_parquet` / `records_to_table` — flatten records into a columnar
     table for analysis and selector training. Nested fields (snapshots,
     priorities, deltas) are JSON-encoded so the schema stays flat and stable.

Recording can never influence action choice: serialization runs after the hand
is over, off the decision path.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .core import DecisionRecord

# Fields stored as JSON strings in the flat table (nested / non-scalar).
_JSON_FIELDS = frozenset({
    "strategy_versions", "plan_state_snapshot", "strategy_path",
    "legal_actions", "applicable_strategy_names", "active_strategy_names",
    "fresh_strategy_names", "strategy_priorities", "applied_delta_summary",
    "immediate_trick_outcome", "plan_completion_status",
})

# Fields dropped from the columnar table: replay payloads that are not analysis
# columns (kept in-memory / pickled separately if a lossless replay is needed).
_DROP_FIELDS = frozenset({"game_state_snapshot", "game_state_tensor"})


def backfill_outcomes(
    records: Sequence[DecisionRecord],
    *,
    hand_point_margin: float | None = None,
    plan_completion_status: Mapping[str, str] | None = None,
    immediate_trick_outcomes: Mapping[int, dict] | None = None,
) -> None:
    """Fill hand-end outcome fields on a hand's records, in place.

    `hand_point_margin` and `plan_completion_status` apply to every record of
    the hand. `immediate_trick_outcomes` maps `trick_idx -> outcome dict` and is
    applied per record by its `trick_idx`.
    """
    for rec in records:
        if hand_point_margin is not None:
            rec.hand_point_margin = float(hand_point_margin)
        if plan_completion_status is not None:
            rec.plan_completion_status = dict(plan_completion_status)
        if immediate_trick_outcomes is not None:
            outcome = immediate_trick_outcomes.get(rec.trick_idx)
            if outcome is not None:
                rec.immediate_trick_outcome = dict(outcome)


def record_to_row(rec: DecisionRecord) -> dict[str, Any]:
    """Flatten one record to a parquet-friendly row dict."""
    row: dict[str, Any] = {}
    for f in fields(rec):
        if f.name in _DROP_FIELDS:
            continue
        value = getattr(rec, f.name)
        if f.name in _JSON_FIELDS:
            row[f.name] = json.dumps(_jsonable(value), sort_keys=True)
        else:
            row[f.name] = value
    return row


def records_to_table(records: Sequence[DecisionRecord]) -> pa.Table:
    """Build a pyarrow Table from decision records."""
    rows = [record_to_row(r) for r in records]
    return pa.Table.from_pylist(rows)


def records_to_parquet(records: Sequence[DecisionRecord], path: str) -> str:
    """Serialize decision records to a parquet file. Returns the path."""
    table = records_to_table(records)
    pq.write_table(table, path)
    return path


def _jsonable(value: Any) -> Any:
    """Coerce tuples/sets/Counters into JSON-serializable structures."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    return value
