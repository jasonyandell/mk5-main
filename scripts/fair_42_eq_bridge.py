#!/usr/bin/env python3
"""Bridge fair-table JSON payloads to Burl's E[Q] outcome tool.

The TypeScript referee owns visibility. This helper only receives a sanitized
duck-typed state with the acting seat's real hand, public play history, and
opponent hand sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from burl.tools.eq_distribution import eq_outcome_distribution
from burl.tools.meta_tools import what_would_change_my_mind


@dataclass(frozen=True)
class FairTableState:
    hands: tuple[tuple[int, ...], ...]
    played: frozenset[int]
    play_history: tuple[tuple[int, int], ...]
    current_trick: tuple[int, ...]
    leader: int
    decl_id: int
    bidder: int


def _outcome_to_dict(od: Any) -> dict[str, Any]:
    return {
        "play": int(od.play),
        "mean": round(float(od.mean), 3),
        "stdev": round(float(od.stdev), 3),
        "p_make_bid30": round(float(od.p_make), 4),
        "n_samples": int(od.n_samples),
        "min_q": round(float(od.min_q), 1),
        "max_q": round(float(od.max_q), 1),
        "percentiles": {str(k): round(float(v), 1) for k, v in od.percentiles.items()},
        "is_offense": bool(od.is_offense),
        "pdf_bins": [round(float(x), 6) for x in od.pdf_bins.tolist()],
        "distribution_shape": str(od.distribution_shape),
        "modes": [
            {"center": round(float(m["center"]), 2), "mass": round(float(m["mass"]), 4)}
            for m in od.modes
        ],
        "gap_between_modes": round(float(od.gap_between_modes), 2),
        "suggested_counterfactuals": list(od.suggested_counterfactuals),
        "spike_drivers": list(od.spike_drivers),
        "sampling_mode": str(od.sampling_mode),
    }


def _state_from_payload(raw: dict[str, Any]) -> FairTableState:
    state = raw["state"]
    hands = tuple(tuple(int(d) for d in hand) for hand in state["hands"])
    return FairTableState(
        hands=hands,
        played=frozenset(int(d) for d in state["played"]),
        play_history=tuple((int(p), int(d)) for p, d in state["play_history"]),
        current_trick=tuple(int(d) for d in state["current_trick"]),
        leader=int(state["leader"]),
        decl_id=int(state["decl_id"]),
        bidder=int(state["bidder"]),
    )


def main() -> None:
    raw = json.load(sys.stdin)
    state = _state_from_payload(raw)
    if raw.get("tool") == "what_would_change_my_mind":
        result = what_would_change_my_mind(
            state,
            play=int(raw["play"]),
            n_samples_per_probe=int(raw.get("n_samples_per_probe", raw.get("samples", 5))),
            top_k=int(raw.get("top_k", raw.get("topK", 5))),
            device=raw.get("device"),
        )
        print(json.dumps(result, sort_keys=True))
        return

    od = eq_outcome_distribution(
        state,
        play=int(raw["play"]),
        n_samples=int(raw.get("n_samples", 10)),
        enumerate=raw.get("enumerate", "auto"),
        suggest_counterfactuals=bool(raw.get("suggest_counterfactuals", False)),
        include_spike_drivers=bool(raw.get("include_spike_drivers", False)),
    )
    print(json.dumps(_outcome_to_dict(od), sort_keys=True))


if __name__ == "__main__":
    main()
