#!/usr/bin/env python3
"""Build a restart-friendly fair-table seat packet."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


def _csv(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _recent_friction(path: Path, limit: int) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seat", required=True)
    parser.add_argument("--partner", required=True)
    parser.add_argument("--team-role", choices=["offense", "defense", "unknown"], required=True)
    parser.add_argument("--trump", required=True)
    parser.add_argument("--bid", required=True)
    parser.add_argument("--hand", default="", help="Comma-separated domino IDs or labels")
    parser.add_argument("--legal", default="", help="Comma-separated legal domino IDs or labels")
    parser.add_argument("--public", default="", help="Public table state summary")
    parser.add_argument("--goal", default="Play one coherent hand to completion; log friction.")
    parser.add_argument("--friction-log", type=Path, default=Path("scratch/42-table/friction.jsonl"))
    parser.add_argument("--friction-limit", type=int, default=5)
    parser.add_argument("--out", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    packet = {
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "kind": "fair_42_start_packet",
        "seat": args.seat,
        "partner": args.partner,
        "team_role": args.team_role,
        "trump": args.trump,
        "bid": args.bid,
        "hand": _csv(args.hand),
        "legal_actions": _csv(args.legal),
        "public_state": args.public,
        "goal": args.goal,
        "champagne_gate": "one coherent 7-trick hand played to completion with fair visibility",
        "read_first": [
            ".agents/skills/forty-two-table-player/SKILL.md",
            "wiki/playbooks/fair-42-agent-table.md",
            "recent friction rows",
        ],
        "recent_friction": _recent_friction(args.friction_log, args.friction_limit),
    }
    text = json.dumps(packet, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
