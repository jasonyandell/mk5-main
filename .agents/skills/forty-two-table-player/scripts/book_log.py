#!/usr/bin/env python3
"""Read and append fair-table per-seat book-thought logs."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any


DEFAULT_DIR = Path(os.environ.get("FORTY_TWO_BOOK_LOG_DIR", "scratch/42-table/book-thoughts"))


def _seat_path(root: Path, seat: str) -> Path:
    return root / f"{seat.lower()}.jsonl"


def _split_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _json_obj(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("context must be a JSON object")
    return parsed


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"kind": "parse_error", "raw": line})
    return rows


def _write(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def cmd_add(args: argparse.Namespace) -> None:
    path = _seat_path(args.dir, args.seat)
    row = {
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "seat": args.seat,
        "turn": args.turn,
        "trigger": args.trigger,
        "sources": _split_csv(args.sources),
        "book_claims": _split_csv(args.claims),
        "context": _json_obj(args.context),
        "recommendation": args.recommendation,
        "reasoning": args.reasoning,
        "confidence": args.confidence,
        "public_safe_summary": args.public_safe_summary,
        "private_notes": args.private_notes,
        "friction": args.friction,
    }
    row = {k: v for k, v in row.items() if v not in (None, "", [], {})}
    _write(path, row)
    print(json.dumps({"path": str(path), "entry": row}, indent=2, sort_keys=True))


def cmd_recent(args: argparse.Namespace) -> None:
    seats = [args.seat] if args.seat else ["P0", "P1", "P2", "P3"]
    payload: dict[str, list[dict[str, Any]]] = {}
    for seat in seats:
        payload[seat] = _load(_seat_path(args.dir, seat))[-args.limit :]
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    for seat, rows in payload.items():
        print(f"{seat}:")
        if not rows:
            print("  no book thoughts logged")
            continue
        for row in rows:
            rec = row.get("recommendation", "")
            claims = ", ".join(row.get("book_claims", []))
            print(f"  - {row.get('ts', '?')} {row.get('turn', '?')}: {rec}")
            if claims:
                print(f"    claims: {claims}")


def cmd_summary(args: argparse.Namespace) -> None:
    seats = ["P0", "P1", "P2", "P3"]
    by_seat: dict[str, int] = {}
    by_claim: collections.Counter[str] = collections.Counter()
    for seat in seats:
        rows = _load(_seat_path(args.dir, seat))
        by_seat[seat] = len(rows)
        for row in rows:
            by_claim.update(map(str, row.get("book_claims", [])))
    print(json.dumps({
        "dir": str(args.dir),
        "by_seat": by_seat,
        "top_claims": dict(by_claim.most_common(args.limit)),
    }, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    sub = parser.add_subparsers(dest="cmd", required=True)

    add = sub.add_parser("add", help="Append one book-thought entry")
    add.add_argument("--seat", required=True)
    add.add_argument("--turn", required=True, help="Hand/trick/call label, e.g. H1T1-lead")
    add.add_argument("--trigger", required=True, help="Why this entry was written")
    add.add_argument("--sources", default="", help="Comma-separated wiki/book source pages")
    add.add_argument("--claims", default="", help="Comma-separated book concepts or claim labels")
    add.add_argument("--context", default="", help="Optional JSON object with public/seat-private context")
    add.add_argument("--recommendation", required=True)
    add.add_argument("--reasoning", required=True)
    add.add_argument("--confidence", choices=["low", "medium", "high"], default="medium")
    add.add_argument("--public-safe-summary", default="")
    add.add_argument("--private-notes", default="")
    add.add_argument("--friction", default="")
    add.set_defaults(func=cmd_add)

    recent = sub.add_parser("recent", help="Print recent book thoughts")
    recent.add_argument("--seat")
    recent.add_argument("--limit", type=int, default=5)
    recent.add_argument("--json", action="store_true")
    recent.set_defaults(func=cmd_recent)

    summary = sub.add_parser("summary", help="Summarize book-thought logs")
    summary.add_argument("--limit", type=int, default=12)
    summary.set_defaults(func=cmd_summary)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
