#!/usr/bin/env python3
"""Format fair-table messages for the referee or broker."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any


def _json_obj(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("value must be a JSON object")
    return value


def _emit(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    message = {
        "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "to": args.to,
        "seat": args.seat,
        "turn": args.turn,
        **payload,
    }
    message = {k: v for k, v in message.items() if v not in (None, "")}
    text = json.dumps(message, indent=2, sort_keys=True)
    if args.outbox:
        args.outbox.parent.mkdir(parents=True, exist_ok=True)
        with args.outbox.open("a", encoding="utf-8") as f:
            f.write(json.dumps(message, sort_keys=True) + "\n")
    print(text)


def cmd_tool(args: argparse.Namespace) -> None:
    _emit(args, {"kind": "tool_request", "tool": args.name, "args": args.args})


def cmd_eq(args: argparse.Namespace) -> None:
    payload = {"play": args.play, "n_samples": args.samples}
    if args.enumerate is not None:
        payload["enumerate"] = args.enumerate
    _emit(args, {"kind": "tool_request", "tool": "eq_outcome_distribution", "args": payload})


def cmd_mind(args: argparse.Namespace) -> None:
    payload = {
        "play": args.play,
        "n_samples_per_probe": args.samples,
        "top_k": args.top_k,
    }
    _emit(args, {"kind": "tool_request", "tool": "what_would_change_my_mind", "args": payload})


def _ids(raw: str) -> list[str]:
    out: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(part)
    if not out:
        raise argparse.ArgumentTypeError("provide at least one domino id or label")
    return out


def cmd_labels(args: argparse.Namespace) -> None:
    _emit(args, {"kind": "tool_request", "tool": "domino_labels", "args": {"domino_ids": args.ids}})


def cmd_move(args: argparse.Namespace) -> None:
    _emit(
        args,
        {
            "kind": "commit_move",
            "domino_id": args.domino,
            "reason": args.reason,
            "confidence": args.confidence,
        },
    )


def cmd_propose_tool(args: argparse.Namespace) -> None:
    _emit(
        args,
        {
            "kind": "tool_proposal",
            "tool": args.name,
            "why": args.why,
            "inputs": args.inputs,
            "output": args.output,
        },
    )


def cmd_note(args: argparse.Namespace) -> None:
    _emit(args, {"kind": "seat_note", "scope": args.scope, "text": args.text})


def cmd_talk(args: argparse.Namespace) -> None:
    _emit(
        args,
        {
            "kind": "table_talk",
            "scope": "table",
            "visibility": "public_only",
            "trigger": args.trigger,
            "public_basis": args.public_basis,
            "text": args.text,
        },
    )


def cmd_thought(args: argparse.Namespace) -> None:
    _emit(
        args,
        {
            "kind": "private_thought",
            "scope": "private",
            "visibility": "seat_private",
            "basis": args.basis,
            "text": args.text,
        },
    )


def add_common_args(parser: argparse.ArgumentParser, *, root: bool = False) -> None:
    default = None if root else argparse.SUPPRESS
    parser.add_argument("--seat", default=default, help="Seat label, e.g. P1")
    parser.add_argument("--turn", default=default, help="Optional hand/trick/turn label")
    parser.add_argument("--to", default="referee" if root else argparse.SUPPRESS, help="Message destination")
    parser.add_argument("--outbox", type=Path, default=default, help="Optional JSONL outbox path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, root=True)
    sub = parser.add_subparsers(dest="cmd", required=True)

    tool = sub.add_parser("tool", help="Format a broker tool request")
    add_common_args(tool)
    tool.add_argument("--name", required=True)
    tool.add_argument("--args", type=_json_obj, default={})
    tool.set_defaults(func=cmd_tool)

    eq = sub.add_parser("eq", help="Request eq_outcome_distribution for a legal play")
    add_common_args(eq)
    eq.add_argument("--play", required=True, help="Burl domino id or label, e.g. 25 or 6-4")
    eq.add_argument("--samples", type=int, default=10)
    eq.add_argument("--enumerate", choices=["auto", "true", "false"])
    eq.set_defaults(func=cmd_eq)

    mind = sub.add_parser("mind", help="Request what_would_change_my_mind for a legal play")
    add_common_args(mind)
    mind.add_argument("--play", required=True, help="Burl domino id or label, e.g. 25 or 6-4")
    mind.add_argument("--samples", type=int, default=5, help="Samples per conditional probe")
    mind.add_argument("--top-k", type=int, default=5, help="Number of assumptions to return")
    mind.set_defaults(func=cmd_mind)

    labels = sub.add_parser("labels", help="Request pip labels for domino ids")
    add_common_args(labels)
    labels.add_argument("--ids", type=_ids, required=True, help="Comma-separated domino IDs, e.g. 14,19")
    labels.set_defaults(func=cmd_labels)

    move = sub.add_parser("move", help="Format a move commit")
    add_common_args(move)
    move.add_argument("--domino", required=True, help="Domino label or Burl id, e.g. 5-5 or 20")
    move.add_argument("--reason", default="")
    move.add_argument("--confidence", choices=["low", "medium", "high"], default="medium")
    move.set_defaults(func=cmd_move)

    propose = sub.add_parser("propose-tool", help="Format a small tool or wrapper proposal")
    add_common_args(propose)
    propose.add_argument("--name", required=True)
    propose.add_argument("--why", required=True)
    propose.add_argument("--inputs", default="")
    propose.add_argument("--output", default="")
    propose.set_defaults(func=cmd_propose_tool)

    note = sub.add_parser("note", help="Format a private/referee/table note")
    add_common_args(note)
    note.add_argument("--scope", choices=["private", "referee", "table"], default="referee")
    note.add_argument("--text", required=True)
    note.set_defaults(func=cmd_note)

    talk = sub.add_parser("talk", help="Format fair public table talk")
    add_common_args(talk)
    talk.add_argument("--trigger", required=True)
    talk.add_argument("--public-basis", required=True)
    talk.add_argument("--text", required=True)
    talk.set_defaults(func=cmd_talk)

    thought = sub.add_parser("thought", help="Format a seat-private thought")
    add_common_args(thought)
    thought.add_argument("--basis", required=True)
    thought.add_argument("--text", required=True)
    thought.set_defaults(func=cmd_thought)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.seat:
        raise SystemExit("--seat is required")
    args.func(args)


if __name__ == "__main__":
    main()
