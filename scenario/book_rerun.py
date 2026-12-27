# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Re-runs of the Book desk's registered studies on the current book stack (#245).

The studies were played before two changes to the bidder's rules in
`silas/examples/book/`: an off's guard is its double or the top tile left in
its suit (`bidders-plan`, 44f9a7f1), and the bidder wins the trump trick whose
loss sets him (`helper-stretch`, d8298129). A re-run plays a study's own arms at
its own seeds and sizes, so every game pair has its published twin on the same
deals. Nothing about a study is re-chosen: its module holds the registration
and its `summarize` the registered contrasts.

REGISTRATION (committed before any re-run batch).

*The control.* An arm whose team A is not a `BookPlay` holds no changed rule.
Each such batch re-run must reproduce its published `games.jsonl` byte for
byte. One that does not means something other than the book moved, and then no
change below is read as the rules'. A study re-runs its book arms at every
seed and its other arms at every seed (`--controls all`) or at its first few;
where a control was not re-run, its published games stand in for it.

*The read.* For every book arm, change = new - published in marks a game (in
share of games won for an arm to 250 points), per game pair, with
`scenario.small_n`'s bootstrap; and the share of game pairs whose games differ
at all. Then the study's registered contrasts, published beside new.

*Predictions.* Both repairs are the bidder's own play.
- `no_plan` K0 (rules over the lowest tile): change > 0, and D0 = K0 - L0
  rises with it. Here no planner stands behind the rules, so a repaired rule
  has the most to give.
- Arms where Zeb picks inside the rule's set (F16, and the B and C/R arms of
  the later studies): change >= 0 and small; it may be a null.
- No study's registered reading changes sign.

    python -u -m scenario.book_rerun queue --study no_plan --root DIR [--controls all|N]
    python -u -m scenario.book_rerun compare --study no_plan --old RUNS --new DIR --out FILE.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from scenario import book_batches
from scenario.small_n import _games, _meta, contrast, diff, pairs


def is_book(study, arm: str) -> bool:
    """Whether team A of `arm` plays by the book's rules."""
    from arena.book_play import BookPlay

    return isinstance(study.seats(arm)[1], BookPlay)


def jobs(study, controls: int | None) -> list[tuple[str, int]]:
    """The study's registered batches: every book arm's, and the other arms'
    first `controls` seeds (None: all)."""
    book = {a: is_book(study, a) for a in study.ARMS}
    seen: dict[str, int] = {}
    out = []
    for arm, seed in study.jobs():
        seen[arm] = seen.get(arm, 0) + 1
        if book[arm] or controls is None or seen[arm] <= controls:
            out.append((arm, seed))
    return out


def compare(study, old: Path, new: Path) -> dict:
    """The controls' byte check, each book arm's change, and the registered
    contrasts published and new."""
    want = [f"{a}-s{s}" for a, s in study.jobs()]
    ran = [b for b in want if (new / b / "games.jsonl").exists()]
    book = {a: is_book(study, a) for a in study.ARMS}
    controls = [b for b in ran if not book[b.split("-s")[0]]]
    moved = [b for b in controls if (new / b / "games.jsonl").read_bytes() != (old / b / "games.jsonl").read_bytes()]
    change = {}
    for arm in (a for a in study.ARMS if book[a]):
        batches = [b for b in ran if b.split("-s")[0] == arm]
        key = "won" if arm.startswith("P") else "marks"
        runs = {"old": [str(old / b) for b in batches], "new": [str(new / b) for b in batches]}
        games = {side: {(_meta(r)["seed"], g["game"], g["a_team"]): g for r in rs for g in _games(r)}
                 for side, rs in runs.items()}
        differ = {k[:2] for k, g in games["new"].items() if g != games["old"][k]}
        change[arm] = {"batches": len(batches), "unit": "share of games won" if key == "won" else "marks/game",
                       **contrast({side: pairs(rs, key) for side, rs in runs.items()}, diff("new", "old")),
                       "pairs_that_differ": len(differ)}
    now = [str((new if b in ran else old) / b) for b in want]
    return {"batches_missing": [f"{a}-s{s}" for a, s in jobs(study, 0) if f"{a}-s{s}" not in ran],
            "controls": {"rerun": len(controls), "byte_identical": len(controls) - len(moved), "moved": moved},
            "change": change,
            "registered": {"published": study.summarize([str(old / b) for b in want])["registered"],
                           "new": study.summarize(now)["registered"]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue")
    q.add_argument("--root", required=True)
    q.add_argument("--controls", default="4", help="seeds of each arm without the book to re-run, or `all`")
    q.add_argument("--workers", type=int, default=os.cpu_count())
    c = sub.add_parser("compare")
    c.add_argument("--old", required=True)
    c.add_argument("--new", required=True)
    c.add_argument("--out", required=True)
    for p in (q, c):
        p.add_argument("--study", required=True, help="a module of `scenario`, such as no_plan")
    a = ap.parse_args()
    module = f"scenario.{a.study}"
    study = importlib.import_module(module)
    if a.cmd == "queue":
        Path(a.root).mkdir(parents=True, exist_ok=True)
        todo = jobs(study, None if a.controls == "all" else int(a.controls))
        book_batches.queue(module, a.root, todo, a.workers, study.GAMES)
    else:
        r = compare(study, Path(a.old), Path(a.new))
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
