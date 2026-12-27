# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""scenario.book_rerun: which batches a re-run plays, and what its comparison reports."""
import json
from types import SimpleNamespace

from scenario import book_rerun, no_plan


def _write(root, arm, seed, a_marks):
    d = root / f"{arm}-s{seed}"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"arm": arm, "seed": seed}))
    rows = [{"game": g, "a_team": t, "a_marks": m, "b_marks": 5, "a_won": m > 5}
            for (g, t), m in a_marks.items()]
    (d / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_book_arms_run_whole_and_controls_only_as_asked():
    book = [j for j in no_plan.jobs() if j[0] in ("K0", "F16", "PK0")]
    assert sorted(book_rerun.jobs(no_plan, 0)) == sorted(book)
    assert book_rerun.jobs(no_plan, None) == no_plan.jobs()
    extra = set(book_rerun.jobs(no_plan, 1)) - set(book)
    assert extra == {("L0", 2101), ("A0", 2101), ("Z16", 2101), ("PL0", 2201)}


def test_compare_pairs_by_deal_and_names_a_moved_control(tmp_path, monkeypatch):
    monkeypatch.setattr(book_rerun, "is_book", lambda study, arm: arm == "K")
    study = SimpleNamespace(ARMS=("K", "L"), jobs=lambda: [("K", 1), ("L", 1), ("K", 2), ("L", 2)],
                            summarize=lambda runs: {"registered": sorted(runs)})
    old, new = tmp_path / "old", tmp_path / "new"
    base = {(0, 0): 3, (0, 1): 5, (1, 0): 2, (1, 1): 6}
    for arm, seed in study.jobs():
        _write(old, arm, seed, base)
    _write(new, "K", 1, {**base, (0, 1): 7})        # one game of pair 0 gains two marks
    _write(new, "L", 1, base)
    _write(new, "L", 2, {**base, (0, 0): 4})
    r = book_rerun.compare(study, old, new)
    assert r["controls"] == {"rerun": 2, "byte_identical": 1, "moved": ["L-s2"]}
    assert r["batches_missing"] == ["K-s2"]
    k = r["change"]["K"]
    assert (k["game_pairs"], k["mean"], k["pairs_that_differ"]) == (2, 0.5, 1)
    assert str(old / "K-s2") in r["registered"]["new"] and str(new / "K-s1") in r["registered"]["new"]
