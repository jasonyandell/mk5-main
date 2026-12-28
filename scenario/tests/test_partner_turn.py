# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The study of the partner's turn: a partner who answers in the probe, the arms
that differ in the turn alone, and no play where the arms agree."""

import json
from pathlib import Path

import pytest

import scenario.partner_turn as study
from arena.engine import ArenaConfig, run_half
from arena.play import LowestPlay
from arena.responding import ANSWERS, NAMES, TWO_ANSWERS, Answers, RespondingBidder, StyledBidder
from scenario import responding

WHERE = (27, 3, 31)
FIT = Answers({(*WHERE, False): [-3.0, -1.0], (*WHERE, True): [1.0, 2.0], (42, 4, 31, True): [5.0, 5.0]})


@pytest.fixture
def today(tmp_path) -> Path:
    """Answers without a turn, as the files were before."""
    for p, trumps in ((ANSWERS, 3), (TWO_ANSWERS, 2)):
        (tmp_path / p.name).write_text(json.dumps(
            {"situations": [{"ceiling": 27, "trumps": trumps, "raise": 31, "total": [-1.0, 1.0]}]}))
    return tmp_path


def test_the_blind_arm_sums_both_turns(today):
    blind = study.blind(FIT)
    assert blind.total[(*WHERE, False)] == blind.total[(*WHERE, True)] == [-2.0, 1.0]
    assert blind.total[(42, 4, 31, False)] == [5.0, 5.0]
    assert study.flipped(study.flipped(FIT)).total == FIT.total
    assert study.before(today).total == {(27, n, 31, s): [-1.0, 1.0] for n in (2, 3) for s in (False, True)}


def test_the_fit_reads_what_the_probe_wrote(tmp_path, monkeypatch):
    monkeypatch.setattr(responding, "cheap", LowestPlay)
    partner = Answers.load() | Answers.load(TWO_ANSWERS)
    responding.probe(3, 60, tmp_path / "p.json", partner)
    rows = json.loads((tmp_path / "p.json").read_text())["rows"]
    # The first two to bid have a partner still to come, and nobody answers before an opening.
    assert rows and all(spoken == (place >= 2) and place >= 1 for _, _, _, _, spoken, place, *_ in rows)
    responding.fit([str(tmp_path / "p.json")], tmp_path / "fit.json")
    fitted = Answers.load(tmp_path / "fit.json").total
    assert sum(sum(t) for t in fitted.values()) == sum(up - down for *_, up, down in rows)
    assert {tuple(r[1:5]) for r in rows} == set(fitted)


def test_the_partner_in_the_probe_answers():
    """After a raise his partner may go over the other side again; a plain partner and one who never
    raises end some auctions differently."""
    never, always = Answers({}), Answers({w: [1.0] * 2 for w in Answers.load().total})
    ends = [[d.auction(responding.Answering(a, responding.Told(d.styles))) for d in responding.dealt(1, 200, False, None)]
            for a in (never, always)]
    assert ends[0] != ends[1]
    for a, d in zip(ends[0], responding.dealt(1, 200, False, None)):
        if a is not None:
            order = [(d.shaker + 1 + k) % 4 for k in range(4)]
            holder = None
            for s in order:
                assert not (a.bids[s] and holder is not None and holder % 2 != s % 2 == d.side)
                holder = s if a.bids[s] else holder


def test_a_belief_told():
    told = responding.Told(["sound", "loose", "sound", "loose"])
    assert told.believes(None, 1) == [float(n == "loose") for n in NAMES]
    assert responding.Told(["sound"] * 4, flat=True).believes(None, 1) == [0.5, 0.5]


def test_worth_keeps_a_row_where_an_arm_differs(tmp_path, today, monkeypatch):
    monkeypatch.setattr(study, "cheap", LowestPlay)
    monkeypatch.setattr(study, "arms", lambda _: {"turn": FIT, "blind": study.blind(FIT), "today": study.before(today)})
    study.worth(today, 7, 300, tmp_path / "runs" / "w.json")
    run = json.loads((tmp_path / "runs" / "w.json").read_text())
    assert run["rows"] and all(set(r["marks"]) == set(study.ARMS) for r in run["rows"])
    for r in run["rows"]:
        if r["place"] is not None and r["belief"] == "flat":     # turn raises once he has bid; blind never, or at any turn
            assert r["turn raises"] == (r["place"] >= 2)
    out = study.read(tmp_path / "runs")
    x = [r["marks"]["turn"] - r["marks"]["blind"] for r in run["rows"] if r["belief"] == "known"]
    assert out["deals, known"]["turn - blind"]["mean"] == pytest.approx(1000 * sum(x) / 300, abs=1e-3)


def test_the_auctions_find_every_game_that_differs(tmp_path, today, monkeypatch):
    by = {"turn": FIT, "blind": study.blind(FIT), "today": study.before(today)}
    monkeypatch.setattr(study, "cheap", LowestPlay)
    monkeypatch.setattr(study, "arms", lambda _: by)
    study.games(today, 5, 24, tmp_path / "g.json")
    kept = {r["game"]: r["marks"] for r in json.loads((tmp_path / "g.json").read_text())["rows"]}
    for g in range(24):
        a_team = g % 2
        ended = {arm: run_half(a_team=a_team, cfg=ArenaConfig(base_seed=5), only=[g], play_a=LowestPlay(), play_b=LowestPlay(),
                               bid_a=StyledBidder(fixed=True), bid_b=RespondingBidder("learned", a, two=True))[0]
                 for arm, a in by.items() if arm in study.SEATED}
        marks = {arm: r.b_marks - r.a_marks for arm, r in ended.items()}
        assert kept[g] == marks if g in kept else len(set(marks.values())) == 1
    assert 0 < len(kept) < 24
