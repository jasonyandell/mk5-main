# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The raiser's study skips the games it can prove identical: the proof is
checked here against whole games, with a cheap player in Zeb's place."""

import json

import numpy as np

import arena.responding
from arena.engine import ArenaConfig, run_half
from arena.hand_metrics import MenuEval, best_trump
from arena.play import LowestPlay
from arena.responding import RespondingBidder, StyledBidder, held_style, suit
from forge.oracle.rng import deal_from_seed
from scenario import responding, two_trump_raiser as study

SEED = 5


def test_the_hands_he_may_raise_on():
    fits = study.fitting()
    assert len(fits) == 556
    tiles = study.deal(1234)
    assert [sorted(tiles[7 * s:7 * s + 7]) for s in range(4)] == deal_from_seed(1234)


class NoSuit:
    """Every hand without a suit of three."""

    def __contains__(self, hand):
        return suit(hand) is None


def test_the_auctions_find_every_game_that_differs(monkeypatch):
    """He raises on any hand without a suit of three here, so a few games are enough to check."""
    def wide(hand):
        return MenuEval(best_trump(hand).trump, 31) if suit(hand) is None else None

    monkeypatch.setattr(arena.responding, "two_trumps", wide)
    monkeypatch.setattr(study, "two_trumps", wide)
    fits = NoSuit()
    checked = {True: 0, False: 0}
    for game in range(160):
        a_team = game % 2
        styles = {held_style((SEED, game, a_team), s) for s in (a_team, a_team + 2)}
        if len(styles) == 2:
            continue
        style, = styles
        last = study.last_chance(SEED, game, a_team, style, fits)
        first = study.raises(SEED, game, a_team, bidder(True), last) if last >= 0 else None
        two, none = (run_half(a_team=a_team, cfg=ArenaConfig(base_seed=SEED), only=[game], bid_a=StyledBidder(True),
                              bid_b=bidder(t), play_a=LowestPlay(), play_b=LowestPlay())[0] for t in (True, False))
        differ = next((k for k, (g, h) in enumerate(zip(two.hands, none.hands)) if g.bids != h.bids), None)
        reached = first is not None and first["hand"] < len(none.hands)
        assert differ == (first["hand"] if reached else None)
        assert reached or two == none
        checked[reached] += 1
    assert min(checked.values()) > 5


class Everything(study.Answers):
    """The fitted answers, and always a raise on two trumps."""

    def raises(self, where, pi):
        return where[1] == 2 or super().raises(where, pi)


def bidder(two: bool) -> RespondingBidder:
    return RespondingBidder("learned", Everything(study.Answers.load().total), two=two)


def test_the_zeros_stay_in_the_mean():
    v = study.per_thousand(np.array([2.0, -1.0, 2.0]), 6000, np.random.default_rng(0))
    assert v[0] == 0.5 and v[1:].std() > 0
    assert study.shown(study.per_thousand(np.array([]), 6000, np.random.default_rng(0))) == {"mean": 0.0, "ci95": [0.0, 0.0]}


def test_the_probe_deals_him_two_trumps(tmp_path, monkeypatch):
    monkeypatch.setattr(responding, "cheap", LowestPlay)
    responding.probe(3, 40, tmp_path / "p.json", RespondingBidder("flat", two=True).answers, two=True)
    rows = json.loads((tmp_path / "p.json").read_text())["rows"]
    assert rows and all(trumps == 2 and least == 31 for _, _, trumps, least, *_ in rows)


def test_a_raise_is_read_on_its_own_hand_and_by_his_partners_turn():
    def row(seat, dealer, two, none):
        return {"raise": {"hand": 0, "seat": seat}, "two": {"hands": [two | {"dealer": dealer}]},
                "none": {"hands": [none | {"dealer": dealer}]}}

    his, theirs = {"bidder": 1, "made": True}, {"bidder": 0, "made": True}
    last = row(1, 1, his, theirs)             # he shakes, so he bids last
    assert study.partner_has_bid(last) and study.on_the_hand(last) == 2.0
    early = row(1, 3, {"bidder": 1, "made": False}, {"bidder": 0, "made": False})   # his partner shakes
    assert not study.partner_has_bid(early) and study.on_the_hand(early) == -2.0
