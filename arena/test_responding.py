# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The regular who answers: styles that can or cannot be learned, the answer
by Bayes, and a memory shown each hand before the next is bid."""

import random

import pytest

from arena.auction import PASS, BidContext, legal_bids
from arena.engine import ArenaConfig, run_paired
from arena.play import RandomPlay
from arena.responding import NAMES, STYLES, Answers, PlainBidder, RespondingBidder, StyledBidder, held_style, situation

GAME = (7, 0, 0)
HAND = (0, 1, 3, 6, 2, 5, 9)   # blanks: 0-0 1-0 2-0 3-0, with 1-1, 2-2, 3-3


def ctx(hand, seat=0, high=30, holder=1, game=GAME):
    return BidContext(hand=hand, seat=seat, dealer=0, bids=(-1, high, -1, -1), high_bid=high, high_seat=holder,
                      legal=legal_bids(high), game=game)


def test_a_fixed_style_is_kept_all_game_and_a_fresh_one_is_not():
    held = {(g, s): held_style((7, g, 0), s) for g in range(60) for s in range(4)}
    assert held == {(g, s): held_style((7, g, 1), s) for g, s in held}      # the same in both halves
    assert set(held.values()) == set(NAMES)
    rng, fixed, fresh = random.Random(1), StyledBidder(True), StyledBidder(False)
    seen = {True: set(), False: set()}
    for _ in range(40):
        for b in (fixed, fresh):
            seen[b.fixed].add(b.style(ctx(HAND), rng))
    assert seen == {True: {STYLES[held_style(GAME, 0)]}, False: set(STYLES.values())}


def test_he_answers_only_an_opponents_bid():
    where = situation(ctx(HAND))
    assert where is not None and where[1:] == (4, 31)
    assert situation(ctx(HAND, high=35))[2] == 32
    assert situation(ctx(HAND, holder=2)) is None            # his partner's
    assert situation(ctx(HAND, high=0, holder=-1)) is None   # opening
    assert situation(ctx(HAND, high=42)) is None             # nothing left under two marks
    for c in (ctx(HAND, holder=2), ctx(HAND, high=0, holder=-1)):
        assert RespondingBidder("flat").bid(c, random.Random(0)) == PlainBidder().bid(c, random.Random(0))


def test_the_answer_turns_on_the_belief():
    where = situation(ctx(HAND))
    answers = Answers({where: [-3.0, 2.0]})             # let the overbidder have it, raise the sound one
    assert not answers.raises(where, [1, 0]) and answers.raises(where, [0, 1])
    assert not answers.raises(where, [1 / 2] * 2)
    assert not answers.raises((42, 5, 31), [1 / 2] * 2)      # never met: pass
    for game in range(30):
        c = ctx(HAND, game=(7, game, 0))
        want = 31 if held_style(c.game, 1) == "sound" else PASS
        assert RespondingBidder("known", answers).bid(c, random.Random(0)) == want


def test_the_memory_finds_a_fixed_style_and_not_a_fresh_one():
    """Over whole games the learner's belief sits on the caution a fixed seat
    holds, well above the half it starts from; he learns before each next bid."""
    on = {}
    for fixed in (True, False):
        regular = RespondingBidder("learned")
        games = run_paired(half=30, cfg=ArenaConfig(base_seed=5), bid_a=StyledBidder(fixed), bid_b=regular,
                           play_a=RandomPlay(0), play_b=RandomPlay(1))
        assert all(((5, g.game_idx, g.a_team), g.a_team) in regular.memory.held for g in games)
        held = [regular.memory.believes((5, g.game_idx, g.a_team), s)[NAMES.index(held_style((5, g.game_idx, g.a_team), s))]
                for g in games for s in (g.a_team, g.a_team + 2)]
        on[fixed] = sum(held) / len(held)
    assert on[True] > 0.75 and abs(on[False] - 1 / 2) < 0.15


def test_the_fitted_answers_set_the_loose_and_raise_the_sound():
    """The commonest situation, a suit of three over a standing 30: W42 p. 56's answer."""
    answers, where = Answers.load(), (27, 3, 31)
    assert not answers.raises(where, [1, 0]) and answers.raises(where, [0, 1])
    assert not answers.raises(where, [1 / 2] * 2)


def test_a_belief_has_a_name():
    with pytest.raises(ValueError):
        RespondingBidder("clairvoyant")
