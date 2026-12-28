# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The regular who answers: styles that can or cannot be learned, the answer
by Bayes, and a memory shown each hand before the next is bid."""

import random

import pytest

from arena.auction import PASS, BidContext, legal_bids
from arena.engine import ArenaConfig, run_paired
from arena.hand_metrics import best_trump
from arena.play import RandomPlay
from arena.responding import (NAMES, STYLES, TWO_ANSWERS, Answers, PlainBidder, RespondingBidder, StyledBidder, held_style, situation, suit,
                              two_trump_hands, two_trumps)
from forge.oracle.tables import DOMINOES

GAME = (7, 0, 0)
HAND = (0, 1, 3, 6, 2, 5, 9)   # blanks: 0-0 1-0 2-0 3-0, with 1-1, 2-2, 3-3


def ctx(hand, seat=0, high=30, holder=1, game=GAME, partner=-1):
    """Seat 1 bid `high`; `partner`: what his partner said, -1 while he is still to bid."""
    return BidContext(hand=hand, seat=seat, dealer=0, bids=(-1, high, partner, -1), high_bid=high, high_seat=holder,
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
    assert where is not None and where[1:] == (4, 31, False)
    assert situation(ctx(HAND, partner=PASS)) == (*where[:3], True)      # a pass is a turn taken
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
    assert not answers.raises((42, 5, 31, False), [1 / 2] * 2)      # never met: pass
    for game in range(30):
        c = ctx(HAND, game=(7, game, 0))
        want = 31 if held_style(c.game, 1) == "sound" else PASS
        assert RespondingBidder("known", answers).bid(c, random.Random(0)) == want


def test_the_answer_turns_on_his_partners_turn():
    ceiling, trumps, least, _ = situation(ctx(HAND))
    regular = RespondingBidder("flat", Answers({(ceiling, trumps, least, False): [-1.0, -1.0], (ceiling, trumps, least, True): [1.0, 1.0]}))
    assert regular.bid(ctx(HAND), random.Random(0)) == PASS
    assert regular.bid(ctx(HAND, partner=PASS), random.Random(0)) == 31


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


def test_the_fitted_answers_wait_for_his_partner():
    """The commonest situation, a suit of three over a standing 30: set the loose bidder, raise the
    sound one (W42 p. 56), and leave even that raise to a partner still to bid."""
    answers = Answers.load()
    for spoken in (False, True):
        assert not answers.raises((27, 3, 31, spoken), [1, 0])
        assert answers.raises((27, 3, 31, spoken), [0, 1]) == spoken
        assert not answers.raises((27, 3, 31, spoken), [1 / 2] * 2)


def test_a_belief_has_a_name():
    with pytest.raises(ValueError):
        RespondingBidder("clairvoyant")


TWO = tuple(sorted(DOMINOES.index(t) for t in ((6, 6), (4, 4), (3, 3), (1, 1), (0, 0), (6, 4), (3, 2))))   # five doubles, 4-4 6-4, one off
BOTH = Answers({(two_trumps(TWO).bid_ceiling, 2, 31, False): [-3.0, 1.0]})   # leave the overbidder in, raise the sound one


def test_two_trumps_are_an_answer_to_an_opponents_30_alone():
    assert suit(TWO) is None and two_trumps(TWO).bid_ceiling > 30
    assert situation(ctx(TWO), two=True) == (two_trumps(TWO).bid_ceiling, 2, 31, False)
    assert situation(ctx(TWO)) is None                          # a regular without the call
    assert situation(ctx(TWO, high=31), two=True) is None       # 31 is as far as he goes
    assert situation(ctx(HAND), two=True) == situation(ctx(HAND))
    raiser = RespondingBidder("flat", Answers({(two_trumps(TWO).bid_ceiling, 2, 31, False): [1.0, 1.0]}), two=True)
    assert raiser.bid(ctx(TWO), random.Random(0)) == 31
    for c in (ctx(TWO, holder=2), ctx(TWO, high=0, holder=-1), ctx(TWO, high=31), ctx(TWO, high=35)):
        assert raiser.bid(c, random.Random(0)) == PASS          # his partner's 30, opening, a higher bid


def test_the_two_trump_raise_turns_on_the_belief():
    for game in range(30):
        c = ctx(TWO, game=(7, game, 0))
        sound = held_style(c.game, 1) == "sound"
        assert RespondingBidder("known", BOTH, two=True).bid(c, random.Random(0)) == (31 if sound else PASS)
        assert RespondingBidder("known", BOTH).bid(c, random.Random(0)) == PASS
    learner = RespondingBidder("learned", BOTH, two=True)
    assert learner.bid(ctx(TWO), random.Random(0)) == PASS      # he knows nothing yet
    learner.memory.held[GAME, 1] = [0.1, 0.9]
    assert learner.bid(ctx(TWO), random.Random(0)) == 31
    assert learner.bid(ctx(TWO, game=(7, 1, 0)), random.Random(0)) == PASS   # another game, another memory
    learner.memory.held[GAME, 1] = [0.9, 0.1]
    assert learner.bid(ctx(TWO), random.Random(0)) == PASS


def test_he_names_the_two_trumps_only_when_he_raised_on_them():
    rng = random.Random(0)
    assert PlainBidder().declare(TWO, 31, rng) == two_trumps(TWO).decl
    assert PlainBidder().declare(TWO, 30, rng) == best_trump(TWO).trump      # a forced shaker, as before
    assert PlainBidder().declare(HAND, 31, rng) == suit(HAND).trump


def test_the_fitted_two_trump_answers_wait_for_a_sound_bidder_and_his_partner():
    """Raise the bidder known sound once his partner has bid; else pass."""
    assert len(two_trump_hands()) == 581
    answers = Answers.load(TWO_ANSWERS)
    assert set(answers.total) == {(price, 2, 31, spoken) for price in (31, 36) for spoken in (False, True)}
    for where in answers.total:
        assert not answers.raises(where, [1, 0]) and answers.raises(where, [0, 1]) == where[3]
        assert not answers.raises(where, [1 / 2] * 2)
