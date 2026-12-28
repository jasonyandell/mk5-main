# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Two trumps at the bid: who holds each arm's contract, and at what."""
from collections import Counter
from itertools import islice

import pytest

from arena.auction import PASS, BidContext, legal_bids
from arena.hand_metrics import MenuEval, menu_choice, two_trump_choice
from arena.responding import suit
from scenario.doubles_table import DOUBLES, fitting
from scenario.two_trump_bid import Sound, contracts, deals, doubles, worth


def test_the_thirty_five_hands_and_their_prices():
    prices = Counter(two_trump_choice(h).bid_ceiling for h in fitting("at") if doubles(h) == 5)
    assert prices == {36: 30, 31: 5}
    # The menu calls the two trumps on all of them and stops at 30.
    assert all(menu_choice(h) == MenuEval(two_trump_choice(h).decl, 30) for h in fitting("at") if doubles(h) == 5)


def test_the_price_contest_changes_only_his_call_and_his_bid():
    for _, hands, shaker, a in islice(deals("at", "price", 1), 20):
        arms, two = contracts("price", hands, shaker, a), two_trump_choice(hands[a.winner])
        assert a.high_bid == 30 and a.decl_id == two.decl
        assert {k: v[1:] for k, v in arms.items()} == {
            "doubles at 30": (a.winner, 30, DOUBLES), "two at 30": (a.winner, 30, two.decl),
            "two at price": (a.winner, two.bid_ceiling, two.decl)}


def test_the_hands_worth_less_than_30_as_doubles_and_their_prices():
    hands = fitting("under")
    assert Counter((doubles(h), two_trump_choice(h).bid_ceiling) for h in hands) == {
        (4, 30): 25, (5, 31): 92, (5, 36): 423, (6, 36): 6}
    assert all(menu_choice(h) == MenuEval(two_trump_choice(h).decl, 30) for h in hands)


@pytest.mark.parametrize("group", ["at", "under"])
def test_a_raise_beats_a_standing_bid_that_somebody_else_then_holds(group):
    for _, hands, shaker, a in islice(deals(group, "raise", 1), 20):
        arms, price = contracts("raise", hands, shaker, a), two_trump_choice(hands[a.winner]).bid_ceiling
        bids, holder, bid, _ = arms["pass"]
        assert holder != a.winner and bids[a.winner] == 0 and bid >= 30
        assert 30 < arms["go on"][2] <= arms["go on at price"][2] == price
        assert arms["pass one under"][1] == holder and arms["pass one under"][2] >= price - 1


def test_sound_bidders_hold_a_suit_of_four_and_stop_at_its_worth():
    for _, hands, shaker, a in islice(deals("under", "raise", 1, "sound"), 40):
        assert two_trump_choice(hands[a.winner]) and a.decl_id == two_trump_choice(hands[a.winner]).decl
        for arm in ("pass", "pass one under"):
            bids, holder, bid, decl = contracts("raise", hands, shaker, a, "sound")[arm]
            best = suit(hands[holder])
            assert holder != a.winner and best.trump_count >= 4 and decl == best.trump
            assert bids[holder] == bid
        rest = contracts("raise", hands, shaker, a, "sound")["pass"]
        assert 30 <= rest[2] <= worth("sound", hands[rest[1]])


def test_a_sound_bidder_passes_on_a_suit_of_three():
    hand = next(h for h in fitting("under") if suit(h) is None or suit(h).trump_count < 4)
    ctx = BidContext(hand=hand, seat=0, dealer=3, bids=(-1,) * 4, high_bid=0, high_seat=-1, legal=legal_bids(0))
    assert Sound().bid(ctx, None) == PASS
