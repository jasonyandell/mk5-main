# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The doubles table: its deals are doubles contracts, and the book's bidder saves his six-ace for last."""
from itertools import islice

from forge.oracle.tables import DOMINO_IS_DOUBLE, DOMINOES

from arena.book_play import BookPlay
from arena.hand_metrics import best_trump, two_trump_choice
from scenario.doubles_table import DOUBLES, FITS, contest, contracts, fitting, play, rival, start


def test_every_kept_deal_is_a_doubles_contract_by_a_hand_of_four_doubles():
    for _, hands, _, auction in islice(contracts(1), 5):
        assert auction.decl_id == DOUBLES
        assert sum(DOMINO_IS_DOUBLE[t] for t in hands[auction.winner]) >= 4


def test_the_six_ace_walks_behind_the_six_five():
    """Hand 23 (p. 77): the 6-5 stands for the 6-1's double, so the 6-1 goes last."""
    mine = tuple(DOMINOES.index(t) for t in ((6, 6), (3, 3), (1, 1), (0, 0), (6, 5), (5, 4), (6, 1)))
    rest = [t for t in range(28) if t not in mine]
    hands = (mine, tuple(rest[:7]), tuple(rest[7:14]), tuple(rest[14:]))
    book = BookPlay("lowest", "least")
    end = play(start(hands, 3, (31, 0, 0, 0), 0, 31, DOUBLES), 31, book, book)
    assert [t for s, t in end.play_history if s == 0][-1] == DOMINOES.index((6, 1))


def test_the_two_trump_hands_by_their_price_in_doubles():
    """Hand 26 (p. 92) is under 30 in doubles, so the menu calls its two fours; 212 hands fit both calls."""
    groups = {g: fitting(g) for g in FITS}
    assert {g: len(h) for g, h in groups.items()} == {"under": 546, "at": 40, "over": 172}
    hand_26 = tuple(sorted(DOMINOES.index(t) for t in ((4, 4), (6, 4), (5, 5), (3, 3), (2, 2), (1, 1), (5, 2))))
    assert hand_26 in groups["under"]
    # The two trumps go before a suit of three on three hands, all at 30.
    beside = {g: sum(best_trump(h, 3) is not None for h in groups[g]) for g in ("at", "over")}
    assert beside == {"at": 3, "over": 0}


def test_a_contest_is_won_by_a_hand_of_its_group():
    for group in FITS:
        for _, hands, _, auction in islice(contest(1, group), 5):
            mine = hands[auction.winner]
            assert sorted(t for h in hands for t in h) == list(range(28))
            assert mine in fitting(group)
            assert rival(mine) == two_trump_choice(mine)
            two = group == "under" or (group == "at" and sum(DOMINO_IS_DOUBLE[t] for t in mine) == 5)
            assert auction.decl_id == (rival(mine).decl if two else DOUBLES)
