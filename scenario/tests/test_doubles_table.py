# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The doubles table: its deals are doubles contracts, and the book's bidder saves his six-ace for last."""
from itertools import islice

from forge.oracle.tables import DOMINO_IS_DOUBLE, DOMINOES

from arena.book_play import BookPlay
from scenario.doubles_table import DOUBLES, contracts, play, start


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
