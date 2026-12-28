# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""scenario.no_help: the partner who neither helps nor harms, and what the read counts."""
from dataclasses import replace

from scenario import no_help
from scenario.no_help import DECLS, ID, tiles


def _third(decl: str, partner: str, lead: str, second: str, played: str = ""):
    """The partner to play third, after the bidder's lead and a setter's tile."""
    rest = [t for t in range(28) if t not in tiles(f"{partner} {lead} {second} {played}")]
    mine = tuple(tiles(partner))
    hands = ((ID[lead], *rest[:6]), (ID[second], *rest[6:12]), mine, tuple(rest[12:19]))
    s = no_help.start(hands, DECLS[decl], 30)
    return replace(s, current_trick=(ID[lead], ID[second]), played=frozenset(tiles(f"{lead} {second} {played}")))


def test_quiet_leaves_a_setters_trick_alone_and_keeps_his_count_off_it():
    # The 5-1 led, a setter's 6-5 winning. He could take it with nothing; the 5-0 would be lost count.
    s = _third("NT", "5-0 5-2 4-1 3-2 6-0 2-0 1-0", "5-1", "6-5")
    assert no_help.quiet(s) == ID["5-2"]
    # The 5-4 led, a setter's 5-2 below it: the 6-5 would take the bidder's trick, so he leaves it.
    s = _third("NT", "6-5 5-3 4-1 3-2 6-0 2-0 1-0", "5-4", "5-2")
    assert no_help.quiet(s) == ID["5-3"]


def test_quiet_puts_his_count_home_only_where_no_tile_out_can_take_the_trick():
    hand = "6-4 4-1 3-2 6-0 2-0 1-0 3-0"
    assert no_help.quiet(_third("DT", hand, "6-6", "4-4")) == ID["6-4"]      # the top trump: safe
    s = _third("DT", hand, "5-5", "4-4")                                    # the 6-6 is still out
    assert no_help.quiet(s) not in no_help.COUNT


def test_quiet_on_lead_keeps_his_trumps_and_his_count():
    s = _third("DT", "0-0 3-3 4-1 3-2 6-0 5-4 1-0", "6-6", "4-4")
    s = replace(s, trick_leader=2, current_trick=())
    assert no_help.quiet(s) == ID["1-0"]


def test_deals_are_the_books_hand_and_do_not_depend_on_the_partner():
    for number in no_help.HANDS:
        hands = no_help.deal(number, 3)
        assert hands == no_help.deal(number, 3) != no_help.deal(number, 4)
        assert sorted(t for h in hands for t in h) == list(range(28))
        assert set(hands[0]) == set(no_help.book_hand(number)[0])


def _row(number: int, plays: str, points: int) -> dict:
    seats_tiles = [(int(p[0]), ID[p[2:]]) for p in plays.split()]
    return {"hand": number, "plays": [list(p) for p in seats_tiles], "points": points}


def test_touches_and_the_named_run():
    quiet_tricks = ("0:3-3 1:3-0 2:6-3 3:3-1 0:1-1 1:1-0 2:6-1 3:4-1 0:4-4 1:4-0 2:4-3 3:5-4 "
                    "0:5-5 1:5-3 2:5-1 3:5-2 0:2-2 1:2-0 2:6-2 3:3-2 ")
    # A setter's 6-5 takes the 5-0, and his partner's 6-4 falls on it.
    named = quiet_tricks + "0:5-0 1:6-4 2:6-0 3:6-5 3:6-6 0:2-1 1:0-0 2:4-2"
    assert no_help.named_run(_row(25, named, 20))
    assert no_help.touches(_row(25, named, 20)) == (0, 0)
    # The partner holds the 6-4 and puts it there himself: his harm, and not the book's run.
    his = quiet_tricks + "0:5-0 1:6-0 2:6-4 3:6-5 3:6-6 0:2-1 1:0-0 2:4-2"
    assert not no_help.named_run(_row(25, his, 20))
    assert no_help.touches(_row(25, his, 20)) == (0, 10)


def test_help_is_a_trick_taken_from_a_setter():
    # Trumps are doubles: the 5-1 led, a setter's 5-2 over it, the partner's 6-5 over that.
    plays = ("0:5-1 1:5-2 2:6-5 3:5-0 " + "2:6-0 3:3-0 0:6-6 1:4-4 " + "0:5-5 1:3-3 2:0-0 3:2-1 "
             + "0:2-2 1:4-0 2:4-1 3:3-2 " + "0:1-1 1:6-1 2:6-2 3:6-3 " + "0:6-4 1:5-3 2:5-4 3:1-0 " + "0:3-1 1:2-0 2:4-2 3:4-3")
    assert no_help.touches(_row(24, plays, 37)) == (1, 0)


def test_a_played_hand_is_legal_whole_and_scored(monkeypatch):
    from arena.book_play import BookPlay
    row = no_help.play_out(24, 0, "quiet", BookPlay("lowest", "least"))
    assert sorted(t for _, t in row["plays"]) == list(range(28))
    assert row["plays"][0] == [0, ID["6-6"]]
    won = sum(1 + sum(no_help.COUNT.get(t, 0) for _, t in t4) for t4, w in no_help.tricks(row) if w % 2 == 0)
    assert won == row["points"]
