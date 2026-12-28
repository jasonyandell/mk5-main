# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The lead at an overbidder's tens: who bids 35, which leads call for a ten, and a
regular whose lead turns on what he believes."""

from dataclasses import replace

from arena.auction import PASS
from arena.engine import ArenaConfig, run_paired
from arena.hand_metrics import DOMINOES
from arena.play import RandomPlay
from arena.responding import NAMES, PlainBidder, held_style
from arena.tens import JUMP, TensPlay, ThirtyFiveBidder, Answers, calls_ten, on_lead, options, ten_off, thirty_five
from scenario.doubles_table import start


def t(*names: str) -> tuple[int, ...]:
    return tuple(DOMINOES.index((max(map(int, n)), min(map(int, n)))) for n in names)


BIDDER = t("11", "10", "12", "13", "00", "22", "41")   # aces; 4-1 is a trump here
LOOSE = t("11", "10", "12", "13", "00", "22", "42")    # the same with an off in fours
HANDS = (LOOSE, t("40", "30", "33", "50", "61", "52", "32"), t("44", "55", "54", "53", "51", "60", "20"),
         t("64", "66", "65", "63", "62", "43", "41"))


def lead(seat: int = 1, **changes):
    """Seat 1, a setter, on lead against 35 in aces, nothing played."""
    return replace(start(HANDS, 0, (35, 0, 0, 0), 0, 35, 1), trick_leader=seat, **changes)


def test_only_the_loose_bid_35_on_a_ten_count_off():
    assert not ten_off(BIDDER, 1) and ten_off(LOOSE, 1)
    assert [thirty_five(n, BIDDER, 30) for n in NAMES] == [JUMP] * 2
    assert dict(zip(NAMES, (thirty_five(n, LOOSE, 30) for n in NAMES)))["loose"] == JUMP
    assert thirty_five("sound", LOOSE, 30) != JUMP
    assert thirty_five("loose", LOOSE, 36) == PASS                 # past 35 he bids his worth


def test_a_lead_calls_for_a_ten_only_while_one_is_out_and_not_his():
    four, trey, five = t("40", "33", "50")
    assert calls_ten(lead(), four) and calls_ten(lead(), five) and not calls_ten(lead(), trey)
    assert not calls_ten(lead(played=frozenset(t("64"))), four)
    assert not calls_ten(lead(seat=3), t("43")[0])                # he holds the 6-4 himself
    assert not calls_ten(lead(), t("61")[0])                       # a trump


def test_the_choice_is_a_setters_with_the_contract_open():
    assert on_lead(lead(), 35) and not on_lead(lead(), 34) and not on_lead(lead(), 84)
    assert on_lead(lead(), 30, 30) and not on_lead(lead(), 29, 30)
    assert not on_lead(lead(seat=2), 35)
    assert not on_lead(lead(team_points=(0, 8)), 35)               # already set
    assert not on_lead(lead(team_points=(35, 0)), 35)              # already made


def test_options_are_zebs_best_of_each_kind():
    four, trey, five, low = t("40", "33", "50", "32")
    q = {four: 0.5, five: 0.5, trey: 0.7, low: 0.7}
    where, ten, other = options(lead(), 35, four, q)
    assert (ten, other) == (four, trey) and where == (0, 1, 1)     # his own tile; then the double
    assert options(lead(), 35, trey, {**q, four: 0.6})[1] == five  # the least chance of a make
    assert options(lead(), 35, four, {four: 0.5, five: 0.5}) is None


class _Walt:
    """Always prefers the 3-3, and prices every tile alike."""

    def choose(self, states, bids, marks=None, marks_to_win=7):
        self.last_values = [{x: 0.5 for x in s.hands[s.trick_leader]} for s in states]
        return [s.hands[s.trick_leader].index(t("33")[0]) for s in states]


def test_the_lead_turns_on_the_belief():
    answers = Answers({(0, 1, 0): [3.0, -2.0]})                    # loose, sound
    for i in range(20):
        game = (7, i, 0)
        slot = TensPlay(_Walt(), "known", answers).choose([lead()], [35], games=[game])[0]
        assert calls_ten(lead(), HANDS[1][slot]) == (held_style(game, 0) == "loose")
    assert HANDS[1][TensPlay(_Walt(), "flat", Answers({})).choose([lead()], [35], games=[(7, 0, 0)])[0]] == t("33")[0]


def test_he_learns_who_bids_35_on_an_off():
    class Seat(TensPlay):                                           # the memory, without a planner
        def plays(self, decl):
            return True

        def choose(self, states, bids, marks=None, marks_to_win=7, games=()):
            return self.walt.choose(states, bids, marks, marks_to_win)

    on = {}
    for fixed in (True, False):
        regular = Seat(RandomPlay(1), "learned", Answers({}))
        games = run_paired(half=30, cfg=ArenaConfig(base_seed=5), bid_a=ThirtyFiveBidder(fixed), bid_b=PlainBidder(),
                           play_a=RandomPlay(0), play_b=regular)
        held = [regular.memory.believes(k, s)[NAMES.index(held_style(k, s))]
                for g in games for k in [(5, g.game_idx, g.a_team)] for s in (g.a_team, g.a_team + 2)]
        on[fixed] = sum(held) / len(held)
    assert on[True] > 0.75 and abs(on[False] - 0.5) < 0.15
