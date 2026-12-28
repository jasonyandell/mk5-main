# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The regular's lead at an overbidder's tens (Winning 42 pp. 47-48).

At 35 or more the book gives a setter two readings of the same low four, five
or six. Think twice about it: it may run into the bidder's doubles (S-0069-d).
But against opponents who are known to bid 35 with ten-count offs, go for the
tens first, doubles or not (S-0070-a). Which page applies depends on who bid, and
that is learned over hands. This is `arena.responding`'s regular, in play.

**The styles** (`thirty_five`). Everybody names `arena.responding.suit`. Each
style bids 35 while it may, on a suit of three or more worth 35: the count his
offs expose is then under eight, so no off of his calls a ten. *loose* bids 35 as well on
four trumps with an off that calls a ten he lacks. Otherwise both make the least legal bid
the hand is worth.

**The answer.** On lead against a bid of 35 or more, a setter may hold a tile
that calls for a ten (`calls_ten`) and one that does not. Zeb's plan prices them
all; `options` takes its best of each kind. `Answers` holds, for each situation
and style of the bidder, the summed marks of the ten-calling lead over the other,
both played out (`scenario.tens`); with a belief over the style the lead is Bayes', as at
the auction. Where the sum is zero, or the situation was never met, he plays Zeb's tile.

Beliefs are `arena.responding.BELIEFS`. A setter sees his own hand and public
things only ([[strategy-fusion-fence]]).
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

from forge.zeb.types import ZebGameState

from arena.auction import MIN_BID, ONE_MARK, PASS, BidContext
from arena.engine import HandRecord
from arena.hand_metrics import DOMINO_IS_DOUBLE, DOMINOES, domino_contains_pip
from arena.responding import NAMES, PLAIN, Answers, Memory, StyledBidder, bids, held_style, suit
from scenario.rules import rules_for

JUMP = 35
TENS = (DOMINOES.index((5, 5)), DOMINOES.index((6, 4)))
ANSWERS = Path(__file__).with_name("tens_answers.json")


def ten_off(hand: tuple[int, ...], trump: int) -> bool:
    """Whether an off of this hand calls, by either end, a ten the hand lacks."""
    return any(ten not in hand and not domino_contains_pip(ten, trump)
               and any(domino_contains_pip(ten, pip) for t in hand
                       if not DOMINO_IS_DOUBLE[t] and not domino_contains_pip(t, trump) for pip in DOMINOES[t])
               for ten in TENS)


def thirty_five(name: str, hand: tuple[int, ...], target: int) -> int:
    """The bid a bidder of this style makes when `target` is the least legal one."""
    best = suit(hand)
    if best is not None and target <= JUMP and (
            best.bid_ceiling >= JUMP or name == "loose" and best.trump_count >= 4 and ten_off(hand, best.trump)):
        return JUMP
    return target if bids(hand, PLAIN, target) else PASS


class ThirtyFiveBidder(StyledBidder):
    """`thirty_five`, one style a seat a game (`fixed`) or a new one every hand."""

    def bid(self, ctx: BidContext, rng: random.Random) -> int:
        drawn = rng.choice(NAMES)
        target = max(MIN_BID, ctx.high_bid + 1)
        name = held_style(ctx.game, ctx.seat) if self.fixed else drawn
        return thirty_five(name, ctx.hand, target) if target <= ONE_MARK else PASS

    def __repr__(self) -> str:
        return f"ThirtyFiveBidder(fixed={self.fixed})"


def calls_ten(state: ZebGameState, tile: int) -> bool:
    """Whether leading `tile` calls for a ten that is neither played nor the leader's own.
    A trump lead is not one: the book's leads are at the bidder's offs."""
    rules = rules_for(state.decl_id)
    led, mine = rules.led_suit[tile], state.hands[state.trick_leader]
    return led != rules.led_suit[state.decl_id * (state.decl_id + 3) // 2] and any(
        ten not in state.played and ten not in mine and rules.follow_bits[led] >> ten & 1 for ten in TENS)


def on_lead(state: ZebGameState, bid: int, least: int = JUMP) -> bool:
    """A setter on lead against `least` or more, short of 84, with the contract still open."""
    if state.current_trick or state.trick_leader % 2 == state.bidder % 2 or not least <= bid <= ONE_MARK:
        return False
    side = state.bidder % 2
    return state.team_points[side] < bid and state.team_points[1 - side] <= 42 - bid


Situation = tuple[int, int, int]


def options(state: ZebGameState, bid: int, chosen: int, q: dict[int, float],
            least: int = JUMP) -> tuple[Situation, int, int] | None:
    """(situation, his best ten-calling lead, his best other), or None where he has no choice.
    Best is Zeb's own tile where it is of the kind, else the least chance of a make; then a double,
    then the higher tile. The situation: whether the ten-calling lead is a double, whether this is
    his side's first lead, and how Zeb prices the two (-1 favours the other by over 0.1, 1 the ten-calling)."""
    if not on_lead(state, bid, least) or len(q) < 2:
        return None
    kinds: dict[bool, list[int]] = {True: [], False: []}
    for t in q:
        kinds[calls_ten(state, t)].append(t)
    if not kinds[True] or not kinds[False]:
        return None
    best = {k: min(ts, key=lambda t: (t != chosen, q[t], not DOMINO_IS_DOUBLE[t], -t)) for k, ts in kinds.items()}
    gap = q[best[False]] - q[best[True]]
    # Each earlier trick's leader is its first player.
    led = [seat for seat, _ in state.play_history[::4]]
    first = all(s % 2 == state.bidder % 2 for s in led)
    return ((int(DOMINO_IS_DOUBLE[best[True]]), int(first), (gap > 0.1) - (gap < -0.1)), best[True], best[False])


class TensPlay:
    """Zeb's plan (`walt`, a `WaltPlay`) with the regular's lead laid over it."""

    def __init__(self, walt, belief: str, answers: Answers | None = None):
        self.walt = walt
        self.memory = Memory(belief, thirty_five)
        self.answers = answers or Answers.load(ANSWERS, ("double", "first", "price"))
        self.remembers = True   # the arena names the game only to a player who remembers

    def plays(self, decl: int) -> bool:
        return self.walt.plays(decl)

    def choose(self, states: Sequence[ZebGameState], bid_values: Sequence[int],
               marks: Sequence[tuple[int, int]] | None = None, marks_to_win: int = 7,
               games: Sequence[tuple[int, int, int]] = ()) -> list[int]:
        slots = self.walt.choose(states, bid_values, marks, marks_to_win)
        for i, (state, bid, q) in enumerate(zip(states, bid_values, self.walt.last_values)):
            hand = state.hands[(state.trick_leader + len(state.current_trick)) % 4]
            met = options(state, bid, hand[slots[i]], q)
            if met is None:
                continue
            where, ten, other = met
            gain = self.answers.gain(where, self.memory.believes(games[i], state.bidder))
            if gain:
                slots[i] = list(hand).index(ten if gain > 0 else other)
        return slots

    def observe(self, game: tuple[int, int, int], hand: HandRecord) -> None:
        if self.memory.belief == "learned":
            self.memory.observe(game, hand)

    def __repr__(self) -> str:
        return f"TensPlay(belief={self.memory.belief}, {self.walt!r})"
