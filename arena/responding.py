# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""A regular who answers: he learns how freely you bid, and bids accordingly.

`arena.regulars` seated a reader who remembers each opponent's bidding and
uses it only to place tiles. The book's regular also changes what he does: he
lets a known overbidder have it and sets him (S-0080-c). This one does that,
and only that, at the auction.

**The style.** Everybody here names his suit the same way (`suit`: one of four
or more if he has it, else one of three) and bids the least legal bid, "bid only
enough". A style is when he bids. *loose* bids on any suit of three, up to ten
points past its worth; *sound* waits for a suit of four and stops at its worth.
The regular himself is `PLAIN`: any suit of three, at its worth. `fixed` keeps one
style a seat for a whole game; otherwise it is drawn afresh every hand. Over
many games both bid alike, hand for hand. Only the fixed one can be learned.

**The answer.** With an opponent's bid standing and a suit of three in hand,
the regular may raise by the least legal bid or pass. `Answers` holds, for each
kind of situation (`situation`) and each style c of the standing bidder, the
sum over calibration deals of (marks if he raises - marks if he passes), both
played out (`scenario.responding`). A sum already counts how often a c-bidder
stands in that situation, so with belief pi over c the answer is Bayes':

    raise when sum_c pi(c) * total[c, situation] > 0.

A situation says whether his partner has had his turn. A partner still to bid may
raise by himself, so a raise then can take the bid from him
([[book-partners-turn-2026-12-28]]).

Everywhere else (opening, over his partner) he bids plainly.

**Two trumps** (`two=True`; W42 pp. 91-95). With no suit of three but a hand the menu
calls two trumps on (`two_trumps`), he answers an opponent's 30 the same way: 31 or
pass, by his belief. He never goes past 31 on it, never over his partner, and does not
open on it ([[book-two-trumps-sound-bidders-2026-12-28]]). Its sums are in `TWO_ANSWERS`.

**What he believes** (`belief`):
  flat      both styles alike, every hand: the best answer with no memory
  learned   a posterior over one fixed style a seat, by Bayes on each finished
            hand (he acts at random one time in ten, so no style is ruled out),
            kept for one game
  known     the style itself: what a lifetime against a fixed bidder teaches
  chance    a style drawn at random and held as if known: the baseline
`known` and `chance` are measuring sticks. The first two read public things only:
the auctions and tiles of finished hands ([[strategy-fusion-fence]]).
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Callable

from arena.auction import MIN_BID, ONE_MARK, PASS, BidContext
from arena.engine import HandRecord
from arena.hand_metrics import MenuEval, TrumpEval, best_trump, menu_choice, two_trump_choice
from arena.regulars import TREMBLE, turns
from forge.oracle.tables import DOMINO_IS_DOUBLE

STYLES = {"loose": (3, -10), "sound": (4, 0)}   # the shortest suit he bids on, and his caution
NAMES = tuple(STYLES)
PLAIN = (3, 0)
BELIEFS = ("flat", "learned", "known", "chance")
ANSWERS = Path(__file__).with_name("responding_answers.json")
TWO_ANSWERS = Path(__file__).with_name("two_trump_answers.json")
Game = tuple[int, int, int]


def held_style(game: Game, seat: int) -> str:
    """The style `seat` keeps for a whole game: the same in both halves of a pair."""
    return random.Random(hash((game[0], game[1], seat, 0x57F1E))).choice(NAMES)


def suit(hand: tuple[int, ...]) -> TrumpEval | None:
    """The suit he would name: his best of four or more, else of three, else None."""
    return best_trump(hand, 4) or best_trump(hand, 3)


@lru_cache(maxsize=1 << 16)
def two_trumps(hand: tuple[int, ...]) -> MenuEval | None:
    """The two-trump call, at the book's own price, on a hand with no suit of three that the
    menu calls two trumps on (581 hands, 556 of them priced over 30); else None."""
    two = two_trump_choice(hand)
    return two if two and suit(hand) is None and menu_choice(hand).decl == two.decl else None


def two_trump_hands() -> list[tuple[int, ...]]:
    """Every hand of `two_trumps`, in order: two trumps and at most two offs leave four doubles."""
    return [h for h in combinations(range(28), 7) if sum(DOMINO_IS_DOUBLE[t] for t in h) >= 4 and two_trumps(h)]


def bids(hand: tuple[int, ...], style: tuple[int, int], target: int) -> bool:
    """Whether a bidder of this style (his shortest suit, his caution) bids `target` on `hand`."""
    best, (trumps, caution) = suit(hand), style
    return best is not None and best.trump_count >= trumps and min(ONE_MARK, best.bid_ceiling - caution) >= target


class PlainBidder:
    """Bids the least legal bid when his style allows it (`PLAIN` here), and names `suit`."""

    def style(self, ctx: BidContext, rng: random.Random) -> tuple[int, int]:
        return PLAIN

    def bid(self, ctx: BidContext, rng: random.Random) -> int:
        target = max(MIN_BID, ctx.high_bid + 1)
        return target if target <= ONE_MARK and bids(ctx.hand, self.style(ctx, rng), target) else PASS

    def declare(self, hand: tuple[int, ...], bid: int, rng: random.Random) -> int:
        if bid > MIN_BID and (two := two_trumps(hand)):
            return two.decl                             # only a raise on two trumps gets here
        return (suit(hand) or best_trump(hand)).trump   # a forced shaker may hold no suit of three


class StyledBidder(PlainBidder):
    """A bidder with a style: one a seat a game (`fixed`), or a new one every hand."""

    def __init__(self, fixed: bool):
        self.fixed = fixed

    def style(self, ctx: BidContext, rng: random.Random) -> tuple[int, int]:
        drawn = rng.choice(NAMES)  # drawn either way, so the auction's rng stays in step
        return STYLES[held_style(ctx.game, ctx.seat) if self.fixed else drawn]

    def __repr__(self) -> str:
        return f"StyledBidder(fixed={self.fixed}, styles={STYLES})"


Situation = tuple[int, int, int, bool]


def situation(ctx: BidContext, two: bool = False) -> Situation | None:
    """What the answer may depend on, or None where he has none to give: his
    ceiling (27 for anything under 32), his trumps (3, 4, 5 for more), whether
    the least raise is 31 or more than that (32), and whether his partner has
    had his turn. With `two`, also his two trumps over a 30: (price, 2, 31, turn)."""
    if ctx.high_seat < 0 or ctx.high_seat % 2 == ctx.seat % 2 or not ONE_MARK > ctx.high_bid:
        return None
    best, spoken = suit(ctx.hand), ctx.bids[(ctx.seat + 2) % 4] >= 0
    if best is None:
        call = two_trumps(ctx.hand) if two and ctx.high_bid == MIN_BID else None
        return (call.bid_ceiling, 2, MIN_BID + 1, spoken) if call and call.bid_ceiling > MIN_BID else None
    return max(27, best.bid_ceiling), min(5, best.trump_count), min(32, ctx.high_bid + 1), spoken


KEYS = ("ceiling", "trumps", "raise", "partner has bid")


class Answers:
    """`total[situation][k]`: summed marks of raising over passing against style `NAMES[k]`."""

    def __init__(self, total: dict[tuple, list[float]]):
        self.total = total

    @classmethod
    def load(cls, path: Path = ANSWERS, keys: tuple[str, ...] = KEYS) -> "Answers":
        rows = json.loads(path.read_text())["situations"]
        return cls({tuple(r[k] for k in keys): r["total"] for r in rows})

    def __or__(self, other: "Answers") -> "Answers":
        return Answers(self.total | other.total)

    def gain(self, where: tuple, pi) -> float:
        """The total under belief `pi`: 0 for a situation never met."""
        return sum(p * t for p, t in zip(pi, self.total.get(where, (0.0,) * len(NAMES))))

    def raises(self, where: tuple, pi) -> bool:
        return self.gain(where, pi) > 0


class Memory:
    """What a regular believes about each seat's style, by one of `BELIEFS`.
    `act(name, hand, target)` is the bid a bidder of style `name` makes, or PASS."""

    def __init__(self, belief: str, act: Callable[[str, tuple[int, ...], int], int]):
        if belief not in BELIEFS:
            raise ValueError(f"belief is one of {BELIEFS}, not {belief}")
        self.belief, self.act = belief, act
        self.held: dict[tuple[Game, int], list[float]] = {}

    def believes(self, game: Game, seat: int) -> list[float]:
        """His belief about `seat`'s style, over `NAMES`."""
        if self.belief == "learned" and (game, seat) in self.held:
            return self.held[game, seat]
        if self.belief == "known":
            return [float(c == held_style(game, seat)) for c in NAMES]
        if self.belief == "chance":
            guess = random.Random(hash((*game, seat, 0xC4A2CE))).choice(NAMES)
            return [float(c == guess) for c in NAMES]
        return [1 / len(NAMES)] * len(NAMES)

    def observe(self, game: Game, hand: HandRecord) -> None:
        """A finished hand: every tile is face up. A shaker forced to open tells nothing."""
        for seat, action, target in turns(hand.bids, hand.dealer):
            if target is None or (hand.forced and seat == hand.dealer):
                continue
            dealt = tuple(t for s, t in hand.plays if s == seat)
            pi = self.held.get((game, seat), [1 / len(NAMES)] * len(NAMES))
            post = [p * (TREMBLE / 2 + (1 - TREMBLE) * (self.act(name, dealt, target) == action))
                    for p, name in zip(pi, NAMES)]
            self.held[game, seat] = [p / sum(post) for p in post]


def styled_act(name: str, hand: tuple[int, ...], target: int) -> int:
    return target if bids(hand, STYLES[name], target) else PASS


class RespondingBidder(PlainBidder):
    """The regular who answers the standing bidder's style (see the module docstring);
    with `two`, on two trumps as well."""

    def __init__(self, belief: str, answers: Answers | None = None, two: bool = False):
        self.memory, self.two = Memory(belief, styled_act), two
        self.answers = answers or (Answers.load() | Answers.load(TWO_ANSWERS) if two else Answers.load())
        self.remembers = belief == "learned"

    def bid(self, ctx: BidContext, rng: random.Random) -> int:
        where = situation(ctx, self.two)
        if where is None:
            return super().bid(ctx, rng)
        return ctx.high_bid + 1 if self.answers.raises(where, self.memory.believes(ctx.game, ctx.high_seat)) else PASS

    def observe(self, game: Game, hand: HandRecord) -> None:
        self.memory.observe(game, hand)

    def __repr__(self) -> str:
        return f"RespondingBidder(belief={self.memory.belief}{', two trumps' if self.two else ''})"
