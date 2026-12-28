# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Static hand metrics for bid evaluation.

A module-grade port of the wave-2.B validated arithmetic in
`w42/bidding_risk_budget_claim_validation/validate_bidding_risk_budget.py`
(hand_eval). In suit-algebra terms (wiki/topics/suit-algebra-spec.md §2): for a
candidate pip trump t, every non-trump non-double tile in hand is an "off"
whose two sides each expose the unheld count tiles of that side's natural
suit σ_p (excluding tiles called into trump). The bid ceiling proxy is 42
minus the unique exposed count points — Roberson's risk budget.

`test_hand_metrics.py` checks this port against the original hand_eval over
randomized hands.
"""
from __future__ import annotations

from dataclasses import dataclass

from forge.oracle.declarations import DOUBLES_TRUMP, NOTRUMP
from forge.oracle.tables import (
    DOMINO_COUNT_POINTS,
    DOMINO_IS_DOUBLE,
    DOMINOES,
    can_follow,
    domino_contains_pip,
    trick_rank,
)

COUNT_TILE_IDS = tuple(i for i, p in enumerate(DOMINO_COUNT_POINTS) if p > 0)
PIP_TRUMPS = tuple(range(7))


@dataclass(frozen=True)
class TrumpEval:
    """Static evaluation of one hand under one candidate pip trump."""

    trump: int
    trump_count: int
    has_trump_double: bool
    held_count_points: int
    unique_exposed_points: int

    @property
    def bid_ceiling(self) -> int:
        """42 minus the count points our offs expose — the risk budget."""
        return 42 - self.unique_exposed_points


def evaluate_trump(hand: tuple[int, ...], trump: int) -> TrumpEval:
    """Evaluate `hand` as if `trump` (a pip 0-6) were declared."""
    hand_set = frozenset(hand)
    trump_double = trump * (trump + 3) // 2  # id of the (trump, trump) tile

    trump_count = sum(1 for d in hand if domino_contains_pip(d, trump))
    offs = [
        d for d in hand
        if not domino_contains_pip(d, trump) and not DOMINO_IS_DOUBLE[d]
    ]

    exposed: set[int] = set()
    for off in offs:
        for side in DOMINOES[off]:
            for count_id in COUNT_TILE_IDS:
                if count_id in hand_set:
                    continue
                if domino_contains_pip(count_id, trump):
                    continue
                if domino_contains_pip(count_id, side):
                    exposed.add(count_id)

    return TrumpEval(
        trump=trump,
        trump_count=trump_count,
        has_trump_double=trump_double in hand_set,
        held_count_points=sum(DOMINO_COUNT_POINTS[d] for d in hand),
        unique_exposed_points=sum(DOMINO_COUNT_POINTS[d] for d in exposed),
    )


def best_trump(hand: tuple[int, ...], min_trumps: int = 0) -> TrumpEval | None:
    """The strongest pip-trump evaluation, or None if no trump reaches
    `min_trumps` tiles. Ordered by risk budget, then trump length, then the
    trump double, then held count; pip value breaks remaining ties."""
    candidates = [
        e for e in (evaluate_trump(hand, t) for t in PIP_TRUMPS)
        if e.trump_count >= min_trumps
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda e: (
            e.bid_ceiling,
            e.trump_count,
            e.has_trump_double,
            e.held_count_points,
            e.trump,
        ),
    )


# -- The book's Ch. 9 menu: doubles as trumps and no trumps (#155).
#
# Under doubles trump the doubles leave their suits, so every non-double is an
# off and the six-end tops each other suit (W42-p075-b). The book counts what
# such a hand loses by playing its line out (`ch9_doubles_loss`). Under no trump
# nothing is trump and each double tops its own suit (W42-p079-d), so an off's
# side exposes nothing when the viewer holds that suit's double
# (`no_trump_ceiling`). The pip arithmetic is the arena's, unchanged, and is not
# in the same currency as either: see `menu_choice`.

SIX_SIX = DOMINOES.index((6, 6))
FIVE_FIVE = DOMINOES.index((5, 5))
SIX_FIVE = DOMINOES.index((6, 5))
SIX_FOUR = DOMINOES.index((6, 4))
# An off high in a four, five or six suit (W42-p078-b): both pips 4 or more.
HIGH_OFFS = frozenset(i for i, (h, l) in enumerate(DOMINOES) if h != l and l >= 4)
LOST_TRUMP_COUNT = 5  # the count the 6-6 takes when he lacks it: "5-10" (W42-p080)
POINT_BID = 30  # the least bid
CH9_MAX_LOSS = 42 - POINT_BID  # the most a bid of 30 can lose
TWO_TRUMP_ONE_OFF_BID = 36  # "35 or 36" on two trumps and one off (W42 p. 92)
TWO_TRUMP_TWO_OFF_BID = 30  # "no more than 30" with a second off (W42 p. 94)
TWO_TRUMP_MIN_DOUBLES = 5  # with so many, two trumps go before doubles priced at 30 (roster 0167)
CH9_MIN_DOUBLES = 4  # "usually four or five" doubles (W42-p075-b); evaluate at four (W42-p079-a)


def no_trump_ceiling(hand: tuple[int, ...]) -> int:
    """42 minus the count points exposed under no trump: each off's side p
    exposes the unheld count tiles of suit p, unless the viewer holds suit
    p's double."""
    hand_set = frozenset(hand)
    exposed: set[int] = set()
    for off in (d for d in hand if not DOMINO_IS_DOUBLE[d]):
        for side in DOMINOES[off]:
            if side * (side + 3) // 2 in hand_set:  # the double tops its suit
                continue
            exposed.update(
                c for c in COUNT_TILE_IDS
                if c not in hand_set
                and domino_contains_pip(c, side)
            )
    return 42 - sum(DOMINO_COUNT_POINTS[d] for d in exposed)


def _doubles_off_is_safe(off: int, hand: frozenset[int]) -> bool:
    """An off the bidder can lead under doubles trump without losing it. It
    leads its high pip, and it is safe when:

    - he holds every tile of that suit above it (Hand 23's 5-4 behind the 6-5);
    - it is a six and he holds the 6-5, which goes first and draws the sixes
      (Hand 23's 6-1, W42-p077);
    - it is the 6-4, another off leads fives and so draws the 6-5, and he holds
      the 6-6, so no trump is lost first (Hand 24, W42-p079). Without the 6-6
      the book counts the 6-4 lost (Hand 26, its Ch. 11)."""
    lead = DOMINOES[off][0]
    above = (t for t in range(len(DOMINOES)) if can_follow(t, lead, DOUBLES_TRUMP)
             and trick_rank(t, lead, DOUBLES_TRUMP) > trick_rank(off, lead, DOUBLES_TRUMP))
    return (all(t in hand for t in above)
            or (lead == 6 and SIX_FIVE in hand)
            or (off == SIX_FOUR and SIX_SIX in hand
                and any(DOMINOES[t][0] == 5 and not DOMINO_IS_DOUBLE[t] for t in hand)))


def ch9_doubles_loss(hand: tuple[int, ...]) -> int:
    """What a doubles-trump hand still loses, in points, after the book has
    played its line out (W42 pp. 76-81):

    - trumps: a trick and a five without the 6-6 (the book fears 5 to 10 points
      on it, W42-p080; we charge the least), a trick and its ten without the 5-5;
    - each off that is not safe to lead: a trick, its own count, and the unheld
      count of the suit it leads, each count tile once. The 6-4 is no risk to a
      holder of the 6-5, whose lead draws it (Hand 23).

    Before the line is played the book's surface count is higher (22 and 23
    points on Hands 23 and 24) and would leave both in their pip suits; the book
    calls doubles on the line. This count gives 11 and 12, the book's bids of 31
    and 30, and 18 and 23 on Hands 25 and 26, where it declares otherwise. The
    safe offs, and pricing an off by the suit it leads, are our reading."""
    held = frozenset(hand)
    lost = [d for d in hand if not DOMINO_IS_DOUBLE[d] and not _doubles_off_is_safe(d, held)]
    leads = {DOMINOES[o][0] for o in lost}
    risked = [c for c in COUNT_TILE_IDS if c in lost or (
        c not in held and not DOMINO_IS_DOUBLE[c] and leads & set(DOMINOES[c])
        and not (c == SIX_FOUR and SIX_FIVE in held))]
    trumps = (0 if SIX_SIX in held else 1 + LOST_TRUMP_COUNT) + (0 if FIVE_FIVE in held else 1 + DOMINO_COUNT_POINTS[FIVE_FIVE])
    return trumps + len(lost) + sum(DOMINO_COUNT_POINTS[c] for c in risked)


@dataclass(frozen=True)
class MenuEval:
    """The declaration a hand calls from the full menu, and its risk budget."""

    decl: int
    bid_ceiling: int


def two_trump_choice(hand: tuple[int, ...]) -> MenuEval | None:
    """The book's two-trump call (W42 pp. 91-95, Hands 26 and 27), or None: a
    pip suit of exactly two, its two highest, beside enough doubles to leave
    one off or two.

    - An off costs its trick, its own count, and each count tile in either of
      its suits that is not his, not trump, and not drawn by both its doubles
      (Hand 26's 3-2, with the 3-3 and 2-2 led; its 5-0 is the count at risk).
    - One off or none is led last, after the trumps and the doubles. The bid is
      42 less the cost, at most 36.
    - Two offs: one is led first, so it must be a straight off (its own double
      not his) that loses no count, and the other sits behind its double. The
      trump trick the book fears there costs a trick and a five at least. The
      bid is 30.

    A hand that loses more than 12 is no call. Pricing the offs by the count
    no pair of doubles draws, and the 36 with no off, are our reading."""
    held = frozenset(hand)
    best = None
    for t in PIP_TRUMPS:
        trumps = [d for d in hand if domino_contains_pip(d, t)]
        top_two = {DOMINOES.index((t, t)), DOMINOES.index((6, t) if t < 6 else (6, 5))}
        offs = [d for d in hand if not DOMINO_IS_DOUBLE[d] and not domino_contains_pip(d, t)]
        if set(trumps) != top_two or len(offs) > 2:
            continue

        def has_double(p: int) -> bool:
            return DOMINOES.index((p, p)) in held

        def called(pips: tuple[int, ...]) -> set[int]:
            return {c for c in COUNT_TILE_IDS if c not in held and not domino_contains_pip(c, t)
                    and any(domino_contains_pip(c, p) for p in pips)}

        drawn = {c for c in COUNT_TILE_IDS if all(has_double(p) for p in DOMINOES[c])}
        lost = {o for o in offs if DOMINO_COUNT_POINTS[o]}.union(*(called(DOMINOES[o]) - drawn for o in offs))
        loss = len(offs) + sum(DOMINO_COUNT_POINTS[c] for c in lost)
        bid = TWO_TRUMP_ONE_OFF_BID
        if len(offs) == 2:
            straight = [o for o in offs if not has_double(DOMINOES[o][0])]
            if len(straight) != 1 or DOMINO_COUNT_POINTS[straight[0]] or called(DOMINOES[straight[0]][:1]):
                continue
            loss += 1 + LOST_TRUMP_COUNT
            bid = TWO_TRUMP_TWO_OFF_BID
        if loss <= CH9_MAX_LOSS and (best is None or loss <= best[0]):  # a tie to the higher pip
            best = loss, MenuEval(t, min(bid, 42 - loss))
    return None if best is None else best[1]


def menu_choice(hand: tuple[int, ...], min_trumps: int = 3) -> MenuEval | None:
    """The book's Ch. 9 choice over all nine declarations, or None where
    the hand would bid no suit (a pip suit short of `min_trumps` and no Ch.
    9 declaration). Below four doubles it is exactly the arena's pip choice
    (`best_trump`). From four doubles (W42-p075-b, W42-p079-a):

    - no trump when the hand holds neither the highest double nor a high
      off (W42-p080-a) and no trump prices above every pip suit that
      reaches `min_trumps` (the book bids such a hand in a suit when it
      has one: Hands 2, 13);
    - doubles trump when there is no pip trump (one reaching `min_trumps`) or
      it leaves a high off, a four, five or six (W42-p078-b: the off that
      makes normal trumps too risky), and the hand played out loses few enough
      points to make 30 (`ch9_doubles_loss`; Hands 23, 24). The bid is 42 less
      that loss. It is not compared with the pip price: the arena's count
      gives Hand 24's aces 42 where the book's gives 25;
    - two trumps (`two_trump_choice`) when the hand cannot bid 30 any other way
      (Hands 26, 27), and from five doubles also when doubles price at exactly
      30. There the two trumps made 9 more contracts in 100; with four doubles
      priced at 30, doubles made 6 more (wiki book-doubles-at-30-2026-12-27).
      Two trumps stop at 30, whatever their price: over a standing bid,
      passing was worth more marks (wiki book-two-trumps-at-their-bid-2026-12-27,
      book-two-trumps-under-30-2026-12-27);
    - else the pip trump.
    """
    pip = best_trump(hand, min_trumps)
    pip_ceiling = pip.bid_ceiling if pip is not None else None
    doubles = sum(1 for d in hand if DOMINO_IS_DOUBLE[d])
    if doubles >= CH9_MIN_DOUBLES:
        two = two_trump_choice(hand)
        two = two and MenuEval(two.decl, POINT_BID)
        high_offs = [d for d in hand if d in HIGH_OFFS]
        if SIX_SIX not in hand and not high_offs:
            nt = no_trump_ceiling(hand)
            if pip_ceiling is None or nt > pip_ceiling:
                return two if two and nt < POINT_BID else MenuEval(NOTRUMP, nt)
        weighed = pip is None or any(not domino_contains_pip(d, pip.trump) for d in high_offs)
        if weighed and (loss := ch9_doubles_loss(hand)) <= CH9_MAX_LOSS:
            if two and loss == CH9_MAX_LOSS and doubles >= TWO_TRUMP_MIN_DOUBLES:
                return two
            return MenuEval(DOUBLES_TRUMP, 42 - loss)
        if pip is None:
            return two
    return None if pip is None else MenuEval(pip.trump, pip.bid_ceiling)
