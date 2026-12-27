"""`singleton_lead_to_void` — the first encoded book strategy.

The book plan, in one sentence: *when you hold a lone domino of an off-suit and
real trump, lead the singleton to make yourself void in that suit, then ruff the
suit when it comes back.* This is the multi-step tactic Lens v1 structurally
could not measure (see `[[book-strategy-player]]`), and the first re-test of the
contradicted Wave-2.C void-creation result (`[[w42-bookval-v1-wave2-void-creation]]`)
at a *multi-step* abstraction rather than a one-step utility.

The whole tactic is encoded as one `Strategy` with a two-phase private plan:

  Phase 1 (fresh recognition → `commit_recognition` → `next_action`)
    Recognize when I am leading, hold *exactly one* non-trump domino of some
    suit ``S``, and hold meaningful trump. Lead that singleton; commit
    ``state="led_singleton"`` / ``void_suit=S`` and publish ``facts.void_suits``.

  Phase 2 (active continuation → `next_action`)
    While the plan is active, watch for *someone else* leading suit ``S`` on the
    current trick. When that happens and I can win the trick with a trump, ruff
    with the **lowest winning trump** (preserving my high trumps). Otherwise bail
    to the fallback (the plan stays active until it retires).

Retirement (`plan_done`)
    The plan retires when I have trumped, when the hand is over, or when suit
    ``S`` was led on a *completed* trick I could not follow (the ruff window
    opened and closed — whether I took it or not).

Purity / dependencies
    This module imports only the torch-free pip/suit tables from
    ``forge.oracle`` and never touches ``forge.zeb`` (which pulls in torch). The
    handful of game-state projections it needs (current seat, remaining slots)
    are recomputed locally from the immutable ``ZebGameState`` fields.

Caveat (faithful to the book, not to optimal play): "someone else leads S" is
read literally as *any* seat other than mine — the encoded plan will overtrump a
partner who is already winning. That is a deliberate property of the *measured*
tactic; refining it to opponents-only is a separate strategy, not a fix here.
"""
from __future__ import annotations

from dataclasses import dataclass

from forge.oracle.declarations import has_trump_power
from forge.oracle.tables import (
    DOMINO_COUNT_POINTS,
    DOMINO_SUM,
    can_follow,
    domino_contains_pip,
    is_in_called_suit,
    led_suit_for_lead_domino,
    trick_rank,
)

from ..core import Action, DeltaPlanState, PlanState
from ..facts import SetFact

# Plan lifecycle states (private to this strategy's namespace).
_RECOGNIZED = "recognized"        # committed, singleton not yet led
_LED_SINGLETON = "led_singleton"  # singleton led; void established; watching for S
_TRUMPED = "trumped"              # ruff executed; plan complete

# A plan only arms if I hold at least this many trumps — a lone trump is not
# "meaningful" (I would have nothing left to ruff with after recognition).
MEANINGFUL_TRUMP_MIN = 2

# Arbitration priorities (library convention from `[[book-strategy-player]]`):
# a fresh recognition is low so committed plans are not flipped by newcomers; an
# active plan that wants to act *now* is high; an active plan merely waiting is
# low so it never starves a genuinely-acting strategy (it still wins when alone).
PRIORITY_FRESH = 5.0
PRIORITY_ACT_NOW = 20.0
PRIORITY_WAITING = 1.0


# ---------------------------------------------------------------------------
# Pure hand-inspection helpers (torch-free; operate on ZebGameState fields)
# ---------------------------------------------------------------------------

def _seat_to_act(gs) -> int:
    """The seat whose turn it is — i.e. "me" inside this decision."""
    return (gs.trick_leader + len(gs.current_trick)) % 4


def _remaining_slots(gs, seat: int) -> list[int]:
    """Slot indices of `seat`'s dominoes not yet played."""
    return [i for i, d in enumerate(gs.hands[seat]) if d not in gs.played]


def _is_trump(domino_id: int, decl_id: int) -> bool:
    return has_trump_power(decl_id) and is_in_called_suit(domino_id, decl_id)


def _trump_count(gs, seat: int, decl_id: int) -> int:
    return sum(
        1 for i in _remaining_slots(gs, seat) if _is_trump(gs.hands[seat][i], decl_id)
    )


@dataclass(frozen=True)
class _SingletonLead:
    """A chosen void-creation lead: void suit, the singleton, and its slot."""

    void_suit: int
    slot: int
    domino_id: int


def _find_singleton_lead(gs, seat: int, decl_id: int) -> _SingletonLead | None:
    """Pick the best non-trump singleton to lead, or None if none qualifies.

    A pip ``S`` qualifies when exactly one of my remaining *non-trump* dominoes
    contains ``S`` (leading it makes me void in ``S``). Among qualifying
    ``(S, domino)`` pairs we lead the cheapest, lowest singleton — key
    ``(count_points, pip_sum, domino_id, -S)`` — discarding as little value as
    possible and preferring a higher void suit on ties (higher pips are led as a
    suit more often, so the ruff window opens more readily).
    """
    slots = _remaining_slots(gs, seat)
    non_trump = [s for s in slots if not _is_trump(gs.hands[seat][s], decl_id)]

    best: _SingletonLead | None = None
    best_key: tuple | None = None
    for pip in range(7):
        holders = [s for s in non_trump if domino_contains_pip(gs.hands[seat][s], pip)]
        if len(holders) != 1:
            continue
        slot = holders[0]
        dom = gs.hands[seat][slot]
        key = (DOMINO_COUNT_POINTS[dom], DOMINO_SUM[dom], dom, -pip)
        if best_key is None or key < best_key:
            best_key = key
            best = _SingletonLead(void_suit=pip, slot=slot, domino_id=dom)
    return best


def _best_rank_in_trick(gs) -> int:
    """Highest trick rank currently in the (non-empty) current trick."""
    led_suit = led_suit_for_lead_domino(gs.current_trick[0], gs.decl_id)
    return max(trick_rank(d, led_suit, gs.decl_id) for d in gs.current_trick)


def _lowest_winning_trump_slot(gs, seat: int, void_suit: int) -> int | None:
    """Slot of the lowest trump that wins the current trick, when S was led.

    Returns None unless: the current trick's led suit is exactly ``void_suit``,
    I genuinely cannot follow it (the void holds), and I hold a trump whose rank
    beats the best card already in the trick. Among winning trumps the lowest
    rank is chosen so high trumps are preserved.
    """
    if not gs.current_trick:
        return None
    if led_suit_for_lead_domino(gs.current_trick[0], gs.decl_id) != void_suit:
        return None

    slots = _remaining_slots(gs, seat)
    # The void must actually hold — never claim a ruff while able to follow.
    if any(can_follow(gs.hands[seat][s], void_suit, gs.decl_id) for s in slots):
        return None

    best_in_trick = _best_rank_in_trick(gs)
    winning: list[tuple[int, int]] = []  # (rank, slot)
    led_suit = led_suit_for_lead_domino(gs.current_trick[0], gs.decl_id)
    for s in slots:
        dom = gs.hands[seat][s]
        if not _is_trump(dom, gs.decl_id):
            continue
        rank = trick_rank(dom, led_suit, gs.decl_id)
        if rank > best_in_trick:
            winning.append((rank, s))
    if not winning:
        return None
    winning.sort()  # lowest winning rank first; preserve high trumps
    return winning[0][1]


def _void_suit_led_and_missed(gs, seat: int, void_suit: int) -> bool:
    """True if S was led on a *completed* trick this seat could not follow.

    Scans resolved tricks (groups of four in ``play_history``). A trick counts
    as a closed ruff window when its leader's domino makes ``void_suit`` the led
    suit and my play in it did not follow that suit (I was void). The current,
    in-flight trick is excluded — that is where Phase 2 still acts.
    """
    history = gs.play_history
    n_complete = len(history) // 4
    for t in range(n_complete):
        trick = history[4 * t:4 * t + 4]
        leader_domino = trick[0][1]
        if led_suit_for_lead_domino(leader_domino, gs.decl_id) != void_suit:
            continue
        for player, domino in trick:
            if player == seat and not can_follow(domino, void_suit, gs.decl_id):
                return True
    return False


# ---------------------------------------------------------------------------
# The strategy
# ---------------------------------------------------------------------------

class SingletonLeadToVoid:
    """Lead a lone off-suit to create a void, then ruff that suit (book tactic)."""

    name = "singleton_lead_to_void"
    version = "1.0.0"

    # -- recognition (Phase 1) --------------------------------------------

    def applies_to(self, gs, ps: PlanState) -> bool:
        if gs.current_trick:  # only fires when I am leading a trick
            return False
        seat = _seat_to_act(gs)
        if _trump_count(gs, seat, gs.decl_id) < MEANINGFUL_TRUMP_MIN:
            return False
        return _find_singleton_lead(gs, seat, gs.decl_id) is not None

    def commit_recognition(self, gs, ps: PlanState) -> DeltaPlanState:
        seat = _seat_to_act(gs)
        lead = _find_singleton_lead(gs, seat, gs.decl_id)
        assert lead is not None  # guarded by applies_to
        plan = {
            "state": _RECOGNIZED,
            "void_suit": lead.void_suit,
            "lead_slot": lead.slot,
            "lead_domino": lead.domino_id,
            "seat": seat,
        }
        return DeltaPlanState(active_plans={self.name: plan})

    # -- arbitration ------------------------------------------------------

    def priority(self, gs, ps: PlanState) -> float:
        plan = ps.active_plans.get(self.name)
        if plan is None:
            return PRIORITY_FRESH
        if plan["state"] == _RECOGNIZED:
            return PRIORITY_ACT_NOW
        if plan["state"] == _LED_SINGLETON and (
            _lowest_winning_trump_slot(gs, plan["seat"], plan["void_suit"]) is not None
        ):
            return PRIORITY_ACT_NOW
        return PRIORITY_WAITING

    # -- execution (Phase 1 lead, Phase 2 ruff) ---------------------------

    def next_action(self, gs, ps: PlanState) -> tuple[Action | None, DeltaPlanState]:
        plan = ps.active_plans.get(self.name)
        if plan is None:  # defensive: never called fresh without a commit
            return None, DeltaPlanState()

        if plan["state"] == _RECOGNIZED:
            led = {**plan, "state": _LED_SINGLETON}
            delta = DeltaPlanState(
                active_plans={self.name: led},
                facts={"void_suits": SetFact({plan["void_suit"]})},
            )
            return plan["lead_slot"], delta

        if plan["state"] == _LED_SINGLETON:
            slot = _lowest_winning_trump_slot(gs, plan["seat"], plan["void_suit"])
            if slot is None:
                return None, DeltaPlanState()  # wait; plan stays active
            ruffed = {**plan, "state": _TRUMPED}
            return slot, DeltaPlanState(active_plans={self.name: ruffed})

        return None, DeltaPlanState()  # _TRUMPED — plan_done retires it

    # -- retirement -------------------------------------------------------

    def plan_done(self, gs, ps: PlanState) -> bool:
        plan = ps.active_plans.get(self.name)
        if plan is None:
            return False
        if len(gs.played) == 28:  # hand over (all dominoes played)
            return True
        if plan["state"] == _TRUMPED:
            return True
        return _void_suit_led_and_missed(gs, plan["seat"], plan["void_suit"])
