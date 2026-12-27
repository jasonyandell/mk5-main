"""Behavioural tests for the `singleton_lead_to_void` book strategy.

Two scenarios, mirroring the strategy's two phases:

  1. Recognition + Phase-1 lead — a hand with one off-suit singleton and real
     trump: the player must lead the singleton, commit the plan, and publish the
     void fact.
  2. Phase-2 ruff — an opponent leads the void suit and the player holds winning
     trump: the player must ruff with the *lowest* winning trump and the plan
     must complete.

Domino ids are the canonical (high, low) ordering from `forge.oracle.tables`:
id 0=(0,0), 1=(1,0), 2=(1,1), 4=(2,1), 13=(4,3), 14=(4,4), 26=(6,5), 27=(6,6).
With decl_id=6 (sixes trump), the only sixes (27, 26) are the trump.
"""
from __future__ import annotations

from forge.zeb.types import BidState, GamePhase, ZebGameState

from w42.book_strategy_player import BookStrategyPlayer, Lens, PlanState, SetFact
from w42.book_strategy_player.strategies import SingletonLeadToVoid

STRAT = "singleton_lead_to_void"

# Seat 0 holds two trumps (27, 26) and a lone blank (domino 1 = (1,0), the only
# non-trump containing pip 0). The cheapest singleton is the (1,0) → void suit 0.
SEAT0 = (27, 26, 1, 2, 4, 13, 14)
SEAT1 = (0, 3, 5, 6, 7, 8, 9)
SEAT2 = (10, 11, 12, 15, 16, 17, 18)
SEAT3 = (19, 20, 21, 22, 23, 24, 25)
HANDS = (SEAT0, SEAT1, SEAT2, SEAT3)

_BID = BidState(bids=(30, 0, 0, 0), high_bidder=0, high_bid=30)


def _state(*, played, current_trick, trick_leader, play_history=()):
    return ZebGameState(
        hands=HANDS,
        dealer=0,
        phase=GamePhase.PLAYING,
        bid_state=_BID,
        decl_id=6,  # sixes are trump
        bidder=0,
        played=frozenset(played),
        play_history=play_history,
        current_trick=current_trick,
        trick_leader=trick_leader,
        team_points=(0, 0),
    )


def _player():
    return BookStrategyPlayer([SingletonLeadToVoid()], Lens("ev"))


def test_recognizes_and_leads_the_singleton():
    gs = _state(played=(), current_trick=(), trick_leader=0)
    player = _player()

    action, ps, rec = player.choose_action(gs, PlanState(), seat_id=0)

    # Domino 1 = (1,0) sits at slot 2; leading it creates the void in suit 0.
    assert action == 2
    assert rec.chosen_strategy == STRAT
    assert rec.decision_status == "strategy_action"

    plan = ps.active_plans[STRAT]
    assert plan["state"] == "led_singleton"
    assert plan["void_suit"] == 0
    assert plan["seat"] == 0
    assert ps.facts["void_suits"] == SetFact({0})


def test_ruffs_with_lowest_winning_trump_and_completes():
    # Opponent (seat 1) led the 0-0, seats 2 and 3 followed/off; seat 0 acts last,
    # void in suit 0, holding both sixes. The current trick is in flight.
    gs = _state(played=(1, 0, 10, 19), current_trick=(0, 10, 19), trick_leader=1)
    active = PlanState(
        active_plans={
            STRAT: {
                "state": "led_singleton",
                "void_suit": 0,
                "lead_slot": 2,
                "lead_domino": 1,
                "seat": 0,
            }
        },
        facts={"void_suits": SetFact({0})},
    )
    player = _player()

    action, ps, rec = player.choose_action(gs, active, seat_id=0)

    # Both sixes win; the lower (26 = (6,5), slot 1) is chosen — high trump 27 kept.
    assert action == 1
    assert rec.chosen_strategy == STRAT
    assert rec.decision_status == "strategy_action"
    assert ps.active_plans[STRAT]["state"] == "trumped"

    # Plan retires: "trumped successfully".
    assert SingletonLeadToVoid().plan_done(gs, ps) is True


def test_waits_when_void_suit_not_yet_led():
    # Plan active, but the current trick leads suit 1 (the 1-1), not the void
    # suit 0 — the strategy must bail to the fallback and stay active.
    gs = _state(played=(1, 2), current_trick=(2,), trick_leader=1)
    active = PlanState(
        active_plans={
            STRAT: {
                "state": "led_singleton",
                "void_suit": 0,
                "lead_slot": 2,
                "lead_domino": 1,
                "seat": 0,
            }
        },
        facts={"void_suits": SetFact({0})},
    )
    strat = SingletonLeadToVoid()

    # No ruff available → next_action bails, plan persists.
    act, _delta = strat.next_action(gs, active)
    assert act is None
    assert strat.plan_done(gs, active) is False
