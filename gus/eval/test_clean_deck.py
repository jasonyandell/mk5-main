"""The reader of plays must see exactly what each seat saw, for the hand it really held."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from forge.oracle.tables import can_follow, led_suit_for_lead_domino, resolve_trick
from gus.eval.clean_deck import N_DOMINOES, Seat, hands_of, interval, seat_counts
from gus.model.tokenize import tokenize_decision


def random_game(seed: int, decl: int) -> SimpleNamespace:
    """A legal hand of 42 played at random, in the shape the corpus stores."""
    rng = np.random.default_rng(seed)
    hands = np.sort(rng.permutation(N_DOMINOES).reshape(4, 7), axis=1)
    left, player, decisions, trick = [set(h.tolist()) for h in hands], 0, [], []
    for j in range(28):
        legal = sorted(left[player])
        if j % 4:
            led = led_suit_for_lead_domino(trick[0], decl)
            legal = [t for t in legal if can_follow(t, led, decl)] or legal
        tile = int(rng.choice(legal))
        mask = torch.tensor([int(t) in legal for t in hands[player]])
        decisions.append(SimpleNamespace(player=player, legal_mask=mask,
                                         action_taken=hands[player].tolist().index(tile)))
        left[player].discard(tile)
        trick.append(tile)
        player = (player + 1) % 4
        if len(trick) == 4:
            player = (player + resolve_trick(trick[0], tuple(trick), decl).winner_offset) % 4
            trick = []
    return SimpleNamespace(hands=torch.from_numpy(hands), decl_id=decl, decisions=decisions)


@pytest.mark.parametrize("decl", [0, 3, 6, 7, 9])
def test_a_seat_holding_its_real_hand_sees_the_real_position(decl):
    for seed in range(5):
        game = random_game(seed, decl)
        for j, dec in enumerate(game.decisions):
            hand = game.hands[dec.player].numpy()[None, :]
            tokens, legal, slot = Seat(game, j).rows(hand)
            assert torch.equal(tokens[0], tokenize_decision(game.hands, decl, game.decisions, j)[0])
            assert legal[0].tolist() == dec.legal_mask.tolist()
            assert slot[0] == dec.action_taken


def test_hands_round_trip_through_bitmasks():
    hands = np.sort(np.random.default_rng(0).permuted(np.tile(np.arange(28), (50, 1)), axis=1)[:, :7], axis=1)
    masks = (1 << hands.astype(np.int64)).sum(axis=1)
    assert np.array_equal(hands_of(masks), hands)


def test_seat_counts_weigh_worlds_and_skip_padding():
    worlds = torch.tensor([[[0, -1], [1, -1], [2, -1]], [[1, -1], [0, -1], [2, -1]]])
    counts = seat_counts(worlds, torch.tensor([0.75, 0.25]))
    assert counts[0].tolist() == [0.75, 0.25, 0.0]
    assert counts[2].tolist() == [0.0, 0.0, 1.0]
    assert counts.sum() == 3.0


def test_the_interval_resamples_deals_not_decisions():
    """Copies of a decision inside a deal add no evidence, so they must not narrow the interval."""
    x, deal = np.random.default_rng(1).normal(size=30), np.arange(30)
    once = interval(x, np.ones(30), deal)
    many = interval(np.repeat(x, 9), np.ones(270), np.repeat(deal, 9))
    assert np.allclose(once, many)
