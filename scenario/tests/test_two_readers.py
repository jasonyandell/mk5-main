# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The adapter must feed Gus what his own tokenizer feeds him."""
from types import SimpleNamespace

import numpy as np
import pytest

from scenario.atlas import deal
from scenario.record import empty_record
from scenario.rules import rules_for, tiles_of


def _played(seed: int, decl: int):
    rng, rules, hands, rec, plays = np.random.default_rng(seed), rules_for(decl), list(deal(seed)), empty_record(0), []
    for _ in range(28):
        s = rec.seat
        t = int(rng.choice(list(tiles_of(rules.legal(hands[s] & ~rec.played, rec.led)))))
        plays.append((s, t))
        rec = rec.advance(t, rules)
    return [list(tiles_of(h)) for h in hands], plays


@pytest.mark.parametrize("seed,decl", [(1, 0), (2, 3), (3, 6)])
def test_seat_matches_gus_own_view(monkeypatch, seed, decl):
    torch = pytest.importorskip("torch")
    from gus.eval import clean_deck as g
    from gus.model import tokenize as tk
    from scenario.two_readers import Seat
    hands, plays = _played(seed, decl)
    prior = lambda hands_, decisions, k: plays[:k]
    monkeypatch.setattr(tk, "reconstruct_prior_plays", prior)
    monkeypatch.setattr(g, "reconstruct_prior_plays", prior)
    game = SimpleNamespace(hands=hands, decl_id=decl, decisions=[SimpleNamespace(player=s) for s, _ in plays])
    for j in range(24):
        his, mine = g.Seat(game, j), Seat(plays, j, decl)
        h = np.array([sorted(hands[plays[j][0]])])
        for x, y in zip(his.rows(h), mine.rows(h)):
            assert torch.equal(torch.as_tensor(x), torch.as_tensor(y))
        assert torch.equal(his.voids, mine.voids)
