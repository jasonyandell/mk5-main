# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: MIT
"""Run with pytest after npm test builds zeb/pkg. Compare through the public WASM API."""
from collections import Counter
from functools import cache
from itertools import product
import json
from math import comb, sqrt
from pathlib import Path
import random
import subprocess

TILES = [(low, high) for high in range(7) for low in range(high + 1)]
TRIALS = 10_000
DIST = [abs(sum(pair) - 7) for pair in TILES]
REFERENCES = [
    ("44 41 33 31 22 61 63", .4546),
    ("62 53 61 33 22 21 51", .6185),
    ("43 42 52 40 63 53 66", .4943),
    ("61 62 55 60 30 63 53", .6160),
]


def exact(hand):
    """Fill from farthest down. Each seat must cover the bidder's far tail."""
    own = Counter(DIST[t] for t in hand)
    pool = Counter(DIST) - own

    @cache
    def count(d, spaces):
        if d < 0:
            return int(spaces == (0, 0, 0))
        cap = sum(own[x] for x in range(d))
        total = 0
        choices = [range(max(0, s - pool[d]), min(s, cap) + 1) for s in spaces]
        for left in product(*choices):
            if sum(spaces) - sum(left) != pool[d]:
                continue
            a, b, _ = (s - r for s, r in zip(spaces, left))
            total += comb(pool[d], a) * comb(pool[d] - a, b) * count(d - 1, tuple(sorted(left)))
        return total

    return count(7, (7, 7, 7)) / (comb(21, 7) * comb(14, 7))


def simulate(hand, rng):
    pool = sorted(set(range(28)) - set(hand))
    lead = sorted(DIST[t] for t in hand)
    wins = 0
    for _ in range(TRIALS):
        rng.shuffle(pool)
        seats = [sorted(DIST[t] for t in pool[i : i + 7]) for i in (0, 7, 14)]
        # Equal-distance choices are interchangeable. First minimum wins.
        wins += all(trick.index(min(trick)) == 0 for trick in zip(lead, *seats))
    return wins / TRIALS


def test_sevens():
    rng = random.Random(258)
    hands = [
        [TILES.index((int(lo), int(hi))) for hi, lo in tiles.split()]
        for tiles, _ in REFERENCES
    ]
    hands.extend(rng.sample(range(28), 7) for _ in range(96))
    js = """
        import {readFileSync} from 'node:fs';
        import {initSync, sevens} from './index.js';
        initSync({module: readFileSync('./pkg/zeb_bg.wasm')});
        console.log(JSON.stringify(JSON.parse(readFileSync(0, 'utf8')).map(sevens)));
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", js], cwd=Path(__file__).resolve().parents[1],
        input=json.dumps(hands), text=True, capture_output=True, check=True,
    )
    probabilities = json.loads(result.stdout)
    assert [round(p, 4) for p in probabilities[:4]] == [p for _, p in REFERENCES]
    for hand, p in zip(hands, probabilities, strict=True):
        assert p == exact(hand), hand
        observed = simulate(hand, rng)
        assert abs(observed - p) <= 6 * sqrt(p * (1 - p) / TRIALS) + .001, (hand, p, observed)
