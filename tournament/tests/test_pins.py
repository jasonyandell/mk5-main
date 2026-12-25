# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0
"""Reviewed source equivalences admit exactly the versions they name (#262)."""
import hashlib

import pytest

from tournament.pins import ROOT, SAME_PLAY, same_play, verify_sources


@pytest.mark.parametrize("path", SAME_PLAY)
def test_each_review_is_of_the_file_as_it_stands(path):
    """An edit to a reviewed file must be read against every version the entry vouches for."""
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == SAME_PLAY[path][0]


def test_the_canonical_anchor_hand_metrics_pin_plays_again():
    verify_sources({"source_files": {"arena/hand_metrics.py":
        "89dc6c76b7892ef32e62d1cfc47b53fc89afb756910c0a2bbea5c2c8f37641f3"}})


def test_anything_unreviewed_fails_closed():
    path, (reviewed, earlier) = next(iter(SAME_PLAY.items()))
    pinned = next(iter(earlier))
    assert same_play(path, pinned, reviewed) and same_play(path, "a", "a")
    assert not same_play(path, pinned, "0" * 64)      # the file moved on
    assert not same_play(path, "0" * 64, reviewed)    # a version nobody reviewed
    assert not same_play(path, reviewed, pinned)      # never backwards
    assert not same_play("arena/bidders.py", pinned, reviewed)
    with pytest.raises(RuntimeError, match="source changed"):
        verify_sources({"source_files": {path: "0" * 64}})
