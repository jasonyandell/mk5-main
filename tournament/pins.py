# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0
"""Source pins: a participant plays only on the sources it was pinned to, or on a reviewed equal.

A participant record is immutable, and the files it pins are shared, so an edit that no pinned
player reads would otherwise retire them all (#262). SAME_PLAY names, for one exact version of a
file, the earlier versions on which every participant that pins them plays the same game, and why.
Both hashes are exact: the next edit of the file fails closed until someone reads the diff and
moves the entry. An edit that changes any pinned player's play drops the old hash instead, and
that player gets a new id.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# path: (the version reviewed, {pinned version: why play is the same})
SAME_PLAY: dict[str, tuple[str, dict[str, str]]] = {
    "arena/hand_metrics.py": (
        "668268f3c063088c0288eb5393a309895bb4ec0eeba2bf1a5e2e216ee6432dd9",
        {
            # 176ba184
            "7f086ffd461e63ac3b7505a2c0306babfcf094e0b243cfc597a90aaeaaf6e4c2":
                "stops 521 more hands of menu_choice at 30, which only MenuBidder reads (roster 0264)",
            # 3380ca51
            "80e512fd373ccf5573ca8df51ecc0ec30db41cbd17c6f37030242d2c51af2c52":
                "stops 35 hands of menu_choice at 30, which only MenuBidder reads (roster 0225)",
            # 25cdffc0
            "2a02ef6d55ff0cd0c9379a3d5ba55f62b42c665b596ddef3c704c0bb96f8b64f":
                "changes menu_choice, which no pinned player reads (roster 0167)",
            # deb7c803
            "8622d98bd5b5655b6ee000dabe15bc74c5970b30432c30f2eabd113d2bf804d2":
                "adds two_trump_choice and calls it in menu_choice, which only MenuBidder reads (roster 0159)",
            # 08c45eac
            "89dc6c76b7892ef32e62d1cfc47b53fc89afb756910c0a2bbea5c2c8f37641f3":
                "adds ch9_doubles_loss and FIVE_FIVE, and changes menu_choice, which only MenuBidder reads (#230, #269)",
            # 325fc8ed
            "d7241a250f43303b4f6f52bbde21928588b961e6269036705541176236fa1a15":
                "changes menu_choice, which only MenuBidder reads; best_trump is untouched (#269)",
        }),
    "arena/auction.py": (
        "fc90d1ba081617bf2d1402c316ea268b037345d90a75e14e5fee5a3952462e4f",
        {
            # fcc4e873
            "7ab3f9cf368fdf979f99fbf9d4ae3b5036472a306330fd4f7cf5d6ae0f2949fe":
                "names the game in BidContext, which only RespondingBidder reads; 4,499 hands replay alike (roster 0290)",
            # fac58fbd
            "fd5b5abc663ed0c906eed95f3736821de3e6013bdbe2739cdd1c3ad59bdc12ab":
                "the declaration guard also lets 10 through, which no pinned bidder declares (#255)",
        }),
    "forge/oracle/tables.py": (
        "c0e63703c29956782439567ff37c807a96964f85936b322f236695f22eb6557d",
        {
            # 2ab1a825
            "fd4d2d7b618ae5a189fdf9a7693c8177a6e355c8fe0bf3b2f820092a6fefd268":
                "adds declaration 10; every table entry for 0..9 compared equal (#255)",
        }),
    "tournament/gus_seat.py": (
        "eed5db33cb7c8fc46f08104257fad17a31f811eb6df21503a4c46628abfc9407",
        {
            # 08c45eac
            "8b3ebb31bc9712db88c9a6cba267629a503d54819afd3faf56e271256587b5cd":
                "verify_sources moved to tournament/pins.py",
        }),
    "tournament/seats.py": (
        "702f80d8b73a65d2d72943bb134536f6119418f261b11a7deb4d731ec7689162",
        {
            # ecd610b7
            "46c710a7e2a1cf693d819a8d60f0832a45bf2513c574b633e025f6692121ff43":
                "adds the adaptive seat, which only a retire_unraised_bait config selects, and walt1-binary",
            # 7eec74c0
            "0395820a8c828b81da76338eed5bf250bd6d45f4d2c0ae8f4f5df51e1173d94d":
                "adds the walt1-binary branch",
            # 89640531
            "6b96616b9df9ed6de65b50ea76e86222de1ae9641befd88ed6db1f8fa471b381":
                "adds the adaptive seat, which only a retire_unraised_bait config selects",
        }),
    "tournament/faceoff.py": (
        "3f6b8ba516b9760788535711d2f100f0422b7303f8a7b2115b9dca82c8b93b86",
        {
            # 08c45eac
            "db6a8045a961181a9a4f1112834e12e7cff64cb7b7d413a0394df2b6f527208a":
                "one record folder per claim day; restore_auction, which only the adaptive seat defines",
            # 06abe213
            "1d3b8ed174732a8ccf012feab3f6a9a24e22b09047d8abfe7e60201854486c1f":
                "restore_auction on resume, which only the adaptive seat defines",
        }),
    "tournament/walt1_seat.py": (
        "fa2b26da2bd8f48e7e387a038f3f90d51f0d03504b2d390c144748849d00c670",
        {
            # 89640531
            "8d13f6ab6a488b1f59368f78f1cd7ae02a57ff57b9de3c5c7f086807b4427357":
                "its source check moved to tournament/pins.py",
        }),
}


def same_play(path: str, pinned: str, have: str) -> bool:
    reviewed, earlier = SAME_PLAY.get(path, (None, {}))
    return have == pinned or (have == reviewed and pinned in earlier)


def verify_sources(pin: dict) -> None:
    for path, pinned in pin["source_files"].items():
        have = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if not same_play(path, pinned, have):
            raise RuntimeError(f"bid30 source changed: {path}; use the pinned source commit, "
                               "or review the diff and add it to tournament/pins.py")
