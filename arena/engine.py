# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Full-game arena engine: deal → auction → play → score, first to the target.

Each game is a race between absolute team 0 (seats 0/2) and team 1 (seats
1/3): to `marks_to_win` marks (the tournament's game), or, with
`points_to_win`, to that many points settled by the book's rule (Winning 42's
game, to 250; a tie on one hand goes to that hand's bidder). Both tallies are
kept on every hand. `a_team` says which absolute team player A occupies, so
paired halves rotate the seats under identical deal seeds.
Auctions run on CPU at hand boundaries; play decisions run in lockstep
across all live games so GPU play policies see one batch per tick.

The zeb engine owns the play phase (forge/zeb/game.py); the arena owns
everything around it. A hand enters the engine as a fully-formed PLAYING
state carrying the auction's bidder, declaration, and bid — the same
construction as the historical forced-bid-30 evals, with the force removed.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Sequence

from forge.oracle.rng import deal_from_seed
from forge.zeb.game import apply_action, current_player, is_terminal
from forge.zeb.types import BidState, GamePhase, ZebGameState

from .auction import AuctionResult, BidPolicy, run_auction, score_hand, settle_points
from .play import PlayPolicy, check_menu


@dataclass(frozen=True)
class ArenaConfig:
    marks_to_win: int = 7
    max_redeals: int = 3  # pass-out reshakes before the shaker is forced to 30
    base_seed: int = 0
    points_to_win: int | None = None  # the book's game (250); None: the game is to marks_to_win marks


def hand_seed(base_seed: int, game_idx: int, hand_idx: int, redeal: int) -> int:
    """Decorrelated deal seed; independent of team assignment, so paired
    halves replay identical deals."""
    return hash((base_seed, game_idx, hand_idx, redeal)) & 0xFFFFFFFF


@dataclass(frozen=True)
class HandRecord:
    """One completed hand within a game."""

    game_idx: int
    hand_idx: int
    seed: int
    a_team: int
    dealer: int
    redeals: int
    forced: bool
    hands: tuple[tuple[int, ...], ...]  # initial deal, seat order (4 x 7 domino ids)
    bids: tuple[int, int, int, int]
    bidder: int
    bid_value: int
    decl_id: int
    plays: tuple[tuple[int, int], ...]  # full play history, 28 x (seat, domino id)
    team_points: tuple[int, int]  # absolute (team0, team1)
    made: bool
    marks_delta: tuple[int, int]
    marks_after: tuple[int, int]
    points_delta: tuple[int, int]  # the book's settlement (arena.auction.settle_points)
    points_after: tuple[int, int]

    @property
    def bidder_team(self) -> int:
        return self.bidder % 2


@dataclass(frozen=True)
class GameRecord:
    """One completed game (a race to the config's target)."""

    game_idx: int
    a_team: int
    marks: tuple[int, int]  # absolute (team0, team1)
    hands: tuple[HandRecord, ...]
    points: tuple[int, int]  # absolute (team0, team1), the book's settlement
    winner_team: int  # the side that reached the target (both at once: the last hand's bidder)

    @property
    def a_won(self) -> bool:
        return self.winner_team == self.a_team

    @property
    def a_marks(self) -> int:
        return self.marks[self.a_team]

    @property
    def b_marks(self) -> int:
        return self.marks[1 - self.a_team]


class _LiveGame:
    """Mutable per-game tracker driven by the lockstep loop."""

    def __init__(
        self,
        game_idx: int,
        a_team: int,
        cfg: ArenaConfig,
        bid_policies: tuple[BidPolicy, BidPolicy, BidPolicy, BidPolicy],
    ):
        self.game_idx = game_idx
        self.a_team = a_team
        self.cfg = cfg
        self.bid_policies = bid_policies
        self.key = (cfg.base_seed, game_idx, a_team)  # what a policy's memory of this game is kept under
        self.marks = [0, 0]
        self.points = [0, 0]
        self.winner: int | None = None
        self.dealer = 0
        self.hand_idx = 0
        self.hands: list[HandRecord] = []
        self.state: ZebGameState | None = None
        self._auction: AuctionResult | None = None
        self._hands: tuple[tuple[int, ...], ...] = ()
        self._seed = -1
        self._redeals = 0
        self.done = False
        self._deal_and_bid()

    def _deal_and_bid(self) -> None:
        """Deal (reshaking through pass-outs) and run the auction."""
        redeals = 0
        while True:
            seed = hand_seed(self.cfg.base_seed, self.game_idx, self.hand_idx, redeals)
            hands = tuple(tuple(h) for h in deal_from_seed(seed))
            # int-only seed: str hashes are salted per-process, int hashes are not
            rng = random.Random(hash((seed, 0xA0C7)))
            result = run_auction(
                hands, self.dealer, self.bid_policies, rng,
                force_shaker=redeals >= self.cfg.max_redeals,
                marks=(self.marks[0], self.marks[1]),
                marks_to_win=self.cfg.marks_to_win,
                points=(self.points[0], self.points[1]),
                points_to_win=self.cfg.points_to_win,
                game=self.key,
            )
            if result is not None:
                break
            redeals += 1
            self.dealer = (self.dealer + 1) % 4

        self._auction = result
        self._hands = hands
        self._seed = seed
        self._redeals = redeals
        self.state = ZebGameState(
            hands=hands,
            dealer=self.dealer,
            phase=GamePhase.PLAYING,
            bid_state=BidState(
                bids=result.bids,
                high_bidder=result.winner,
                high_bid=result.high_bid,
            ),
            decl_id=result.decl_id,
            bidder=result.winner,
            played=frozenset(),
            play_history=(),
            current_trick=(),
            trick_leader=result.winner,
            team_points=(0, 0),
        )

    @property
    def bid_value(self) -> int:
        return self._auction.high_bid

    def apply(self, action: int) -> None:
        """Apply one play action; on hand completion, score marks and either
        finish the game or shake the next hand."""
        self.state = apply_action(self.state, action)
        if not is_terminal(self.state):
            return

        auction = self._auction
        score = score_hand(
            auction.high_bid, auction.winner % 2, self.state.team_points,
        )
        points = settle_points(auction.high_bid, auction.winner % 2, self.state.team_points)
        for team in (0, 1):
            self.marks[team] += score.marks[team]
            self.points[team] += points[team]
        self.hands.append(HandRecord(
            game_idx=self.game_idx,
            hand_idx=self.hand_idx,
            seed=self._seed,
            a_team=self.a_team,
            dealer=self.dealer,
            redeals=self._redeals,
            forced=auction.forced,
            hands=self._hands,
            bids=auction.bids,
            bidder=auction.winner,
            bid_value=auction.high_bid,
            decl_id=auction.decl_id,
            plays=self.state.play_history,
            team_points=self.state.team_points,
            made=score.made,
            marks_delta=score.marks,
            marks_after=(self.marks[0], self.marks[1]),
            points_delta=points,
            points_after=(self.points[0], self.points[1]),
        ))

        if self.cfg.points_to_win is None:
            tally, target = self.marks, self.cfg.marks_to_win
        else:
            tally, target = self.points, self.cfg.points_to_win
        reached = [team for team in (0, 1) if tally[team] >= target]
        if reached:
            self.winner = reached[0] if len(reached) == 1 else auction.winner % 2
            self.done = True
            self.state = None
            return

        for bidder in {id(b): b for b in self.bid_policies}.values():
            if getattr(bidder, "remembers", False):
                bidder.observe(self.key, self.hands[-1])
        self.hand_idx += 1
        self.dealer = (self.dealer + 1) % 4
        self._deal_and_bid()

    def record(self) -> GameRecord:
        assert self.done
        return GameRecord(
            game_idx=self.game_idx,
            a_team=self.a_team,
            marks=(self.marks[0], self.marks[1]),
            hands=tuple(self.hands),
            points=(self.points[0], self.points[1]),
            winner_team=self.winner,
        )


def _seat_policies(
    a_team: int, bid_a: BidPolicy, bid_b: BidPolicy,
) -> tuple[BidPolicy, BidPolicy, BidPolicy, BidPolicy]:
    return tuple((bid_a if seat % 2 == a_team else bid_b) for seat in range(4))


def _run_lockstep(
    games: list[_LiveGame],
    play_a: PlayPolicy,
    play_b: PlayPolicy,
    marks_to_win: int,
    log_every_s: float | None = None,
) -> None:
    """Drive every game to completion in lockstep.

    Every iteration routes each live game's current decision to the owning
    side's play policy, one batched call per side per tick. A policy with
    `remembers` set also gets `games=` (each state's `_LiveGame.key`) and
    `observe(game, hand)` at the end of every hand of every game: every hand
    is played out, so each seat's dealt tiles are public by then. Games may mix
    a_team assignments — routing is per game. With log_every_s, prints a
    progress heartbeat so long runs are never silent. A table whose bidders
    may declare what a play policy cannot play is refused before play
    (`arena.play.check_menu`).
    """
    # Refused before the first tile: a bidder that may declare what a seat cannot play (#155).
    check_menu({id(b): b for g in games for b in g.bid_policies}.values(), (play_a, play_b))
    observers = [p for p in {id(play_a): play_a, id(play_b): play_b}.values() if getattr(p, "remembers", False)]
    t0 = last_log = time.time()
    while True:
        live = [g for g in games if not g.done]
        if not live:
            break
        if log_every_s is not None and time.time() - last_log >= log_every_s:
            last_log = time.time()
            hands = sum(len(g.hands) for g in games)
            a_marks = sum(h.marks_delta[g.a_team] for g in games for h in g.hands)
            b_marks = sum(h.marks_delta[1 - g.a_team] for g in games for h in g.hands)
            a_pts = sum(h.team_points[g.a_team] for g in games for h in g.hands)
            done = [g for g in games if g.done]
            a_games = sum(1 for g in done if g.record().a_won)
            a_bid = [h for g in games for h in g.hands if h.bidder_team == g.a_team]
            b_bid = [h for g in games for h in g.hands if h.bidder_team != g.a_team]
            a_made = sum(1 for h in a_bid if h.made)
            b_made = sum(1 for h in b_bid if h.made)
            print(
                f"    t={last_log - t0:5.0f}s  live {len(live)}/{len(games)}  "
                f"hands {hands}  |  marks A {a_marks} B {b_marks}"
                + (f" ({a_marks / (a_marks + b_marks):.1%} A)" if a_marks + b_marks else "")
                + (f"  |  A pts {a_pts / hands:.1f}/hand" if hands else "")
                + (f"  |  made A {a_made}/{len(a_bid)}" if a_bid else "")
                + (f" B {b_made}/{len(b_bid)}" if b_bid else "")
                + f"  |  games A {a_games}-{len(done) - a_games}",
                flush=True,
            )
        a_games, b_games = [], []
        for g in live:
            side = a_games if current_player(g.state) % 2 == g.a_team else b_games
            side.append(g)
        for side_games, policy in ((a_games, play_a), (b_games, play_b)):
            if not side_games:
                continue
            # A policy that remembers across the hands of a game is told which
            # game each state belongs to, and is shown each finished hand.
            keys = {"games": [g.key for g in side_games]} if getattr(policy, "remembers", False) else {}
            actions = policy.choose(
                [g.state for g in side_games],
                [g.bid_value for g in side_games],
                [(g.marks[0], g.marks[1]) for g in side_games],
                marks_to_win,
                **keys,
            )
            for g, action in zip(side_games, actions):
                hands = len(g.hands)
                g.apply(action)
                if len(g.hands) > hands:
                    for watcher in observers:
                        watcher.observe(g.key, g.hands[-1])


def run_half(
    *,
    n_games: int = 0,
    a_team: int,
    cfg: ArenaConfig,
    bid_a: BidPolicy,
    bid_b: BidPolicy,
    play_a: PlayPolicy,
    play_b: PlayPolicy,
    log_every_s: float | None = None,
    only: Sequence[int] | None = None,
) -> list[GameRecord]:
    """Run n_games full games with player A as absolute team `a_team`, or
    the games whose indices are in `only`."""
    seats = _seat_policies(a_team, bid_a, bid_b)
    games = [_LiveGame(i, a_team, cfg, seats) for i in (range(n_games) if only is None else only)]
    _run_lockstep(games, play_a, play_b, cfg.marks_to_win, log_every_s)
    return [g.record() for g in games]


def run_paired(
    *,
    half: int,
    cfg: ArenaConfig,
    bid_a: BidPolicy,
    bid_b: BidPolicy,
    play_a: PlayPolicy,
    play_b: PlayPolicy,
    log_every_s: float | None = None,
) -> list[GameRecord]:
    """Both halves of a paired match in ONE lockstep pool (fast batching).

    Deal seeds and opening auctions match the sequential halves exactly —
    they depend only on (base_seed, game_idx, hand_idx), never on batch
    composition. Pooling doubles the lockstep batch width and pays the
    straggler tail once instead of twice; for a fixed set of games this is
    tick-optimal (total ticks = the longest game's ticks), so no refill
    queue is needed. The cost: batch composition feeds the world-sampling
    RNG, so realized play diverges from the sequential path — games are
    statistically equivalent, not byte-identical (see
    docs/arena-perf-2026-07-06.md). Records return half 1 then half 2.
    """
    games = [
        _LiveGame(i, a_team, cfg, _seat_policies(a_team, bid_a, bid_b))
        for a_team in (0, 1)
        for i in range(half)
    ]
    _run_lockstep(games, play_a, play_b, cfg.marks_to_win, log_every_s)
    return [g.record() for g in games]
