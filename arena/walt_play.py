# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0 AND MIT
# Walt (CC0-1.0) with Zeb's layer woven in (MIT): the field net, the posterior
# draw and its reading, and the make-then-margin tie rule. See LICENSE.

"""Walt — the scenario player — as an arena PlayPolicy.

Walt = R_live[R_model[U]]: the live seat plans a contingent policy over a
sample of hidden-hand scenarios, modeling the other seats as the same
construction one rung down, bottoming out in random legal play. See
`scenario/planner.py` for the mathematics and `scenario/` for the parts.

Spec: walt[:k<level>][,n<outer worlds>][,m<inner worlds>][,h<outer horizon>]
          [,g<inner horizon>][,u=make|points][,b=<belief>][,e=<eps>][,f=<floor>]
          [,F=<field net .npz>][,E=<field eps>][,d=uniform|posterior][,D=<budget>]
          [,r=consistent|uniform:<margin>[:<eps>]][,c=<convention>:S|R|SR][,t=lowest|margin[:<band>]][,C=<z>:S|F|SF]
          [,s<planner seed>][,py][,DTNT=random]
Defaults: k=1 (the usual two-response form), n=16, m=4, h=full, g=4 plays, s=0,
uniform belief, random-play field, f=16 (f=1 at k=0 with the random field,
which leaves no rung to hand down to).

`F=` names a field net (`scenario/field.py`, trained by
`scenario.field_train`): rung -1, the bottom of the ladder, becomes that
learned policy instead of random legal play, and rung 0's floored moves go
to it. `walt:k0,n512,F=<net>` is the one-knob form — the field is the net:
a live seat planning against modeled seats that play like Walt, with no
modeled rung solving anything. The net never scores a leaf.

`E=` makes that field stochastic, F_σ (`Config.field_eps`): each modeled
seat explores with probability ε, playing a uniform legal tile drawn from
the scenario's record-keyed tape, else the net's move — P_σ(t) = ε/n +
(1 − ε)·[t = the net's move] — so the posterior under the field has full
support. The default, 0, is the deterministic net.

`DTNT=random` seats a field-net player at a table with the book's full
menu (#155, `arena.bidders.MenuBidder`): the net plays pip trumps only, so
under doubles trump or no trump the seat plays as its random-field twin
(`MenuWalt`). Every Ch. 9 number from it is provisional until a net covers
those declarations (#177).

`V=` makes the player a fallible tracker (`Config.void_miss`, #151): at each
decision each hidden seat's shown voids are forgotten with probability p, by
a coin keyed on the decision and the seed, and the worlds are drawn from what
is remembered; the record the plan advances through stays true. The default,
0, is deployed Zeb byte for byte.

`d=posterior` draws the live seat's worlds from the field's posterior β^F
instead of the uniform (`Config.draw`; k=0 with `F=`): the worlds the net —
at `E=` — would have played the observed moves in. An enumerated fiber is
weighted by that likelihood normalized; a sampled one is n draws by
rejection from the uniform stream, within `D=` proposals (default 2^22),
else the uniform sample (`CompiledWalt.fallbacks` counts those decisions).

`r=<likelihood>:<margin>[:<eps>]` (with `d=posterior`) reads the plays by
the net's set instead of its move (`Config.reading`): a play must lie among
the legal tiles the net scores within `margin` (integer score units) of its
best, and weighs 1 (`consistent`) or 1/|set| (`uniform`, restricted choice).
`eps` (default 0, the sharp set) softens it as `E=` softens the move: a play
of one of n legal tiles weighs ε/n + (1 − ε)·that, so no world vanishes.

`c=<name>:<arm>` overlays a convention on the live seat (`Config.convention`,
`scenario/convention.py`, where every gate is stated): `name` is one of
`handoff` (C2, the table's high-trump handoff), `handoff-singleton` (the
same sender, the book's reading: a top trump from partner was his only
one), `biggest` (C3, biggest count first) or `donation` (C1, count only on
a guaranteed trick); `arm` is `S` (send: at a gated position play the
plan's best tile among the rule's), `R` (read: draw the worlds from the
rule-only posterior — keep a world iff the partner's gated decisions
obeyed the rule in it — within `D=` proposals, else the uniform sample,
counted in `fallbacks`) or `SR` (both). A reader needs `d=uniform`.
`CompiledWalt.sent` counts the decisions whose tile the rule chose. Off by
default.

`t=` is the tie rule among a decision's exact ties (`Config.tie`; ties are
equal q as doubles in the decision's own sample, no noise bar): `lowest`, the
default, the lowest tile id; `margin` (make, then margin; `u=make` only) the
tie with the best mean margin for the decider's side under the plan, then the
lowest id — at every decision a Walt makes, the modeled rungs' too (#120).
`t=margin:<band>` widens margin's tied set to every tile whose q lies within
the band δ of the best (`Config.tie_band`): δ is the make probability the
decision may give up for margin; `t=margin` is δ = 0, the exact tie.

`C=<z>:<arm>` pulls the top cohort along (`Config.cohort`): the moves within
z standard errors of the best, given the scenarios in hand. `S`: a decider's
own later moves are worth the cohort's mean instead of the max. `F`: a
modeled mind plays a uniform member of its cohort instead of its one best
tile. The live decision itself still plays the best tile. Off by default.

`f=` is the live rung's cell floor: below the root, where the live seat's
cell holds fewer than f scenarios it stops maximizing over them and plays
the rung-below move for its own hand (`Rung.floor`; needs k >= 1). The
default is the honest plan — a max over a thin cell is perfect-information
play for those few worlds, and at n=160 the cells are singletons from the
live seat's third decision on (measured 2026-10-10). `f=1` restores the
clairvoyant tail: same marks within noise, twice the nodes, a forecast that
runs twenty points hot.

The floor guards only a sample: when the live seat's fiber is small enough to
be enumerated outright (at n=512 from the third play of trick 6, sooner with
voids), its cells are the exact posterior, a thin one means the record really
narrows the worlds that far, and the seat maximizes over it instead of handing
the move down. Its reach is small: with two tricks left the seat's only
interior decision is its forced last tile, so the rule acts only where three or
more tricks are left and the fiber already fits — it changed 26 of 2,771 late
decisions at k0,n512 with the shipped net, a null in marks (2026-10-12).

Beliefs (`b=`, each a likelihood factor on every scenario; the plays' own
likelihood is the field's, drawn from by `d=posterior`, never reweighted):
  auction  the declaration: eps/7 + (1-eps)·[the bidder's full hand in this
           scenario would have called this trump] — exact for the bid30 and
           heuristic bidders, which declare `best_trump` deterministically

The player is bid-aware (the contract threshold is the utility) and
score-blind. By default it runs the compiled core (`scenario/core`), which
plans a whole arena round in parallel on every core; `py` selects the pure
Python planner, the referee, one decision at a time. `nodes` after a call
is the cell count of the last round, for timing work.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from forge.oracle.declarations import DOUBLES_TRUMP, NOTRUMP, PIP_TRUMP_IDS
from forge.zeb.types import ZebGameState

from arena.auction import contract_points
from arena.hand_metrics import best_trump
from scenario.convention import Convention
from scenario.field import FieldNet
from scenario.planner import DRAW_BUDGET, Belief, Config, Reading, Rung, Situation, Walt, World


def declaration_belief(eps: float = 0.1) -> Belief:
    """The auction as evidence: in each scenario, would the bidder's dealt
    hand have declared the trump that was declared? Deterministic under the
    arena's declaring rule (`best_trump` with no length floor), softened to
    eps/7 + (1-eps)·[match]; no evidence when the viewer is the bidder."""

    def belief(sit: Situation, worlds: list[World]) -> list[float]:
        if sit.bidder == sit.viewer:
            return [1.0] * len(worlds)
        shown = sit.played_by(sit.bidder)
        hit, miss = eps / 7 + (1.0 - eps), eps / 7
        return [hit if _declared_trump(hands[sit.bidder] | shown) == sit.decl_id else miss
                for hands in worlds]

    return belief


@lru_cache(maxsize=1 << 18)
def _declared_trump(full_hand: int) -> int:
    e = best_trump(tuple(t for t in range(28) if (full_hand >> t) & 1), 0)
    assert e is not None
    return e.trump


class WaltPlay:
    def __init__(self, level: int = 1, n_outer: int = 16, n_inner: int = 4,
                 horizon: int | None = None, horizon_inner: int | None = 4,
                 utility: str = "make", seed: int = 0, belief: Belief | None = None,
                 floor: int | None = None, field: FieldNet | None = None,
                 field_eps: float = 0.0, draw: str = "uniform", draw_budget: int = DRAW_BUDGET,
                 convention: Convention | None = None, reading: Reading | None = None, tie: str = "lowest",
                 tie_band: float = 0.0, compiled: bool = True, void_miss: float = 0.0,
                 cohort: tuple[float, bool, bool] | None = None):
        # Every argument, so a twin can be built with the same spec (`MenuWalt`).
        self.kwargs = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        if floor is None:
            floor = 16 if level >= 1 or field is not None else 1
        rungs = tuple([Rung(n_inner, horizon_inner)] * level + [Rung(n_outer, horizon, floor)])
        config = Config(rungs, utility, seed, field, field_eps, draw, draw_budget, convention, reading, tie,
                        tie_band, void_miss, cohort)
        if compiled:
            from scenario.compiled import CompiledWalt
            self.walt = CompiledWalt(config, belief=belief)
        else:
            self.walt = Walt(config, belief=belief)
        self.last_values: list[dict[int, float]] = []

    def plays(self, decl: int) -> bool:
        """Every declaration with the random field; with a field net, what its
        layout covers (pip trumps only for v2; field-v3 adds 7 and 9, #185)."""
        return self.walt.config.field is None or self.walt.config.field.plays(decl)

    def choose(
        self,
        states: Sequence[ZebGameState],
        bid_values: Sequence[int],
        marks: Sequence[tuple[int, int]] | None = None,
        marks_to_win: int = 7,
        auctions: Sequence | None = None,
    ) -> list[int]:
        """`auctions[i]`, when given, is state i's auction evidence
        (`scenario.planner.Situation.auction`; `arena.regulars`)."""
        # The planner's contract is the points the bidder's side must take: a
        # marks bid (84, ...) needs every one of the 42, as the arena scores it.
        bids = [contract_points(int(b)) for b in bid_values]
        read = {} if auctions is None else {"auctions": list(auctions)}
        if hasattr(self.walt, "decide_batch"):
            decisions = self.walt.decide_batch(states, bids, **read)
        else:
            each = read.get("auctions", [None] * len(states))
            decisions = [self.walt.decide(s, b, a) for s, b, a in zip(states, bids, each)]
        self.last_values = [q for _, q in decisions]
        slots = []
        for state, (tile, _) in zip(states, decisions):
            seat = (state.trick_leader + len(state.current_trick)) % 4
            slots.append(list(state.hands[seat]).index(tile))
        return slots

    def __repr__(self) -> str:
        c = self.walt.config
        engine = type(self.walt).__name__
        belief = "" if self.walt.belief is None else ", +external belief"
        field = "random" if c.field is None else "net" if c.field_eps == 0 else f"net+eps{c.field_eps:g}"
        conv = "" if c.convention is None else f", convention={c.convention.name}:{c.convention.arm}"
        conv += "" if c.reading is None else f", reading={c.reading.likelihood}:{c.reading.margin}"
        conv += "" if c.reading is None or c.reading.eps == 0 else f":{c.reading.eps:g}"
        tie = "" if c.tie == "lowest" else f", tie={c.tie}" + (f":{c.tie_band:g}" if c.tie_band else "")
        tie += "" if c.void_miss == 0 else f", void_miss={c.void_miss:g}"
        tie += "" if c.cohort is None else f", cohort={c.cohort}"
        return (f"WaltPlay(level={c.level}, rungs={list(c.rungs)}, utility={c.utility!r}{belief}, "
                f"field={field}, draw={c.draw}{conv}{tie}, {engine})")


class _ByDeclaration:
    """The planner a `MenuWalt` holds as `walt`, for wrappers that call the
    planner directly (`arena.book_play.BookPlay`): each state goes to the
    net's planner under a pip trump, else the random-field twin's."""

    def __init__(self, net, random):
        self._net, self._random = net, random
        self.config = net.config

    @property
    def belief(self):
        return self._net.belief

    @belief.setter
    def belief(self, value) -> None:
        self._net.belief = self._random.belief = value

    def decide_batch(self, states, bids):
        out: list = [None] * len(states)
        for planner, pip in ((self._net, True), (self._random, False)):
            idx = [i for i, s in enumerate(states) if (s.decl_id in PIP_TRUMP_IDS) == pip]
            if idx:
                for i, r in zip(idx, planner.decide_batch([states[i] for i in idx], [bids[i] for i in idx])):
                    out[i] = r
        return out


class MenuWalt:
    """A Zeb seat at a table with the book's full menu (#155): the net
    player under a pip trump, and under doubles trump or no trump (decls
    7-9, which the field net does not play) its twin with the random field
    (no net), built from the same spec and seed with the net-only options
    off (the floor, the posterior draw and its reading, the field's ε).

    PROVISIONAL. Every Ch. 9 number from this seat is the random field's,
    not the net's, until a field net covers decls 7-9 (#177). The arena
    seats Zeb at a menu table only this way (`arena.play.check_menu`
    refuses a bare net seat), so both teams, both arms and the declarer
    all play a doubles-trump or no-trump hand in the same random-field
    form. On pip-trump states it is the net player itself, byte for byte.
    Its spec tag is `DTNT=random`.

    `twin`, when given, plays decls 7-9 in place of the random field: a
    player whose net covers them (Lem's field-v3, #185), tagged `tag`."""

    def __init__(self, net: WaltPlay, twin: WaltPlay | None = None, tag: str = "random"):
        if net.walt.config.field is None:
            raise ValueError("DTNT=random wraps a field-net seat; a random-field seat plays every declaration")
        if twin is None:
            twin = WaltPlay(**dict(net.kwargs, field=None, field_eps=0.0, floor=None, draw="uniform",
                                   draw_budget=DRAW_BUDGET, reading=None))
        elif not all(twin.plays(d) for d in (DOUBLES_TRUMP, NOTRUMP)):
            raise ValueError("a DTNT twin must play doubles trump and no trump")
        self.net, self.random, self.tag = net, twin, tag
        self.walt = _ByDeclaration(net.walt, self.random.walt)
        self.last_values: list[dict[int, float]] = []

    def plays(self, decl: int) -> bool:
        return True

    def choose(
        self,
        states: Sequence[ZebGameState],
        bid_values: Sequence[int],
        marks: Sequence[tuple[int, int]] | None = None,
        marks_to_win: int = 7,
        auctions: Sequence | None = None,
    ) -> list[int]:
        out: list[int | None] = [None] * len(states)
        values: list = [None] * len(states)
        for player, pip in ((self.net, True), (self.random, False)):
            idx = [i for i, s in enumerate(states) if (s.decl_id in PIP_TRUMP_IDS) == pip]
            if not idx:
                continue
            pick = lambda col: None if col is None else [col[i] for i in idx]  # noqa: E731
            slots = player.choose([states[i] for i in idx], pick(bid_values), pick(marks), marks_to_win,
                                  pick(auctions))
            for i, slot, q in zip(idx, slots, player.last_values):
                out[i], values[i] = slot, q
        self.last_values = values
        return out  # type: ignore[return-value]

    def __repr__(self) -> str:
        return f"MenuWalt({self.net!r}, DTNT={self.tag})"


def parse_walt_spec(arg: str) -> WaltPlay | MenuWalt:
    kw: dict = {}
    menu = False
    beliefs: set[str] = set()
    eps = 0.1
    for t in (p for p in arg.split(",") if p):
        if t.startswith("u="):
            kw["utility"] = t[2:]
        elif t.startswith("b="):
            beliefs |= set(t[2:].split("+"))
        elif t.startswith("e="):
            eps = float(t[2:])
        elif t.startswith("f="):
            kw["floor"] = int(t[2:])
        elif t.startswith("F="):
            kw["field"] = FieldNet.load(t[2:])
        elif t.startswith("E="):
            kw["field_eps"] = float(t[2:])
        elif t.startswith("V="):
            kw["void_miss"] = float(t[2:])
        elif t.startswith("d="):
            kw["draw"] = t[2:]
        elif t.startswith("D="):
            kw["draw_budget"] = int(t[2:])
        elif t.startswith("r="):
            likelihood, margin, *eps = t[2:].split(":")
            kw["reading"] = Reading(likelihood, int(margin), *(float(e) for e in eps))
        elif t.startswith("c="):
            name, _, arm = t[2:].partition(":")
            if arm not in ("S", "R", "SR"):
                raise ValueError(f"a convention's arm is S, R or SR, not {arm!r}")
            kw["convention"] = Convention(name, send="S" in arm, read="R" in arm)
        elif t.startswith("C="):
            z, _, arm = t[2:].partition(":")
            if arm not in ("S", "F", "SF"):
                raise ValueError(f"a cohort's arm is S, F or SF, not {arm!r}")
            kw["cohort"] = (float(z), "S" in arm, "F" in arm)
        elif t.startswith("t="):
            kw["tie"], _, band = t[2:].partition(":")
            if band:
                kw["tie_band"] = float(band)
        elif t[0] in "knmhgs" and t[1:].isdigit():
            key = {"k": "level", "n": "n_outer", "m": "n_inner",
                   "h": "horizon", "g": "horizon_inner", "s": "seed"}[t[0]]
            kw[key] = int(t[1:])
        elif t in ("hfull", "gfull"):
            kw["horizon" if t[0] == "h" else "horizon_inner"] = None
        elif t == "py":
            kw["compiled"] = False
        elif t.startswith("DTNT="):
            if t != "DTNT=random":
                raise ValueError(f"doubles trump and no trump are played with the random field: DTNT=random, not {t!r}")
            menu = True
        else:
            raise ValueError(f"unknown walt option {t!r}")
    unknown = beliefs - {"auction"}
    if unknown:
        raise ValueError(f"unknown walt belief {sorted(unknown)}")
    if "auction" in beliefs:
        kw["belief"] = declaration_belief(eps)
    return MenuWalt(WaltPlay(**kw)) if menu else WaltPlay(**kw)
