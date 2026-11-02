---
title: Follow-me with the doubles a suit — Zeb 0.5.0 plays declaration 8 for the family game (2026-11-02)
kind: experiment
first_seen: 2026-11-02
last_updated: 2026-11-02
status: in-progress
---

## Question

Shaker (the family's 42 app, `~/code/plunge-next`) refuses a rule variant its computer player
cannot truthfully play, and Jason's rule for it is that the players are Walt and Zeb, nothing
heuristic. Twelve variants are refused today. The cheapest of them is **"Follow me: doubles a
suit"**: no trump; a non-double leads its high pip and only non-doubles of that pip follow; the
seven doubles are a suit of their own with the 6-6 on top. In the [[scenario-player]]'s core those
are the tables of **declaration 8**, derived in Rust and held equal to `forge.oracle.tables` by the
referee's parity test since the package's 0.1.0, and refused by `@jasonyandell/zeb` only because
nello uses the same algebra under a different goal.

Zeb 0.5.0 (branch `worktree-shaker-variants`, unreleased) accepts 8 in `forecast`, `play` and
`analyze` and plans it exactly as it plans no-trump (9): a one-rung modeled Walt
(`walt:k1,n<worlds>,m8`), uniform worlds, never read. Declarations 0..7 and 9 answer as 0.4.1 did
(the 38 old parity positions regenerate byte-identically; four positions under 8 join them).

Does Zeb's bid forecast under 8 read like its forecast under 9, the declaration it has shipped
with since 0.1.0 and plans by the same configuration?

## Pre-registration (the worker's script docstring, `zeb/scripts/forecast_calibration.py`)

- **Deals**: `forge.zeb.game.new_game(seed)` with `decl_id` set to 8 or 9, seat 0 the bidder and
  leader, contract 30 everywhere; seeds 70001 upward, disjoint from prior studies.
- **Forecast**: the package's non-pip plan, `Config((Rung(8, 4), Rung(160, None, 16)), "make",
  seed, tie="margin")`, analyzed at the opening lead; pmake(t) = the belief share whose margin is
  at least 2t − 42 (`tails()` in `zeb/scripts/make_fixtures.py`).
- **Play-out**: all four seats play the same configuration at contract 30; realized = the bidding
  side banks at least 30.
- **Reads**: reliability in five bins of pmake30 with Wilson 95% intervals; Brier against the
  base-rate Brier (and 0.25), percentile bootstrap over deals; mean forecast minus mean realized
  with its interval; the same for 9. pmake42 against all-42 is descriptive only (the play-out
  targets 30).

## Results

Pending at the hard stop (14:00 CST, 2026-11-02). The rows live in `scratch/followme/`; the
summary goes here and into `HANDOFF-shaker-variants.md` at the repo root.

## What it can and cannot say

Calibration here is against Zeb playing all four seats. It says whether 8's forecast is as honest a
number as 9's under the same opponents, not whether either is calibrated against the family's play;
the arena seats no human ([[book-assumptions]]).

## Links

[[scenario-player]] · [[zeb-030-confirmation-2026-10-14]] (the sibling measurement for 0.3.0) ·
`HANDOFF-shaker-variants.md` (the survey of Shaker's twelve variants, the Shaker-side interface)
