---
title: Walt's bidder at 0.70 against the bidder Zeb ships (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: registered
---

## Registration

Written before any scored game, at 588dffeb. In [[walt-bidder-cutoff-2026-12-28]] Walt's bidder at cutoff 0.70 beat Zeb's hand-only
rule at 0.80 and at 0.70. That rule is not what Zeb ships. The shipped bidder also prices the match score, may bid two marks (84),
and overcalls an opponent when that is worth more than passing.

- **A** `waltbid:k1,n160,m8,c0.7+walt:k1,n160,m8`
- **B** `zeb:n160,met,over,cal,contested+walt:k1,n160,m8`

Walt plays every seat, so only the bidding differs. B is the bidder on main today, the unreleased 0.5.0, which has the repairs to early
36s, 39s and 40s that npm's 0.4.1 lacks.

**Games.** 64 fresh mirrored pairs, 128 games to seven marks: 32 shards of two pairs, base seeds 7400 to 7431. No interim look, no
extension, no pooling with earlier matches. The report runs once, after all 32 shards are in.

- **Primary:** mean A minus B marks a game, as the arena scores them. 10,000 resamples of whole pairs (Python `Random(370)`), 95% from
  sorted indices 249 and 9749. An edge for Walt only if the lower end is above zero, for Zeb only if the upper end is below, otherwise
  unresolved. Chance is zero.
- **Also reported, no claim:** the same margin with each side's marks capped at seven, since a two-mark hand can run past the end;
  games won; contracts, mean bid and make rate by bidder; Zeb's calls split into point bids and mark bids; Walt's forecast against makes.

Expected: Walt ahead by about 0.2, unresolved. Zeb was fitted to a field that bids like himself, not like Walt, and Walt at 0.70 leaves
him less room to open.

**Saved prices.** The runner is 0370's: it keeps each hand's forecast and each move on disk so a run cut at five minutes resumes. The
shipped bidder has to give the same games with it and without it. One unscored pair (base seed 7399) is played plain, with an
empty store, and again from the full store; hands, games and snapshots must match byte for byte before any scored game.

## The saved prices hold

The unscored pair (24 hands) came out byte for byte the same three ways: played plain, from an empty store, and again from the full
one. Hands, games and snapshots all matched. The pair held 17 of Zeb's contracts, one of them a mark bid. It holds by construction too: the store
keeps the raw forecast, which depends on the hand alone, and the shipped bidder's calibration, overcalls and match pricing are
worked out after it on every call.
