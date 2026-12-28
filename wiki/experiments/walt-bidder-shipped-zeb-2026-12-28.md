---
title: Walt's bidder at 0.70 against the bidder Zeb ships (#254)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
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

## Result

**Level, as far as 128 games can tell.** Walt won **62/128** games. The registered margin is **+0.203 marks a game [−0.391, +0.836]**
(chance is zero): the interval holds zero, so by the registered rule this is unresolved. We expected +0.2 and unresolved.

**Do not read the +0.203 as a lean toward Walt.** With each side's marks capped at seven the margin is **+0.000 [−0.555, +0.578]**. The whole
difference is 26 marks Walt scored past seven, when a two- or three-mark bid of Zeb's failed at the end of a game already going Walt's way.
Those marks do not change who won. Neither earlier bidder in this series bid marks, so the question had not come up. A later match
with a mark bidder should register the capped margin.

Pairs up / level / down for Walt: 33 / 6 / 25.

| Bidder | Contracts | Mean bid | Made | Forced |
|---|---:|---:|---:|---:|
| Walt | 350 of 1,345 (26.0%) | 33.7 | 76.6% | 12 |
| Zeb | 995 (74.0%) | 36.9 | 57.9% | 9 |

**Zeb now buys three contracts in four,** where his hand-only rule at 0.80 took 38.5% ([[walt-bidder-cutoff-2026-12-28]], other deals).

| Zeb's winning call, forced ones left out | Calls | Made |
|---|---:|---:|
| Point bid, first to speak up | 393 | 82.4% |
| Point bid over Walt's side | 519 | 40.3% |
| Mark bid | 74 | 54.1% |

More than half his contracts are point bids over Walt's side, and three in five of those are set. That need not be a mistake: he bids them
because he expects passing to win him the mark even less often (0.33 to 0.44 by position, fitted on a field that bids like Zeb). Whether
that holds against Walt was not measured. This table was made after the report and is a description, not a test.

## Forecast at the winning call

Mean own forecast before any calibration → share made, forced contracts left out. The lower end belongs to the bin.

| Forecast | Walt | Zeb |
|---|---|---|
| under .70 | none | 501, .423 → .371 |
| .70 to .75 | 183, .718 → .776 | 25, .716 → .720 |
| .75 to .80 | 97, .767 → .773 | 18, .767 → .444 |
| .80 to .85 | 36, .820 → .722 | 270, .819 → .767 |
| .85 to .90 | 12, .867 → 1.000 | 110, .866 → .864 |
| .90 to .95 | 7, .915 → 1.000 | 41, .919 → .951 |
| .95 through 1 | 3, .983 → 1.000 | 21, .977 → .952 |
| Overall | 338, .755 → .784 | 986, .627 → .581 |

## What this does not show

- That the two bidders are equal. The interval still allows more than a third of a mark for Zeb and four fifths for Walt.
- That Zeb's match pricing and overcalls make up what his hand-only rule lost to Walt. Those matches were on other deals.
- Anything about npm's Zeb 0.4.1, about Zeb's own play, or about Walt's bidder if he could price the match and overcall too. He used one
  fixed cutoff here. That came next: [[walt-bidder-shipped-rule-2026-12-28]].

## Run notes

The registration is d1e24924, before any scored game. All 32 shards were in before the report ran, and it ran once, by the rule above.
It counts every margin twice, from the arena's score sheet and rebuilt from the hands, and the two agree; on the last study's shards the
same script gives that page's numbers. Mirrored games opened on the same deal in 50 of 64 pairs; the rest differ because one side's
auction passed out and was dealt again. The match took 55 minutes on about five busy cores.

Games, hands, snapshots, forecasts, moves and scripts are on the shared Mac at `~/code/shared/walt-bidder-0385/`, with SHA256SUMS. They
are not on Hugging Face yet: this Mac has no login there.
