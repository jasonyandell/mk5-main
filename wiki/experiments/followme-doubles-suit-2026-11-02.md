---
title: Follow-me with the doubles a suit, and low — Zeb 0.5.0 plays declarations 8 and 10 for the family game (2026-11-02)
kind: experiment
first_seen: 2026-11-02
last_updated: 2026-12-27
status: complete
---

## Question

See [the screened follow-up](zeb-screen.md) for forecasts on either side of Shaker’s 0.85 cutoff.

Shaker (the family's 42 app, `~/code/plunge-next`) refuses a rule variant its computer player
cannot truthfully play, and Jason's rule for it is that the players are Walt and Zeb, nothing
heuristic. Twelve variants are refused today. The cheapest of them is **"Follow me: doubles a
suit"**: no trump; a non-double leads its high pip and only non-doubles of that pip follow; the
seven doubles are a suit of their own with the 6-6 on top. In the [[scenario-player]]'s core those
are the tables of **declaration 8**, derived in Rust and held equal to `forge.oracle.tables` by the
referee's parity test since the package's 0.1.0, and refused by `@jasonyandell/zeb` only because
nello uses the same algebra under a different goal.

Zeb 0.5.0 (merged 2026-12-27, not on npm) accepts 8 in `forecast`, `play` and
`analyze` and plans it exactly as it plans no-trump (9): a one-rung modeled Walt
(`walt:k1,n<worlds>,m8`), uniform worlds, never read. The second follow-me rule, **"doubles low"**
(no-trump's leads and follow sets, each double the lowest of its pip suit), is a new table,
**declaration 10**, added to `forge.oracle.tables` and the core in the same branch with every entry
for 0..9 unchanged (2,240 `can_follow` and `trick_rank` entries compared), and the package takes it
the same way. Declarations 0..7 and 9 answer as 0.4.1 did (the 38 old parity positions regenerate
byte-identically; four positions under 8 and three under 10 join them). Whole hands under 8 and 10
are played through the wasm by all four seats against an independent translation of Shaker's suit
algebra, legal sets and leaders equal at every play.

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

**400 deals per declaration** (seeds 70001–70400, the same deals under 8 and 9), contract 30, the
bidder at seat 0, every seat the package's non-pip plan at 160 worlds, planner seed = deal seed.
Rows: `scratch/followme-calibration-2026-11-02/{8,9}-0*.jsonl` (not on Hugging Face yet: this machine has no login); summary
`scratch/followme-calibration-2026-11-02/summary.json`; script `zeb/scripts/forecast_calibration.py` (its docstring is the
pre-registration).

| | declaration 8 (doubles a suit) | declaration 9 (no-trump, the reference) |
|---|---|---|
| realized make rate at 30 (the base rate) | 25.0% [21.0, 29.5] | 31.3% [26.9, 36.0] |
| mean forecast pmake30 | 31.2% | 33.1% |
| forecast − realized | **+6.2 [+2.3, +10.1] points** | +1.9 [−2.6, +6.2] points |
| Brier of pmake30 | 0.166 [0.150, 0.184] | 0.199 [0.180, 0.219] |
| Brier of the base rate (chance) | 0.188 | 0.215 |
| skill = base − Brier | +0.021 [+0.004, +0.037] | +0.016 [+0.001, +0.030] |

Reliability (bin of pmake30: n, mean forecast → realized [Wilson 95%]):

| bin | 8 | 9 |
|---|---|---|
| [0, .2) | 99: .155 → **.051** [.022, .113] | 64: .169 → .234 [.147, .351] |
| [.2, .4) | 212: .282 → .236 [.184, .297] | 237: .279 → .257 [.206, .317] |
| [.4, .6) | 61: .476 → .492 [.371, .614] | 64: .464 → .391 [.281, .513] |
| [.6, .8) | 20: .687 → .450 [.258, .658] | 24: .684 → .542 [.351, .721] |
| [.8, 1] | 8: .863 → .750 [.409, .929] | 11: .863 → 1.000 [.741, 1.0] |

Descriptive only (the play-out targets 30, not 42): pmake42 averages .036 under 8 against an
all-42 rate of .043 [.027, .067]; under 9, .075 against .120 [.092, .156]. Mean forecast margin
+3.0 against a realized −0.7 under 8; +3.6 against +3.0 under 9. Cost, descriptive: 400 deals of 8
took 618 CPU-s (55 s wall on 12 threads, 5.2e12 instructions), 9 took 513 CPU-s (45 s, 4.5e12).


**Declaration 10 (doubles low), the same 400 deals, run after the merge** (`scratch/followme-calibration-2026-11-02/10-00.jsonl`):
base rate 24.5% [20.5, 28.9]; mean forecast 31.1%; forecast − realized **+6.6 [+2.8, +10.5] points**;
Brier 0.157 [0.141, 0.174] against the base rate's 0.185; skill +0.028 [+0.012, +0.043]. Reliability:
[0, .2) 94: .154 → .043 [.017, .104]; [.2, .4) 211: .280 → .223 [.172, .284]; [.4, .6) 69: .466 → .420
[.311, .538]; [.6, .8) 21: .680 → .619 [.409, .792]; [.8, 1] 5: .859 → 1.000 [.566, 1.0]. Descriptive:
pmake42 .024 against an all-42 rate of .025 [.014, .045]; mean forecast margin +2.5 against −0.0 realized;
579 CPU-s, 51 s wall on 12 threads, 5.0e12 instructions. The same picture as 8: skill over the base rate,
and a forecast hot by six or seven points overall, where no-trump's is hot by two. In the lowest bin 8 is hot by
10 points and 10 by 11, while 9 runs 7 cold; in the next, 5, 6 and 2 hot.

**Reading.** All three forecasts carry skill over the base rate, and the skills are
indistinguishable at this size. Under 8 the forecast is **hot by about 6 points at contract 30**,
with the interval clear of zero, where under 9 it is hot by 2 with zero inside; the excess sits in
the low bins (hands forecast at 15% make 5%; at 28%, 24%), and the middle bin is on the nose. The
bins that decide a bid at Shaker's 0.85 cutoff hold 8 and 11 deals: too thin to grade. The base
rates differ too: a random seat-0 hand makes 30 one time in four under 8 and one in three under 9,
so the doubles-as-a-suit game is the harder one for the bidder in this field.

**What follows for Shaker.** 0.5.0 is fit to play the rule (the tables and the plan are the
referee's), and its bid forecast under 8 is a little bolder than its own play delivers at the low
end. Shaker's 0.85 cutoff already guards the top end; a table that wants the family's temperament
under this rule could raise it, and that is a measurement, not a guess, once the top bins have
deals in them (a follow-up at ≥ 2,000 deals, or a study sampling hands the forecast rates ≥ .8).

**Caveats from the worker's report** (in full: Appendix A of `HANDOFF-shaker-variants.md` at commit `ff3a3d15`).
`skill` here is the base-rate Brier minus the Brier, an absolute difference (the Brier skill score
1 − Brier/base would read 0.113 for 8 and 0.076 for 9); the base-rate baseline uses the in-sample
realized rate, which the forecaster cannot know, so it is slightly generous. Exploratory, not
registered, paired over the same 400 hands: gap 8 minus gap 9 = +0.043 [−0.009, +0.095], skill 8
minus skill 9 = +0.005 [−0.014, +0.025]: 8 is optimistic on its own, but at this size it is not
resolved as more optimistic than 9. Inside the forecast the other three seats are modeled as
rung-0 players (8 worlds, a 4-play horizon) while at the table they are full rung-1 planners; that
mismatch is one candidate cause of the optimism, untested, and 9 shares it. Build provenance: the
8 and 9 rows ran on the main venv's core (source at `7fb5ef06`), the 10 rows on the worktree's core
with declaration 10; the 8 and 9 pilots (24 seeds each) replayed on the declaration-10 core agree
row for row, so the two builds answer identically on 8 and 9. The next measurement that matters is a
screened sample: forecast many deals, play out only those at pmake30 ≥ 0.5, to fill the bins where
bids are made.

## What it can and cannot say

Calibration here is against Zeb playing all four seats. It says whether 8's forecast is as honest a
number as 9's under the same opponents, not whether either is calibrated against the family's play;
the arena seats no human ([[book-assumptions]]).

## Links

[[scenario-player]] · [[zeb-030-confirmation-2026-10-14]] (the sibling measurement for 0.3.0) ·
[[shaker-variants]] (the survey of Shaker's twelve variants, the Shaker-side interface)
