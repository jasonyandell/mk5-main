---
title: "Do a unit's leading and following positions belong together? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: running
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-why-votes-oppose-2026-12-27]].

## The plan, sealed before the fresh nets were read this way

**Question.** A layer-2 unit in a net that both leads and follows is strong in some positions when I lead and in others when I follow. Is that one idea met in two places, or two ideas in one unit? The last page left it open: blind readers paired opposite-voting units' names 8 of 12 on one draw and 0 of 12 on another.

**What changes.** Units are drawn at random, not from the extremes. "Following" is split into the kinds that page found to be different jobs. And a check with no language model stands beside the readers.

**Nets.** The same 40 fresh small nets (seeds 100 to 139; two ReLU layers of 16 and 8, 346 input bits, one head for leading, one for following, target Walt's soft choice). Seen before: the older page's averages and 24 units, which are left out of the draw. The pilot nets (seeds 0 to 7) were used to build everything.

**Kinds of position**, always with a choice of tiles: I *lead*; a *trump* was led and I must follow with one; an off tile was led and I can follow *suit*; or I am out of it, hold a trump and something else, and may *ruff*. (Free throw-offs are left out.)

### Part 1: the machine's check, all 320 units
For each following row, take the seat a moment earlier as if the lead were mine, and ask all eight units what they would say there. Which of the eight readings goes best (correlation, up to 6,000 held-out rows of a kind) with this unit's activation on the following row? **Own first**: the share of units whose own reading wins. Chance is about one in eight (one over the units awake).

| own first, pilot nets | trump | suit | ruff |
|---|---|---|---|
| untrained twins: one function in every position | 0.98 | 1.00 | 1.00 |
| trained **only to follow** (40 fresh nets of these are trained for this page) | 0.63 | 0.94 | 0.93 |
| **plain**: trained to lead and to follow | 0.47 | 0.65 | 0.66 |
| coded: the follower's bits are scrambled | 0.18 | 0.19 | 0.20 |
| coded, untrained | 0.32 | 0.36 | 0.38 |

The scramble keeps each block's bit count and the three small blocks (side, place, who is winning), so even an untrained coded unit is tied to itself a little.

Predictions, by net, 95% t intervals:
- **M1 (instrument).** Plain less coded, above 0 in each kind. Nearly built in: plain nets read both jobs through the same weights.
- **M2, primary of this part.** Follow-only less plain, above 0 for suit and for ruff: having to lead as well pulls a unit's two readings apart. (Pilot +0.28 [0.18, 0.38] and +0.27 [0.05, 0.49]; trump +0.16 [-0.06, 0.39], no prediction.) Follow-only nets are not a net's *own* second job: their leading reading is never used. They say how far apart learning to follow alone puts the two.
- **M3.** Coded less its untrained twin, three kinds averaged, below 0: with no shared language, training does not make a tie, it wears one away (pilot -0.16 [-0.29, -0.03]).

One row cannot tell whether a void shown in this trick was already known. We erase it, and give the same numbers with it kept. (The last page's version also erased parts of other voids; repaired.)

### Part 2: 60 trained units and 24 untrained ones, read
**Draw.** Trained: at random among units doing at least 0.06 of layer 2's work in both jobs and awake in at least 1% of each kind; five groups of 12. Untrained: at random among units awake in 1% of each kind; two groups of 12. No two of a group from one net.
**Names.** Four a unit, one for each kind, from the rows of that kind only; *strong* is half the 99.9th percentile there. The namer (`claude-opus-5-6`, no tools) revises twice with its hits, misses and false alarms on fit deals; no call holds two kinds of one unit; it is told nothing of units, pairs, votes or training. The best of three attempts on fit deals is kept and scored on unseen deals. Six control dials are mixed in.
**Matching.** For each group and each two of the four kinds, three fresh readers pair the 12 sentences of one kind with the 12 of the other. Chance is one in 12, by reshuffling whose sentence is whose within a group; one reshuffle of the leading names serves all three leading pairs, since they share a list. Intervals resample units. Three readers are one model asked three times, so we also count units matched by most readers.
- **G1 (gate).** Control names: median at least 0.70 on unseen deals. Otherwise the names are reported, not read.
- **G2 (gate).** Untrained units' leading names are matched to their following names above chance, p < 0.05. They are one function by construction; if readers cannot match *them*, the method cannot see belonging and N1 to N4 are not read.
- **N1, primary of this part.** Trained units' leading names are matched to following names (three kinds pooled) above chance, p < 0.05.
- **N0.** Untrained units are matched more often than trained ones, interval above 0.
- **N2.** Two following names of a trained unit are matched more often than a leading and a following one, interval above 0. Shared trick words ("an opponent is winning") could do this alone.
- **N3.** Units whose names are matched are those the machine's check ties together (own correlation less the other seven's mean): rank correlation, interval above 0. Also given with name scores held fixed.
- **N4**, no prediction: does matching go with the likeness of the two jobs' votes? The last two draws gave opposite answers. With 60 units the interval is about ±0.26 wide each way: it can show a strong tie like the ones those draws suggested, or rule one out, not settle a weak one.

**Rehearsal** (39 pilot units, one revision, chance 0.13, no untrained units, free throw-offs still in the trump kind): control names 0.73; leading with following matched 0.25 [0.17, 0.32], following with following 0.61 [0.51, 0.72]; N3 +0.21 [-0.13, 0.51]; N4 +0.04 [-0.28, 0.36].

### What each outcome says
- **Being matched above chance is no praise for training**: an untrained unit is matched by construction. What matters is how far below the untrained mark training leaves it.
- M2 holds: the second job, not only learning to read the trick, moves the two positions apart. It does not say that they became unrelated.
- N1 holds: a reader can see something shared, which may be an idea or only cues such as tiles held, the count layout or the contract. We will read the matched names and say which.
- N1 fails with G2 passed: the tie the machine sees is not in our words for it. Poor names would do this too; the name scores of the two sets say how likely that is.
- N3 fails: not shown that readers and machine see the same tie. It may be low power.
- None of this tells packing from growth. Watching units grow would.

### Review before sealing
A fresh Opus reader read the essay, the last page, the plan and the code, and ran the pilot. All five of its musts are taken: the untrained coded nets as M3's baseline (our first M3, "a tie forms where none is given", was wrong: it is worn away); the follow-only nets, without which M2 showed nothing about two jobs; free throw-offs taken out of the trump kind; one reshuffle for the leading pairs; silent units no longer scored as untied. The untrained units in part 2 answer its caveat that N1 had no comparator. It has not seen this version.

**Sealed files** (sha256, first 16): `common.py` 9e6e3258de7e7581 · `own.py` d602cb358dfa83c6 · `prep.py` e37b7ea363ae5cc0 · `name.py` 47fc613890f6d578 · `match.py` c95d9d2d2887c5db · `grade.py` 2fa1bf03c1a4ca8e · `name_brief.md` 2780e6e41cd0b488 · `match_brief.md` e96ea9d3fb423c85

