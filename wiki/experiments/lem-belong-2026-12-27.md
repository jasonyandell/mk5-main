---
title: "Do a unit's leading and following positions belong together? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-28
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-why-votes-oppose-2026-12-27]].

**The short answer: a unit starts as one thing in both jobs, and in nets trained on both, a good part of that is lost.** Ask which of a net's eight units, reading the same seat as leader, best matches what a unit does there as follower. Chance is 0.13.

| its own reading comes first | trump led | off led, can follow suit | may ruff |
|---|---|---|---|
| untrained | 1.00 | 1.00 | 1.00 |
| trained only to follow | 0.72 | 0.92 | 0.92 |
| **trained to lead and to follow** | **0.48** | **0.63** | **0.60** |
| trained on both, no shared language | 0.15 | 0.15 | 0.17 |

- **Off trumps, learning to follow alone hardly breaks the tie; two jobs in one small net take it about half way down.** Under a trump lead, following alone already costs much of it. Two jobs also have less room each than one, and we did not separate that.
- **What remains is not just the deal's count layout.** With the layout held fixed, a unit's own reading still comes first for 0.43, 0.71 and 0.71 (checked afterwards).
- **About names we have leads, not findings**: our control gate failed, 0.68 for the 0.70 we asked. Blind readers matched a unit's leading and following names 0.18 of the time in trained nets and 0.79 in untrained ones (chance 0.08). Units that vote opposite ways were not clearly matched more or less than others.

**Followed up 2026-12-28** in [[lem-tie-2026-12-28]]: the second job costs tie even with room to spare, and the count layout is much of the tie's *strength*, though not of which reading comes first.

All three sealed predictions about the machine's check held. Those about names and readers get no verdict, because of the gate. The plan comes first, then the results.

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

## Results

### Part 1: the machine's check, 40 nets an arm, 320 units
Own first, means over nets, 95% t intervals; chance 0.13.

| | trump | suit | ruff |
|---|---|---|---|
| untrained twins | 1.00 | 1.00 | 1.00 |
| trained only to follow | 0.72 [0.67, 0.76] | 0.92 [0.89, 0.95] | 0.92 [0.89, 0.95] |
| **plain: leads and follows** | **0.48** [0.43, 0.53] | **0.63** [0.57, 0.69] | **0.60** [0.55, 0.65] |
| coded, untrained | 0.30 [0.26, 0.35] | 0.32 [0.25, 0.38] | 0.35 [0.29, 0.41] |
| coded, trained | 0.15 [0.10, 0.19] | 0.15 [0.12, 0.19] | 0.17 [0.13, 0.21] |

| sealed | trump | suit | ruff | |
|---|---|---|---|---|
| M1 plain less coded (instrument) | +0.33 [0.26, 0.40] | +0.48 [0.40, 0.55] | +0.43 [0.36, 0.50] | holds |
| M2 follow-only less plain | +0.23 [0.16, 0.31], no prediction | +0.29 [0.22, 0.35] | +0.32 [0.26, 0.38] | holds |
| M3 coded less its twin, kinds averaged | | | −0.17 [−0.23, −0.10] | holds |

With shown voids kept, every verdict is the same (M2 +0.15, +0.26, +0.32; M3 −0.17).

- **Off trumps, learning to follow hardly separates the two readings; having two jobs does.** The leading reading of a follow-only net is never used, so nothing pulls on it. "Hardly" is about coming first: the reading's own correlation does fall, from 0.73 untrained to 0.60 (suit).
- **Under a trump lead**, following alone already takes it to 0.72, and both jobs to 0.48.
- A tie remains, far above the coded nets.
- We cannot say the leading job *as such* does it. Eight units with two jobs also have less room than eight with one, and no wide nets were tried.

**Is the tie only the count layout?** (after the results, the second reviewer's check, rerun by us) Which tiles are count is fixed for a whole hand, so it could tie the two readings by itself. Taking each of the six layouts' means out of every activation:

| own first, layout held fixed | trump | suit | ruff |
|---|---|---|---|
| trained only to follow | 0.71 [0.64, 0.78] | 0.94 [0.91, 0.97] | 0.94 [0.91, 0.97] |
| **plain** | **0.43** [0.37, 0.49] | **0.71** [0.64, 0.77] | **0.71** [0.64, 0.77] |
| coded, trained | 0.10 [0.06, 0.13] | 0.12 [0.08, 0.16] | 0.14 [0.09, 0.18] |

No. Off trumps the tie is, if anything, clearer without it.

### Part 2: names
**The gate failed, narrowly.** The six control names have a median of 0.68 on unseen deals; we had asked for 0.70, and four of the six are below that. By the plan, the names are *reported, not read*: no sealed prediction below counts as held or failed, and what we say of them is a lead to follow up. (The rehearsal had 0.73 on the same dials.)

Mean name scores on unseen deals: trained units 0.49 leading, 0.54, 0.47 and 0.47 following; untrained 0.29, 0.28, 0.25, 0.24.

| matched by blind readers (chance 0.08) | trained | untrained |
|---|---|---|
| leading with following | **0.18** [0.13, 0.23] | **0.79** [0.70, 0.87] |
| ... with a trump led / following suit / ruffing | 0.17 / 0.21 / 0.15 | 0.72 / 0.75 / 0.89 |
| following with following | **0.54** [0.46, 0.62] | 0.62 [0.50, 0.74] |
| ... trump and suit / trump and ruff / suit and ruff | 0.41 / 0.46 / 0.76 | 0.49 / 0.47 / 0.89 |

| what the plan asked | value |
|---|---|
| G2 untrained leading names matched above chance | p < 0.001 |
| N1 trained leading names matched above chance | p < 0.001 |
| N0 untrained less trained | +0.61 [0.51, 0.71] |
| N2 following pairs less leading pairs, trained | +0.36 [0.28, 0.45]; untrained −0.17 [−0.30, −0.04] |
| N3 matching goes with the machine's check | +0.15 [−0.14, 0.40]; name scores held fixed +0.06 [−0.21, 0.33] |
| N4 matching goes with likeness of votes | +0.14 [−0.12, 0.38]; rehearsal +0.04 [−0.28, 0.36] |

- *A lead:* untrained units, one function by construction, are matched four times in five although their names score about half as well. So this method can see a unit's unity. It does not follow that trained units have lost theirs to the same degree: their following names mostly say *partner is winning* or *an opponent is winning*, which no leading name can say and which makes twelve sentences look alike.
- **The disagreement that started this is not explained.** Drawn at random, the most opposite third of units is matched 0.14 and the most alike third 0.21; in the rehearsal, 0.21 and 0.22. So we see no strong tie to likeness, beyond about 0.4, and a weak one is open. But at rates like these, the 8 of 12 opposite units matched on the last page would be very unlikely by luck (under 0.001). That draw was of extremes, and its names pooled all kinds of following.

### What matched names share (after the results, not sealed)
The kept predicates say which tiles a name asks to be count, such as *the 6-5 is a ten in this deal*.

| leading and following names | trained | untrained |
|---|---|---|
| name a count tile in common: share of a unit's pairs | 0.32 (0.15 for two different units) | 0.12 (0.03) |
| matched, when they do | 0.32 (58 pairs) | 1.00 (9 pairs, 4 units) |
| matched, when they do not | 0.11 (122 pairs; reshuffled 0.08, p = 0.16) | 0.76 (63 pairs) |

- **Readers of trained units lean on the count layout**: 55 of their 95 right matches are pairs that share a count tile. Sharing one is itself some sign of belonging, so this is not a clean split of cue from substance.
- **The machine sees a tie that our names mostly do not carry.** Without the layout the machine's tie stands (table above) and the readers' nearly goes. What it consists of, we have not named.

## What we make of it
- **For the essay, a mixed answer.** It says a neuron's meanings sit together because the network finds them similar. Here two jobs share a unit from the start, for no reason of meaning, and training on both wears some of that sharing away. A real tie stays, and we have not put it into words. That is a gap in our words before it is packing. A weak shared idea our names miss would look like this, and so would growth from a common origin that has gone far. Watching these units grow, from the start, would tell them apart.
- **For reading Lem.** Name a unit by kind of position. And do not take the first cue two names share for what the unit is about: here it was the count layout, and the tie did not need it.

**Scope.** Small plain ReLU nets (16 and 8 units), no residuals or normalization, which the essay blames for mixed units; one position at a time, uniform beliefs, no history of how others play, tiles named relative to trump, one teacher (Walt). Only the positive pole is named, and *strong* is set within a kind. The three readers are one model asked three times. What we learned from these nets, not all of 42, yet.

**Review.** Before sealing, one fresh Opus reader who had read the essay (see the plan). After the results, a second, who also read it and checked every number: one was off by 0.01. It overturned our first account, which said that what remains is the count layout, that training pulls the readings "most of the way" apart, and that the earlier disagreement was small samples. It also found us reading names after their gate had failed. All are repaired here, and the layout check is its own. Nobody has reviewed this version.

**Evidence:** `scratch/lem/belong-2026-12-27` on Jason's Mac (scripts, prompts, answers, grades, the rehearsal), with the follow-only nets in `scratch/lem/whole-2026-12-27/nets`; the public upload waits on a Hugging Face login. Sealed at fb654ca8.
