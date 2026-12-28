---
title: "A unit that reads 'I lead': does it need two names, and when does it learn to? (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-tie-2026-12-28]].

**The short answer: one name serves a unit worse if it reads "I lead". The bit marks such units; it is only part of the cause.**

- **One name for both jobs keeps 0.72 of what two names score** in units that read the bit, against 0.87 in units that read it no more than an untrained unit does (difference -0.15 [-0.27, -0.03], sealed, our primary). Planted one-idea units keep 0.97, planted two-idea units 0.48.
- **It is the trick, its place bits included, and not the hands.** Read the same units as if the trick had never been played, and one name does as well as two (0.98).
- **The bit itself explains about a third.** Set it to *I lead* on following rows, and about a third of the gap between the two kinds of unit closes, measured by how well a unit's two readings of one seat agree.
- **The first layer learns the bit early, the second late.** Beyond ordinary reading of place, layer 1 has about half of it by step 10,000. Layer 2 has hardly any then (0.02), and most comes after (0.14 at the end).
- **Found afterwards, on both batches of nets: neurons that shut when I lead.** In 63 of 80 nets the first layer grows neurons that work only when I follow, 1.5 a net. Clear the bit and they come back on in leading rows, and that alone does more than half of the harm clearing the bit does to leading.

The gate passed, and all seven sealed predictions held; most had been seen on the old nets. The second reader changed several of our readings. The plan comes first, then the results.

## The plan, sealed before the fresh nets were read this way

**Where we were.** In small nets that both lead and follow, a unit's two positions come apart, and much of what the second job adds is one switch: the bit that says *I lead*. That page closed with a lead: a unit that reads this bit may need two names. Here we test it, and watch the bit being learned.

**Two ways to read a bit.** The bit can turn a unit's *volume* up or down and leave what it says alone. Or it can change *what* the unit answers to. Only the second calls for two names.

**Nets.** Two ReLU layers of 16 and 8, 346 input bits, one head for leading and one for following, target Walt's soft choice. *Old*: seeds 100 to 139, trained again with twelve checkpoints, and equal bit for bit to the older pages' nets at the end; everything was built on these. *Fresh*: seeds 200 to 239, trained for this page. Of the fresh nets we have seen the training loss and nothing else.

### Part 1: the machine's measures, every layer-2 unit, every checkpoint
On up to 3,000 held-out following rows of each of three kinds (a trump was led, I can follow suit, I may ruff), averaged over the kinds:
- **pull**: set the place bits to *I lead*, and to second, third and last; the mean absolute change in the unit from *lead* to the other three, in the unit's own standard deviations. **Other** is the same among second, third and last. **Pull beyond place** is pull less other. The rows become impossible positions; this tests the machine, not play.
- **signed push**: the mean change when the true place is rewritten to *I lead*, as a share of the unit's near-maximum.
- **content kept**: the correlation, over rows, of the unit before and after that rewriting. It is blind to a shift or a rescaling, so 1 means the unit still ranks the rows the same way.
- **tie** (the last page's own correlation): its reading of the same seat a moment earlier, as leader, with its activation as follower.
A unit counts at a step if it fires on 1% of the rows on both sides.

Predictions, 95% t intervals over nets:
- **M1.** The bit is learned late. Among units awake at both steps, pull at step 100,000 less at 10,000 is above 0 (old +0.15 [0.12, 0.19]), and so is **M1'**, the same for pull beyond place. (Old: beyond place is 0.00 untrained, 0.02 at 10,000, 0.14 at the end.)
- **M2.** It turns units down more than up when I lead: signed push at the end below 0. (Old -0.04.)
- **M3.** Much of the content is kept: in the top fifth by pull, content kept is above 0.5 at the end. (Old 0.76; bottom fifth 0.91; untrained 0.95.)
- No prediction: whether reading the bit and losing the tie follow one another in time (old: no clear order once firing is held), and whether a unit that reads the bit votes for different tiles in the two jobs (old: likeness of votes -0.16 in the top fifth, -0.03 in the bottom).

### Part 2: names
**Units.** Awake on 3% of leading and of *suit* rows (I follow and have the suit). Units that fire often read the bit more, so they are cut into thirds by firing share, and in each third 8 are drawn at random from the top fifth by pull on suit rows (**high**, 24 in all) and 8 from the bottom fifth (**low**, 24). Beside them:
- 12 **untrained** units;
- 16 **unplayed** ones: the first 8 high and 8 low units again, with their following rows replaced by the seat before the trick. That is one function of the seat over the same two mixtures of positions, so it says what the mixtures alone make two names gain;
- dials we planted: 8 with **one idea** (one function of the seat, at half the volume when I follow) and 8 with **two ideas** (one when I lead, another when I follow), both with noise from every input and more from the open trick.

**Rows.** Leading and suit rows are shown alike, as *my seat just before the trick*. The namer cannot see which is which, nor the open trick, and its language has no word for place or trick. So it can only name what the unit wants of the seat, and a sentence from one job can be tried on the other.
**Three names a unit**: from its leading rows, from its following rows, from half of each. *Strong* is half the near-maximum **within a job**, so a change of volume alone costs a name nothing. The namer (`claude-opus-5-6`, no tools) sees its own errors and revises twice; the best of three on fit deals is kept and scored on unseen deals (MCC at a fixed 5% strong share: 1 perfect, 0 chance).
**Gain from two names**: the two jobs' own names, each on its own job, less the one name on both. The one name sees half as many rows of each job, so even a one-idea unit may gain a little; the dials and the low units show how much.
- **G (gate).** Two-idea dials gain more than one-idea dials, interval above 0. If not, gains are not read. Passing shows only that easy cases are seen.
- **P1, primary.** The *share kept*: the one name's scores over a group, divided by the two names' scores. High less low, whole nets resampled, is below 0. (Rehearsal 0.70 against 0.87.) A ratio, because high units get poorer names and so have less to lose.
- **P1'.** The plain gain, high less low, firing share held fixed: given with no prediction, and again with the tie held. (Rehearsal +0.02 [-0.03, 0.07]; tie held -0.05 [-0.14, 0.02].)
- **P3.** Lending a unit the *other* job's name costs more in high units than in low, firing held: above 0. (Rehearsal +0.12 [0.06, 0.18].) This is close to the tie put in words, so it is a check and not a second finding.
- **P2.** The same 16 units gain more with the trick played than never played, interval above 0.

**Rehearsal** (old nets, before the review: units chosen by the old measure, quieter dials, no unplayed units): two-idea dials gain 0.44, one-idea dials 0.02, untrained units 0.01, low 0.06, high 0.09. The primary was changed from gain to share kept after seeing this, and before any fresh unit was named.

### Part 3: watching eight units
The first four high and four low units drawn that are awake throughout are also named at steps 10,000, 20,000 and 45,000, in all three views. Every name is tried on every step. We read them by hand and tell what happened. No prediction. Their first 10,000 steps are not seen, and by then a unit has lost its start.

### What each outcome says
- P1 holds: a unit that reads the bit is worse served by one description in our seat words than one that does not. Not that it has two meanings: two names may be one idea in words we lack.
- P1 fails: if its lower end is above -0.05, the last page's advice (look at the bit first) is withdrawn; otherwise it is not separated.
- If the plain gain vanishes with the tie held, the bit is one way to see what the tie already said.
- P2 fails: what two names gain comes from the two mixtures of positions, and says nothing of the unit.
- None of this tells packing from growth by itself.

**Scope.** Small plain ReLU nets with no residuals or normalization, the kind the essay expects to be messy; one position at a time, uniform beliefs, tiles named relative to trump, one teacher (Walt), one kind of following in the names. Names see only the seat, so what a unit reads of the open trick lowers every following name.

### Review before sealing
A fresh Opus reader read the essay, the last page, this plan and the code, and ran checks on the old nets. It found that our measure of reading the bit was largely how often a unit fires; that a prediction about the bit bringing the leading name back could hardly succeed even with a perfect name (dropped); that our claimed order in time, bit first and tie second, did not survive holding firing fixed (dropped); that high and low units differed in firing (now drawn alike); and that two of our readings did not follow. The unplayed units, the noisier dials and the control for place in general are its ideas. It has not seen this version.

**Sealed files** (sha256, first 16): `common.py` 9e6e3258de7e7581 · `train.py` 879f823a873c6b6c · `grow.py` 6e3d17a670f96c9b · `machine.py` ca242fe4b166176b · `seat.py` 229810d4bce5d0a1 · `prep.py` 7dfae3848074b273 · `name.py` 5290869da899eab4 · `name_brief.md` f141a123a4f985b9 · `grade.py` 8398f79900e7e148

## Results
Forty fresh nets, 24 high and 24 low units. Sealed at 1e2e976a, before the fresh nets were read.

### Part 1: learning the bit

| all units awake, three kinds averaged | step 0 | 4,000 | 10,000 | 30,000 | 100,000 |
|---|---|---|---|---|---|
| pull of *I lead* (standard deviations) | 0.20 | 0.27 | 0.31 | 0.39 | 0.46 |
| the same among second, third, last | 0.20 | 0.26 | 0.28 | 0.30 | 0.32 |
| content kept | 0.95 | 0.92 | 0.90 | 0.85 | 0.81 |
| tie | 0.75 | 0.37 | 0.36 | 0.35 | 0.33 |

| sealed | | |
|---|---|---|
| M1 pull, step 100,000 less 10,000, same units | +0.18 [0.15, 0.22] | holds |
| M1' the same beyond place in general | +0.12 [0.09, 0.16] | holds |
| M2 signed push at the end | -0.03 [-0.05, -0.02] | holds |
| M3 content kept, top fifth by pull (bar 0.5) | 0.73 [0.70, 0.77] | holds |

- **M1 is about layer 2.** There, pull beyond place in general is 0.00 untrained, 0.02 [0.00, 0.05] at 10,000 and 0.14 [0.10, 0.17] at the end. In layer 1 (suit rows, the second reader's check, after the results) it is 0.00, 0.06 [0.04, 0.08] and 0.11 [0.09, 0.14]; on the old nets 0.00, 0.08 and 0.14. So the bit is read first in layer 1, and shows in layer 2 mostly later.
- M2's mean is small. 66 in 100 units are pushed down, 80 in the top fifth; about half of untrained ones are (old nets 68, 87, 50).
- **Votes** (asked without a prediction). In the top fifth by pull a unit's votes for tiles in the two jobs lean opposite, likeness -0.16 [-0.30, -0.02]; in the bottom fifth 0.10 [-0.02, 0.22]. Over all units, firing held, pull and likeness are unrelated: 0.00 [-0.12, 0.12].
- The tie is already down at step 4,000, before this. We found no order between the two within units: neither one at step 10,000 foretells the other at the end (both -0.05 or so, intervals across 0).
- M3 is an average. The lowest tenth of the top fifth keep 0.48 or less.

### Part 2: names

| | units | two names | one name | gain | share kept | the other job's name |
|---|---|---|---|---|---|---|
| dials, one idea | 8 | 0.62 | 0.60 | +0.02 [-0.07, 0.11] | 0.97 | 0.49 |
| dials, two ideas | 8 | 0.62 | 0.30 | +0.32 [0.23, 0.41] | 0.48 | -0.04 |
| untrained | 12 | 0.24 | 0.25 | -0.00 [-0.03, 0.02] | 1.01 | 0.21 |
| trick never played | 16 | 0.46 | 0.45 | +0.01 [-0.02, 0.04] | 0.98 | 0.43 |
| **low**: hardly read the bit | 24 | 0.37 | 0.32 | +0.05 [0.02, 0.08] | **0.87** [0.79, 0.94] | 0.23 |
| **high**: read the bit | 24 | 0.34 | 0.24 | +0.09 [0.06, 0.13] | **0.72** [0.64, 0.80] | 0.07 |

| sealed | | |
|---|---|---|
| G two-idea less one-idea dials, gain | +0.30 [0.19, 0.39] | passes |
| **P1** share kept, high less low | **-0.15 [-0.27, -0.03]** | holds |
| P2 gain, trick played less never played, same 16 units | +0.07 [0.02, 0.12] | holds |
| P3 cost of the other job's name, high less low | +0.13 [0.07, 0.19] | holds |
| P1' plain gain, high less low (no prediction) | +0.05 [0.01, 0.09]; tie held +0.02 [-0.01, 0.05] | |

- **High units sit about midway between the dials on share kept** (the dials' midpoint is 0.72); on plain gain they are nearer one idea. Unit by unit it is noisy: 12 of 24 high and 9 of 24 low units fall below the midpoint. So this is a difference between groups, not a test for one unit.
- P2 holds for the 16 units together; neither the 8 high (+0.09 [-0.01, 0.20]) nor the 8 low (+0.04 [-0.01, 0.10]) are clear alone. "Never played" also sets the place bits to *I lead*, so P2 does not separate the bit from the tiles.
- **How much is the bit itself?** (second reader, after the results) Set it to *I lead* on following rows and the top fifth's tie rises from 0.21 to 0.28, where the bottom fifth has 0.40 (old nets 0.22 to 0.31, and 0.49). The leading name's score there rises by 0.06 [0.02, 0.11]. So about a third of the gap in tie is the bit; the rest comes along with it.
- High units also read the other places more (0.37 against 0.27). With that and firing held, the difference in gain stays: +0.07 [0.01, 0.12].
- **The names are weak.** Two names score 0.34 to 0.37 where the dials reach 0.62, and following names see nothing of the open trick. What one name loses is what our seat words can see.
- With the tie held fixed, the difference in gain is not told from 0. The bit is one sign that a unit's jobs have parted, and says little that the tie does not.

### Part 3: eight units watched
Score of a name on leading and on following rows, 1 perfect. "Fours are trump" and the like are read back from the count layout.

- **One idea, sharpened (seed 204, unit 3, low).** At the end its leading name and its one name for both jobs are the same rule, and its following name nearly so, though no call saw two of them: *fours are trump, and the 4-4 is still out in another hand*. That name scores 0.96 leading and 0.29 following. Tried on earlier steps it scores -0.06 at 10,000, 0.38 at 20,000 and 0.72 at 45,000. (Its following name adds that the defenders still need 6 or more, and scores 0.85 and 0.23.) With fours as trump, the 6-4 is a ten and the second-highest trump: only the 4-4 beats it. The unit had been something else (long trumps in another layout) and was replaced between 10,000 and 20,000.
- **One job steady, the other changed (seed 220, unit 4, high; the bit moves it a full standard deviation).** Leading, it is one thing from step 10,000 on: *I am out of trumps, three or more trumps are gone, and the hand is still open* (each step's name scores 0.27 to 0.33 on every other step). Following, that name is worth 0.03. The following rows end on *fives are trump and I do not hold the 5-5*, which scores 0.02 or less up to step 20,000, 0.11 at 45,000 and 0.25 at the end.
- **A clear idea when following (seed 209, unit 2, high).** *Early, with more trumps than tiles of the off suit where, in most deals, the 5-5 lives* (0.45; the namer sees tiles renamed around trump, where that suit is "fours"). Its two names gain nothing over one (0.00). Reading the bit did not cost it a second name.
- **Leading comes round to following (seed 224, unit 3, low).** Following, it is about *fives are trump* throughout: the name from step 10,000 scores 0.30, 0.24, 0.27 and 0.32 at the four steps. On leading rows that same name rises from 0.14 to 0.31.
- Seed 222, unit 0 (high) has steady leading names (0.21 to 0.36) and no following name above 0.10. The other three have following names of 0.11 or less at the end; we cannot tell their story.

Eight units are examples, not a rate.

### Found afterwards: units that shut when I lead
Not sealed. Made on the fresh nets and then repeated on the old ones, which we had used to build the study but never read this way.

A first-layer unit is *following-only* if it fires on 5% of following rows and less than a tenth as often on leading rows.

| | fresh (seeds 200 to 239) | old (100 to 139) |
|---|---|---|
| following-only units a net, untrained | 0 | 0 |
| ... at step 10,000 | 0.8 | 0.7 |
| ... at the end, of 16 | 1.7 [1.4, 2.1] | 1.2 [0.9, 1.5] |
| nets with at least one | 33 of 40 | 30 of 40 |
| leading-only units a net, at the end | 0.3 | 0.3 |
| following-only units on: following rows | 0.47 | 0.49 |
| ... leading rows | 0.00 | 0.01 |
| ... leading rows, *I lead* bit cleared | **0.39** | **0.40** |
| cost of losing one: leading loss, following loss | 0.000, +0.023 | 0.000, +0.026 |

- **It is the bit that shuts them, not the empty trick.** They have a large negative weight on it (-3.6, where a tile in my hand has 0.3).
- They read the open trick most, and my hand and the count layout beside it. So this is a real division of labour, and it is learned: at step 4,000 the same units still fired on leading rows a fifth to a third as often as on following ones.
- There are far fewer leading-only units. Following rows carry an input leading rows lack, the open trick, and that may be why; we did not test it.
- **What the bit does for leading is, for the most part, to keep them quiet.** Clear it on leading rows, and nothing else:

| leading loss rises by | step 10,000 | the end, fresh | the end, old |
|---|---|---|---|
| bit cleared | 0.03 | **0.20** [0.14, 0.25] | 0.18 [0.14, 0.23] |
| cleared, but the following-only units kept shut | 0.03 | 0.09 [0.08, 0.11] | 0.11 [0.09, 0.14] |
| only the following-only units hear the change | 0.01 | **0.13** [0.07, 0.19] | 0.11 [0.05, 0.16] |

  A leading row with the bit cleared is an impossible input, so this is the machine's dependence, not a cost in play.
- The bit's effect on layer 2 when I follow is spread out: the strongest first-layer unit carries 0.20 of it, the top three 0.39.

## What we make of it
- **For reading Lem.** The last page's lead stands, for groups: units that read *I lead* are served worse by one name. For one unit, look at whether its two readings of a seat go together; that says as much.
- **For the essay.** Its picture of a neuron is control flow. The nearest thing here is in the first layer: neurons for one job that a single input shuts in the other. Two names are two descriptions in our seat words, not two meanings, and our names are too weak to say what the rest is. We did not see where the layer-2 units began, only step 10,000 on, and by then they have changed what they read.
- **Next.** Name the following-only first-layer units. They have one job by construction, so one good name each should do. (Tried in [[lem-following-only-2026-12-28]]: a bit more than half have one, which is no better than other units.)

**Scope.** These nets (small, plain, no residuals or normalization), these inputs (one position, uniform beliefs, no history), one teacher, one kind of following row in the names, one namer. The names' intervals resample nets, not deals. What we learned from these nets, not all of 42, yet.

**Evidence:** `scratch/lem/bit-2026-12-28` on Jason's Mac (scripts, nets, names, tables); the public upload waits on a Hugging Face login. Sealed at 1e2e976a.

**Review.** Before sealing, one fresh Opus reader who had read the essay (see the plan). After the results, a second, who also read it and checked every number. The tables were right and the readings were not: we had written that the bit is learned late (true of layer 2 only), that most units sit nearer one idea, that the two names of unit 204/3 are the same sentence, and we had left out the votes and how little of the gap the bit itself explains. All are repaired. The cleared-bit table was made after that, and nobody has reviewed this version.
