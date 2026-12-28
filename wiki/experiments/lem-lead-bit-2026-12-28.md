---
title: "A unit that reads 'I lead': does it need two names, and when does it learn to? (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: active
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-tie-2026-12-28]].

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
