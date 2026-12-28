---
title: "Training makes a wide net's second layer mostly gates held shut by negative weights (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). It seals a lead from [[lem-names-inputs-2026-12-28]].

**The short answer: yes, and training does it, mostly late. In nets of 128 and 64 neurons, 0.89 [0.89, 0.90] of what separates the rows where a second-layer neuron is on from the rows where it is silent is negative weights letting go (untrained 0.39). Brakes decide whether it fires; positive weights mostly decide how much (found afterwards). A net with only negative weights between its layers plays closer to Walt than one with only positive ones, and in nets of 32 and 16 it is the other way round.**

## The plan, sealed before the fresh nets were read

### Where we were
A second-layer neuron adds up what the first layer hands it, with weights of both signs: *drivers* push it up, *brakes* hold it down. In nine old nets we asked what separates the rows where such a neuron is on from the rows where it is silent. In nets of 128 and 64 units a median 0.94 of the difference came through negative weights: brakes letting go. In untrained nets it was 0.53. That was found after the results, on nets already open.
The essay says to think of a neuron less as a noun than as a gate, by what it lets through and what it keeps out, and that the negative votes are shaped by learning too. **Is a trained wide net's second layer mostly gates held shut by brakes, does training make that, and how well does a net do without negative weights there?**

### The nets
Nets on the rows and target of Zeb's field net, 450,000 steps of 256 rows, 128 and 64 ReLU units (also 32 and 16, and 128 and 35 for P11), sixteen fresh seeds a size. Four arms share a start, up to sign, and every batch:
- *plain*: as the field net is trained.
- *drivers*: every weight between the two layers of units is held at 0 or more.
- *brakes*: every such weight is held at 0 or less. A unit is on by its bias until something stops it.
- *mixed*: each such weight keeps the sign it started with, about half and half. The control for holding signs at all.

In the last three each unit's bias starts where it is on for half the rows. All other weights are free. So *drivers* is not a net without inhibition: the first layer can still be braked by the input, build a unit for "not X", and drive with it.
*Centred* nets are the four arms again at 128 and 64, with the second layer fed the first less its mean at the start. They can express exactly the same functions, but held signs do not push all of a unit's input one way at the start, so fewer units die.

Pilot: seeds 526 to 529 in every size, and 510 to 517 at 128 and 64; those were meant to be fresh, but we saw a line of their training loss. Fresh: seeds 530 to 545, training as this is sealed. None of their nets, readings or logs has been opened.

### What is read
40,000 held-out rows with a choice (deals no net trains on). *Trained* means the mean of the last three saved weights. Plain nets are read at twelve steps on the way. A unit counts if it is on in 0.1% to 99.9% of rows. Each net gives its median over units (the mean for shares of silent rows); intervals are t over nets, paired by seed.
- **Share**: of the rise in a unit's mean input from silent rows to rows where it is on, the part that comes through negative weights. *Shuffled*: the weights dealt out again among the unit's live feeders, at the same firing rate. *Untrained*: the net's own start, each unit cut to be on as often as the trained unit is, so that a rarer unit is not mistaken for a braked one.
- **Edge**: the same between the tenth of on rows where the unit is weakest and the tenth of silent rows closest to firing.
- **What keeps a silent row out.** For each silent row, let the brakes go to their mean on the unit's on rows; or raise the drive to its mean there. The row is kept out by *brakes* if only the first would switch the unit on, by *lack of drive* if only the second would, by *either*, or by *both* together if neither alone would.
- **Loss** beyond Walt's own, and *regret*, points of mean margin between Walt's best tile and the net's.
- **Frozen**: a trained plain net whose brakes (or drive) are held at their mean over all rows, each unit's bias moved to keep its firing rate. Beside each, a random set of each unit's feeders, of either sign, whose part varies as much.

### Predictions
128 and 64 units, not centred, unless said. In brackets the pilot: seeds 526 to 529, four nets a size, so its own intervals are wide.
- **P1, primary. Training makes the brakes.** *Plain*: the share is above 0.75, lower end [0.90], and above the untrained one by more than 0.3, lower end [0.90 against 0.41].
- **P2. They come late.** From step 10,000, when nine tenths of the gain in regret is made, to the end the share rises by more than 0.2, lower end [0.57 to 0.90; untrained 0.42, 0.41].
- **P3. It is the size of the brakes more than their wiring.** Shuffled weights keep more than 0.75 of the rise in share over the untrained net, lower end of the ratio of means [0.91].
- **P4. Brakes keep silent rows out, and training does that.** *Brakes only* less *lack of drive only*, share of silent rows, trained less untrained: above 0.4, lower end [trained 0.50 against 0.10; untrained 0.19 against 0.39].
- **P5. Even at the edge.** The edge share is above the untrained one by more than 0.2, lower end [0.65 against 0.35].
- **P6. It goes with width.** Share at 128 and 64 less share at 32 and 16, above 0 [0.90 against 0.75].
- **P7, primary. A net does better with only brakes than with only drivers** between these layers. Loss, *brakes* less *drivers*, below 0, upper end [-0.0095; the loss of *plain* is 0.085]; and in the centred nets too, where every unit lives [-0.0042]. Dead units are part of it: the gap is wider uncentred than centred by more than 0.002 [0.0053].
- **P8. All brakes is better than signs dealt at random.** Loss, *brakes* less *mixed*, below 0, upper end [-0.0039].
- **P9. All brakes comes close to free signs.** Loss, *brakes* less *plain*, below 0.004, upper end [+0.0019].
- **P10. In a narrow net it matters less.** The gap of P7 at 128 and 64 less the gap at 32 and 16, below 0, upper end [-0.0095 against +0.0004]. The narrow nets also have few dead units, so this cannot tell width from death.
- **P11. Uncentred, live units are the account.** About 35 of the 64 units of a *drivers* net are live. Loss, *brakes* with 35 units in all less *drivers* with 64: within 0.003 of 0, whole interval [0.0000].
- **P12. For how much it moves, the net leans harder on its drive.** The brakes carry nearly all of the movement of a unit's input. Freezing the drive costs more loss than freezing a random set that moves as much, by more than 0.02, lower end [0.184 against 0.135, whole 0.085]; freezing the brakes costs less than its random set does, below 0, upper end [0.268 against 0.284].

**A small reading, no prediction.** The first five live second-layer units of the plain net of seed 530: their three hardest brakes and the hardest driver, each with the word of our list that fits it best, and which of the brakes were there at step 10,000.

### What each outcome says
- P1 fails: the lead was an accident of nine nets.
- P1 holds and P7 fails: brakes are how such nets happen to be built, and drivers would serve as well.
- P7 fails in the centred nets only: what drivers-only nets lack is a good start, not brakes.
- P11 holds: uncentred, the number of live units is enough to explain P7, and only the centred gap speaks for brakes.
- P3 holds: "brakes" is a statement about how large the negative weights grow, not yet about which feeder brakes which unit.

**Scope.** Plain ReLU nets of two hidden layers, one teacher, imitation of Walt only, one position as input. "Brake" is about the weights between these two layers. Nothing here tests packing or names a unit.

### Review before sealing
A fresh Opus reader read the essay, the page with the lead, this plan and the code, and tested the pilot. It found no scoring bug and five things to change, all taken. Our freezing test would have held for a trivial reason: the brakes carry nearly all of a unit's movement, so any freeze that large hurts; beside random sets of the same size the order turns round (P12). Our first "near the edge" measure compared the closest silent rows with *all* on rows and so mixed in strength; edge against edge the brakes lead there too (P5, which first said the two share the work). Untrained nets now stand beside every share. The centred nets are its idea, against the rival that drivers-only nets merely have dead units. And "a net without brakes" became "without negative weights between these layers". It has not seen this version.

**Sealed files** (sha256, first 16): `train.py` 69285876cc712aba · `read.py` 6193a94e0d54b8e0 · `grade.py` 7adcc77fecf6c602 · `show.py` 8c5544ef3de67719 · `small.py` 960397aba20f3799.

## Results

Sixteen fresh nets an arm and size. Sealed at 9833d10 (desk repo) before any was read. Fifteen of the sixteen sealed parts held; P7's last part failed.

| sealed | fresh nets | |
|---|---|---|
| **P1** share, trained | 0.895 [0.887, 0.903] | holds |
| less untrained | +0.505 [0.484, 0.527] (untrained 0.39) | holds |
| **P2** share, end less step 10,000 | +0.348 [0.334, 0.362] (0.55 to 0.90) | holds |
| **P3** part of the rise that shuffled weights keep | 0.93 [0.89, 0.96] | holds |
| **P4** silent rows, *brakes only* less *lack of drive only*, less untrained | +0.597 [0.577, 0.618] | holds |
| **P5** edge share less untrained | +0.401 [0.357, 0.444] (0.70 against 0.30) | holds |
| **P6** share, 128 and 64 less 32 and 16 | +0.072 [0.016, 0.127] (0.89 against 0.82) | holds |
| **P7** loss, *brakes* less *drivers* | -0.0072 [-0.0085, -0.0059] | holds |
| the same, centred | -0.0044 [-0.0052, -0.0036] | holds |
| first less second, below -0.002 | -0.0028 [-0.0045, -0.0011] | **fails**: right direction, margin not cleared |
| **P8** loss, *brakes* less *mixed* | -0.0032 [-0.0043, -0.0022] | holds |
| **P9** loss, *brakes* less *plain*, below 0.004 | +0.0028 [0.0018, 0.0039] | holds, narrowly |
| **P10** gap of P7 less the same at 32 and 16 | -0.0106 [-0.0126, -0.0085] | holds |
| **P11** *brakes* with 35 units less *drivers* with 64, within 0.003 | +0.0011 [-0.0002, 0.0025] | holds |
| **P12** drive frozen less its random set | +0.060 [0.056, 0.064] | holds |
| brakes frozen less their random set | -0.020 [-0.029, -0.011] | holds |

**What keeps a silent row out** (means over units): brakes alone 0.49 (untrained 0.19), lack of drive alone 0.11 (0.40), either 0.03, both together 0.37.

**What each net loses** (beyond Walt's own; in brackets regret, points a play):

| | *plain* | *mixed* | *brakes* | *drivers* |
|---|---:|---:|---:|---:|
| 128 and 64 | 0.0850 (0.337) | 0.0911 (0.361) | 0.0878 (0.347) | 0.0950 (0.372) |
| live second-layer units | 0.82 | 0.76 | 1.00 | 0.61 |
| the same, centred | 0.0834 (0.331) | 0.0891 (0.351) | 0.0869 (0.343) | 0.0913 (0.357) |
| live | 1.00 | 1.00 | 0.97 | 1.00 |
| 32 and 16 | 0.1332 (0.534) | 0.1363 (0.547) | 0.1379 (0.557) | 0.1345 (0.532) |

**Frozen**, loss (whole 0.085): brakes 0.282, a random set that moves as much 0.302; drive 0.191, its random set 0.131.

### What we make of it
- **Training turns most second-layer neurons into gates held shut.** At the start, the rise from silent to on comes as much from drivers as from brakes. After training nine tenths of it is brakes letting go: 0.61 to 0.99 from the tenth to the ninetieth percentile of 835 units, above 0.75 in 0.79 of them. Even between near misses and the weakest firings it is 0.70. Half of all silent rows are kept out by brakes alone.
- **Brakes decide whether, the drive mostly decides how much** (found afterwards, by the second reader). Over all rows the brakes are 0.99 of the variance of a unit's input. Among the rows where the unit is on, 0.74 [0.72, 0.76] of it is the drive's.
- **It is mostly a late refinement.** At step 10,000 the net has 0.92 of its whole gain in regret. By then the share is 0.55, against 0.43 for an untrained net at the same firing rates; at the end it is 0.90. The same units change: it is not new ones joining (0.55 to 0.90 for units live at both times). Over those steps a unit's summed negative weights grow from 10 to 33 and its positive ones from 7 to 11, while first-layer units go from being on in 0.51 of rows to 0.28. The three brakes that end up hardest already had a negative weight at step 10,000 in 0.79 of cases (0.60 at the start), but were 15 times smaller. (All found afterwards but the share's rise.)
- **It is how large the brakes are, not a special wiring.** Deal the same weights out at random and nearly the whole rise is still there. So a high share says little about any one unit; which feeder brakes which unit is a question the share cannot answer.
- **Only brakes is a better net than only drivers, at this size.** With only negative weights a net comes within 0.004 of a free one and beats signs dealt at random. Uncentred, the number of live units is enough to explain its lead over drivers (P11), so only the centred gap, 0.0044, speaks for brakes. Part of the uncentred gap goes when centring keeps the units alive; how large a part is not settled (P7's failed line). Centred, *brakes* less *plain* is +0.0036 [0.0029, 0.0043], so there the 0.004 bound is not shown.
- **In a small net it turns round.** At 32 and 16 only drivers beats only brakes, by 0.0034 [0.0012, 0.0055] (found afterwards), though trained small nets too are mostly held by brakes (0.82). Dead units alone cannot explain that, since the centred large nets have hardly any and still favour brakes. Both layers shrink, so we say size, not width of one layer. And the share in a trained net does not say which kind of weight it can least do without.
- **P12 held, and does not mean what we sealed it to mean.** We took it to say that the net leans harder on its drive. But the drive moves mostly while the unit is on, and a random set of the same movement over all rows does not. Match the random sets on the error they make in the unit's *output* and freezing the drive costs less than its set (0.192 against 0.207, -0.015 [-0.019, -0.010]); for the brakes there is no clear difference (-0.004 [-0.011, 0.003]). So neither part matters more for its size.

**Rivals that fail** (the second reader's checks). It is not one common dial: total first-layer activity explains 0.26 to 0.31 of a unit's brake, and among rows alike in it the share is still 0.82 to 0.86 (four nets).

**The small reading** (net 530, words of our list, best fit, so rough). Unit 4 is on when I lead a tile that is not a trump. Its three hardest brakes are strong when *a setter is winning*, *a trump was led* and *partner is winning*: three ways in which somebody else has already played. Its hardest driver is *I lead*, with 0.05 of the rise against their 0.43. Unit 0 is on when partner, last to play before me, is winning; two brakes tied to ones being trump and one for *I lead* hold it shut. It looks like the essay's account of negative sides, a gate against things grouped nearby and not a unit's opposite; but the best words fit these feeders only at 0.19 to 0.75, too loosely to say so. Unit 2, on in 0.60 of rows, is no such gate: its share is 0.37 and its brakes hardly changed after step 10,000. Of the fifteen brakes listed, twelve already had a negative weight at step 10,000, six of them at less than a tenth of their final size.

**For anybody who trains such a net** (found afterwards). Feeding the second layer the first less its mean at the start keeps every unit alive in a plain net and lowers its loss by 0.0016 [0.0012, 0.0020], about what the extra input bit of [[lem-field-net-bit-2026-12-28]] gave. It costs nothing when the net is used, since the mean folds into the bias.

**For naming.** A name for *when strong* is mostly about the drive, and what keeps the unit silent goes unsaid. The next try: name a unit's hardest brakes, and ask a reader for *when it is shut* beside *when it is strong*.

## Review after the results

A second fresh-context Opus subagent read the essay, the sealed plan, the code, the outputs and our draft. It found no scoring bug, and one headline that did not survive: that the drive matters more for its size (P12, above). It gave us the better one, *whether* against *how much*, which we had only guessed at. Also changed: how much of the gap is dead units, which we overstated; the centred bound on *brakes* less *plain*; the small reading, which had left out the unit that disagrees; and the spread over units. We reran its scripts.

## Links

[[lem-names-inputs-2026-12-28]] · [[lem-field-net-bit-2026-12-28]] · [[clean-neurons-42]] · [[neurons-basis-for-lem]]

**Evidence.** The trained nets (their averaged weights), scripts, readings and both reviews are in the team store as `lem-brakes-2026-12-28.tar.gz` (sha256 f3e16b02e5e05170…). The Hub upload (`lem/brakes-2026-12-28/`) is waiting on a login.
