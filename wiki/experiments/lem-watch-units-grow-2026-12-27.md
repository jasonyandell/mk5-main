---
title: "Is each growth step local? Following units back through training (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The essay's central test is to watch a neuron grow: generalization takes ground next to what a unit already holds; packing would take
ground that has nothing to do with it. [[lem-unit-origin-2026-10-20]] tried this with 15 checkpoints and pairs of words from our list. Its bridge measure failed on concepts that exclude each other
(third and last seat). This test uses no word list.

## The question

**When a unit takes new ground, is that ground nearer to its own old ground than to other units' old ground?**

## The nets

The six nets whose units we named today (16×8 and 128×64, seeds 0 to 2). The narrow three are trained again with the same data, start and batches, and 90 checkpoints instead of 15; this page reads 17 of them, one a doubling. October's
checkpoints must come back bit for bit. The wide three are read on the 13 checkpoints saved in October from step 30 on (45,810 skipped), whose steps are 1.5 to 3.3 times apart, so a wide step is sometimes longer than a narrow one. Retraining them too
would have cost a shift of GPU time. So the unit numbers and the names of [[lem-names-loop-2026-12-27]] carry over. Beside them, three **noise twins** of 16×8: same start, rows and legal moves, but each row's move values are dealt out at random among its
legal moves, so there is nothing to generalize.

## The instrument

120,000 rows of the audit sample. At each checkpoint a unit is **strong** where it reaches half its own 99.9th percentile at that checkpoint. Narrow steps are doublings of training, from step 16 to 524,288, then the end (916,200).

- **New ground** of a step: rows strong now that stood under a *quarter* of the unit's height one step ago. (**Edge**: rows between a quarter and a half. Reported apart, since a threshold that wobbles makes those.)
- New ground is cut into up to three **branches** (3-means), at least 40 deals each, so that a small unrelated piece is not hidden in an average.
- **Nearness** is read through another net's eyes: cosines between rows in the 192 units of the shipped field net, a separate training run. The same with raw input bits is given beside it.
  A branch's kinship to a home (300 strong rows of a unit at the earlier checkpoint) is its rows' mean cosine to their five nearest rows there. Rows of the same deal never count.
- **Place**: the share of rival homes farther from the branch than its own unit's. Rivals are the other units read at that layer and step, over the three seeds. Each home's mean kinship to other units' branches is
  taken off first, so that a broad home gains nothing.
- **The null**: a unit is handed another unit's new ground from the same step, on rows where it stood under a quarter itself. This is unrelated ground placed by the same ruler.
- **Unrelated share**: how often a branch places under 0.5, divided by how often the null does. 0 is all local; 1 is no better than another unit's ground. Branches count equally, both layers together, steps from 1,000 on.
- **Lost ground**: units with under 40 new rows, branches from under 40 deals and homes under 100 rows cannot be placed. The share of new ground lost this way is printed beside every result, because a rare unrelated piece would be there.
- **Planted controls** (on the finished nets, no growth read): another unit's rows are mixed into a unit's own, 10, 25 and 50 in a hundred, before the cut. We report how much of the planted ground lands in a branch placed under 0.5.
- Units: all live 16×8 units; 96 a layer at 128×64, the named ones first and the rest drawn by seed. Units dead at the end are left out.
- **Back from the end**: the final strong rows on which the unit stood under a quarter at an earlier checkpoint, cut the same way and placed against the units' homes at that checkpoint, for every one.

**The shared theme of shuffled jobs.** A blind reader (`claude-opus-5-6`, no tools) sees 12 rows of old ground and 12 of new. New is the unit's own (40), the same new ground under another unit's old ground of the
same layer and step (40), or more of the old (16). The two showings of a piece never share a call. Narrow nets only, named units first. It says what joins them, how natural that is (0 to 10), and how likely it is that both belong to one unit. It is told that some are shuffled.

**Calibration, done before sealing on finished nets.** A unit's own rows on other deals place at a median of 0.91 to 0.99, and at the 10th percentile 0.73 or more. When 15, 30 and 50 in a hundred branches are swapped for another unit's, the unrelated share reads
0.14 to 0.19, 0.29 to 0.33 and 0.46 to 0.52. Foreign rows mixed *inside* a unit are harder. Half of unrelated ground places above 0.5 by luck, so about 0.5 is the most that can be found. At 25 and 50 in a hundred we find 0.38 to 0.67. At 10 in a hundred
we find 0.25 to 0.37 in layer 2 but only 0.05 to 0.12 in layer 1. **So a small foreign patch, a tenth of a layer-1 unit's new ground, would mostly be missed.**

**Jobs through training.** The 11 narrow units whose revised name joins two or more jobs by OR are followed job by job (`jobs.py`). Descriptive, no prediction.

## Predictions, sealed before any place is computed

Steps from 1,000 on (before that, the start is still being overwritten). Intervals resample units; nets resampled first are given beside them.

- **G1 (local, narrow).** 16×8: unrelated share at most 0.20, upper end below 0.50, in both spaces.
- **G2 (local, wide).** 128×64: the same. Also given without seed 0, which began from the same random start as the shipped net.
- **G4 (the noise twin).** The noise twins' unrelated share is higher than the trained narrow nets' by at least 0.10, in both spaces. **If it is not, G1 and G2 show the geometry of a slowly moving unit, not generalization**, and we
  say so in the headline. Passing it is not proof of generalization either: the twins may move by other amounts, so movement (rows kept, new ground, weight cosine) is printed for each step.
- **G5 (back from the end).** By step 16,384 (15,270 wide) the final branches' median place is at least 0.9, and their 10th percentile at least 0.5, at both widths.
- Descriptive only: edge ground, which should place high by construction.
- **T1 (a reader can tell).** The reader's `same` separates own from shuffled with AUC at least 0.70.
- **T2 (themes are cheap).** On shuffled pairs it still rates the shared theme 5 or more at least 30% of the time. If so, a shared theme found by a reader is no evidence of locality by itself.
- Every branch with place under 0.2 in both spaces goes up the ladder by hand: tools, words, inputs, growth, and only then packing.

## Results

**A unit's new ground is mostly near its old ground, but a good part of that is only the geometry of small steps.** Through another net's units, 0.18 (24 neurons) and 0.11 (192) of new ground looks unrelated, where 1 is another unit's ground. On raw
input bits it is 0.40 and 0.25, and there a borrowed step does as well as a real one. Four of our six sealed predictions failed or could not be read, and the control we sealed was void.

| nets | seen through | branches (units) | under 0.5 | null under 0.5 | **unrelated share** | nets resampled |
|---|---|---:|---:|---:|---|---|
| 16×8 | another net's units | 535 (68) | 0.112 | 0.634 | **0.18** [0.12, 0.25] | [0.11, 0.26] |
| 16×8 | input bits | 535 (68) | 0.232 | 0.583 | **0.40** [0.30, 0.51] | [0.29, 0.52] |
| 128×64 | another net's units | 1,432 (183) | 0.069 | 0.619 | **0.11** [0.08, 0.15] | [0.06, 0.17] |
| 128×64 | input bits | 1,432 (183) | 0.151 | 0.615 | **0.25** [0.20, 0.30] | [0.16, 0.33] |
| noise twins | both | none that could be scored | | | void | |

| prediction | | |
|---|---|---|
| G1 local, narrow | 0.18 holds through the other net's units; 0.40, up to 0.51, on input bits | **fails** (both spaces were required) |
| G2 local, wide | 0.11 holds; 0.25 on input bits. Without seed 0: 0.08 and 0.21 | **fails**, on input bits |
| G4 the noise twin | no reading: the twins took almost no new ground | **void** |
| G5 back from the end | median place 0.68 narrow (step 16,384), 0.81 wide (15,270); 10th percentile 0.26 and 0.38 | **fails** |
| T1 a reader can tell | AUC 0.83 [0.73, 0.91] | holds |
| T2 themes are cheap | 13 of 40 shuffled pairs rated 5 or more (0.33) | holds, by one pair |

**The noise twin was a bad control.** With random targets there is almost nothing to learn (training loss 1.1895 to 1.1888 over 60 epochs), and weight decay did the rest: every layer-2 unit died, 25 of 48 layer-1 units lived, and
from step 1,024 on no layer had enough new ground to place. So by our own rule G1 and G2 could not be read as generalization on the sealed evidence.

**Its replacement, designed after the results: a borrowed step.** In layer 1 a unit is one weighted sum of the input. We gave each unit a step of the same length as its real one, in the direction another unit of its net had moved, set its bias so that it was on as
often, and placed the new ground the same way. If locality were only the geometry of moving a little, a borrowed step would look as local as a real one.

| layer 1 | seen through | real step, unrelated | borrowed step | difference |
|---|---|---|---|---|
| 16×8 | another net's units | 0.15 [0.10, 0.22] | 0.40 [0.29, 0.52] | **+0.24 [+0.13, +0.37]** |
| 16×8 | input bits | 0.41 [0.28, 0.55] | 0.48 [0.35, 0.62] | +0.08 [−0.03, +0.17] |
| 128×64 | another net's units | 0.11 [0.08, 0.15] | 0.27 [0.23, 0.31] | **+0.16 [+0.11, +0.21]** |
| 128×64 | input bits | 0.27 [0.20, 0.35] | 0.26 [0.21, 0.32] | −0.01 [−0.08, +0.05] |

- **A borrowed step is already well under 1.** Part of what looks like local growth comes free with a small step.
- **On input bits that is all of it.** A real step is no nearer than a borrowed one.
- **Through another net's units a real step is nearer.** Units grow toward positions that a separately trained net also treats as alike, more than their geometry asks. The gap is widest early (steps 1,000 to 4,096), when real and borrowed steps take about
  as much new ground. Late in training real steps take much less ground (0.01 to 0.03 of strong rows, against 0.06 to 0.13) and the gap narrows; in the narrow net's last step it reverses, on 18 branches.
- That other net learned from the same kind of target. It may see trained steps as orderly because it was trained the same way. This is exploratory, for layer 1 only. **Repeated sealed on new seeds: [[lem-borrowed-step-2026-12-27]].** The gap holds, and is smaller through a net with another target.

**What we saw.**

- **New ground is usually near old ground, and more so in the wide nets.** Through another net's units, a wide unit's new branch is nearer to its own old ground than 89 in 100 rival homes are (median), a narrow unit's than 85.
- **Late growth in the narrow nets is the least local.** Their mean place falls from about 0.83 before step 16,384 to 0.60 and 0.54 in the last two steps, on 21 and 19 branches. By then little ground is taken (1 to 2 in a hundred strong rows).
- **Units wander.** From one doubling to the next a unit keeps 56 to 85 in 100 of its strong rows (median unit). So a step can be local and the end still far from the start: the ground a narrow unit ends on is only loosely foretold by where it stood at step
  16,384. The wide units settle earlier and more firmly (median 0.86 by step 152,700).
- **Lost ground.** 19 in 100 rows of new ground in the narrow nets and 17 in the wide could not be placed, and 6 in 10 unit-steps had too little to place at all. A rare foreign patch would be there, or hidden inside a branch.

**The jobs of eleven list-named units.** A job is *in* from the first step after which the unit's median height on its rows stays at a quarter or more.

| | units |
|---|---|
| one job first, another at least four times later in training | 7: s0 L1 6, s0 L1 11, s0 L2 4, s1 L1 5, s1 L1 7, s2 L1 4, s2 L1 8 |
| jobs in together (one doubling or less) | 3: s0 L1 14, s1 L2 2, s2 L1 9 |
| the second job never came in: the name is wrong there | 1: s0 L2 3 (height 0.08 at the end) |

- **s0 L2 4** began on *partner is winning* (step 2,048) and took *I play second after right led an off suit, late or with little slack* by step 8,192.
- **s1 L1 5** began on *last, partner winning* (16,384). It reached *leading, or third with partner winning, when the 6-6 is a ten and I hold at most one trump* only at step 262,144.
- **s2 L1 4** began on *on lead, right is out of trumps* (512). *Third, partner winning with a tile that is not a double* came in at 65,536 and has since overtaken it: 0.70 against 0.49.

**The twelve low branches.** Twelve branches of seven units placed under 0.2 in both spaces: ten in five narrow units, two in two wide ones. One reader (this desk) read 9 old and 12 new rows of each, and followed the five narrow units through every
checkpoint in between. This reading came after the results and no one checked it blind.
- **Taken alone, most of the new branches are easy to say.** In s1 L1 15 all three are *right has thrown an off double on a suit it could not follow*. In s2 L1 1 they are *right follows a lead of fives*, *right plays a trump, mostly the 6-4*, and
  *partner's 5-5 is winning and right follows*. In s0 L1 13 it is *a small four on the trick, mostly from right*. What we lack is one phrase for the old and the new together.
- In four of the five the new ground is largely about **which tile right has played**, a fact the old ground (often *I lead*) does not have.
- None jumps. Height on the new ground climbs over 5 to 13 checkpoints while the old ground fades or holds. That alone proves little, since weights move in small steps.
- **s0 L2 6** changed most. At step 16,384 it answered *an opponent's 6-6 is winning*. By 32,768 it also answered *partner is winning with an off tile*, and by the end most of that had gone again (0.63 to 0.17). New ground can be a visit.
- **s1 L1 15** had stood at 0.26 to 0.39 on its new ground once before, at step 4,096. It was a return.
- They stop at the ladder's second rung (words). They are leads, not evidence of packing.

**Themes are cheap.** Given a unit's own old and new ground the reader rated the shared idea 5.8 of 10, and 3.9 when the new ground was another unit's. The best-rated false pairs sound right: "a double holds the trick: give count if it is
partner's, withhold it if it is the opponents'". A shared theme written by a reader who knows the pair is real should count for nothing. It has to beat shuffled pairs.

## What this can and cannot show

- High place says new ground is nearer than chance to old ground. A unit can drift by local steps to somewhere far from its start; back-from-the-end is the read on that. It does not say what the unit means, nor that the link is one a player would name.
- The better control (the borrowed step) was made after the results were seen.
- A low place is not packing. A real link can look distant to this ruler, which is why such branches are read by hand.
- Two units may share a concept, so a perfectly local unit can place under 1.
- These nets are small and see one position, with uniform beliefs and no history. What we learned from this model, not all of 42, yet.
- Seen before sealing: the October origin counts (sprout 217 of 280 wide, 10 of 27 narrow) and the units' final names. No place and no new checkpoint has been read.

**Evidence.** Checkpoints, scripts, the sealed page, readers' answers and grades are in the team store as `lem-growth-2026-12-27.tar.gz` (sha256 9733d3fbf844fd8a…). The Hub upload (`lem/growth-2026-12-27/`) is waiting on a login.

## Next

The sealed borrowed step is done: [[lem-borrowed-step-2026-12-27]]. Next, try to break the thesis: a squeezed net paid for 42 plus something unrelated to it, where packing would have to show as low places.

## Review before sealing

A fresh-context Opus subagent read the essay whole, then this page and the scripts. Taken: the null is now measured, not assumed to be 0.5; lost ground is counted; planted controls; G4 is judged in both spaces with movement printed;
the edge prediction dropped as true by construction; G5 scored only on ground not yet held, with its 10th percentile; the shared start with seed 0 disclosed; theme items kept apart; a small bias in place removed.

## Links

[[clean-neurons-42]] · [[lem-unit-origin-2026-10-20]] · [[lem-formation-2026-10-17]] · [[lem-names-loop-2026-12-27]] · [[lem-the-teacher]] · [[lem-borrowed-step-2026-12-27]]
