---
title: "Is each growth step local? Following units back through training (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: registered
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

## What this can and cannot show

- High place says new ground is nearer than chance to old ground. A unit can drift by local steps to somewhere far from its start; back-from-the-end is the read on that. It does not say what the unit means, nor that the link is one a player would name.
- A low place is not packing. A real link can look distant to this ruler, which is why such branches are read by hand.
- Two units may share a concept, so a perfectly local unit can place under 1.
- These nets are small and see one position, with uniform beliefs and no history. What we learned from this model, not all of 42, yet.
- Seen before sealing: the October origin counts (sprout 217 of 280 wide, 10 of 27 narrow) and the units' final names. No place and no new checkpoint has been read.

## Review before sealing

A fresh-context Opus subagent read the essay whole, then this page and the scripts. Taken: the null is now measured, not assumed to be 0.5; lost ground is counted; planted controls; G4 is judged in both spaces with movement printed;
the edge prediction dropped as true by construction; G5 scored only on ground not yet held, with its 10th percentile; the shared start with seed 0 disclosed; theme items kept apart; a small bias in place removed.
