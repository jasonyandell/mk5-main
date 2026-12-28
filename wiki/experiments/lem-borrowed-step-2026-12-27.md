---
title: "Is local growth more than small steps? The borrowed step, sealed (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]), and the sealed repeat that [[lem-watch-units-grow-2026-12-27]] asked for. There, a unit's new ground was mostly near its old ground. But a **borrowed step**, as long as
the real one and in the direction another unit had moved, looked fairly local too: unrelated share 0.40 (24 neurons) and 0.27 (192), against 0.15 and 0.11 for real steps. That control was made after the results, for layer 1 only, on
the same nets, and seen through a net trained on the same target.

## The question

**When a unit takes new ground, is it nearer to its old ground than a borrowed step would have taken it? And does that hold through the eyes of a net that was trained for something else?**

The essay says growth is local because related things are put together. A unit that only moves a little would look local too. The borrowed step moves as far, for no reason of the unit's own.

## The nets

- **Read:** fresh field nets with new seeds: six of 16×8 (seeds 3 to 8) and three of 128×64 (seeds 3 to 5). Same rows, target and 60 epochs as before. Float weights are saved at every doubling of training.
- **Eyes** (where nearness is read; the units of another net, or the bare input):
  - *field*: the shipped 128×64 field net, as in the first study. Trained on the same target.
  - *outlook*: a fresh 128×64 net trained to say **how well my side stands** (the chance that we make or set, averaged over the legal moves). Every legal move gets the same number, so it is never told anything about which move is
    better. It trains 20 epochs, not 60. The field nets' target is the reverse: it drops that average and keeps only which move is better. Seed 10 is graded, seed 11 is shown beside it.
  - *make*: the seed-0 net of [[lem-decided-gate-2026-12-25]], paid for making the bid instead of points. A near cousin of the field target, so shown, not graded.
  - *untrained*: the outlook net before training. *inputs*: the raw input bits.

## The instrument

As in the first study: 120,000 rows; strong is half a unit's own 99.9th percentile; new ground is what is strong after a doubling and stood under a quarter before; it is cut into up to three branches and each is placed among the homes of the other units.
**Unrelated share** is how often a branch places under 0.5, over how often another unit's real new ground does. 0 is all local, 1 is no better than another unit's ground. Ten steps, from 1,024 to the end. Up to 96 live units a layer.

The arms start from the same unit, and each has its bias set so that the unit is on as often as after its real step.

| arm | the step |
|---|---|
| real | its own |
| **length** | as long as its own, in the direction another unit of its layer and net moved. The first study's control |
| turn | its own change along its old weights, a borrowed change across them. Same length and same angle turned |
| **ground** | the turn, made longer or shorter until it takes as much new ground as the real step |

| still | layer 2 only: no step, its old weights reading the new layer 1. Shown, not graded |

Each borrowed arm is drawn three times, from three other units that are alive at the end of training.

**Paired.** A borrowed step can take enough ground to be scored where the real step took too little. So a borrowed step counts only where the real step of the same unit at the same doubling could be placed as well, and the null is kept to the same
unit-steps. The unpaired difference, as in the first study, is printed beside it, with the number of unit-steps lost.

**Layer 2.** A layer-2 unit also changes because layer 1 moved under it. In every arm it reads layer 1 as it stands after the step, and only its own incoming weights are borrowed. A real step may also make up for what layer 1 did, which a borrowed one
cannot. So a gap in layer 2 has a second possible cause besides generalization.

**Changed from the first study.** Branches are cut in the same space they are placed in, not always in the field net's. The null is measured in this script. The wide nets are read at doublings.

## Predictions, sealed before any fresh net is read

The difference is the borrowed arm's unrelated share minus the real step's, paired, with a 95% interval over units (all arms, eyes and the null resampled together). An interval with whole nets resampled is printed beside it; with three wide nets it is rough.
A cell reads **nearer** if the interval is above 0, **farther** if it is below 0, **open** otherwise, and **too few** under 20 units or 100 borrowed branches. A prediction holds only if it holds at both widths, unless it names one.

- **P1 (repeat).** Layer 1, field eyes, length arm: nearer.
- **P2 (other eyes).** Layer 1, outlook eyes, length arm: nearer.
- **P3 (the inputs do not see it).** Layer 1, input bits, length arm: open, with the upper end below +0.15.
- **P4 (layer 2).** Layer 2, field eyes, length arm: nearer at 128×64. For 16×8 we expect a tie and predict nothing.
- **P5 (layer 2, other eyes).** Layer 2, outlook eyes, length arm: nearer at 128×64.
- **P6 (as much ground).** Layer 1, ground arm: nearer through the field eyes and through the outlook eyes.
- **P7 (learned).** Layer 1, length arm: the difference through the field eyes is larger than through the untrained eyes, interval above 0. The same for the outlook eyes.

**The verdict, fixed now.** One for each layer and width; where the widths disagree we say so and claim nothing for both.
- **Farther** through the field or outlook eyes, in any arm but `still`: real steps reach farther than borrowed ones. That is what packing would more naturally predict, and it goes in the headline.
- Layer 1, P1: *nearer* repeats the first study's gap. *Open* is "not repeated, not refuted" and we stop citing the gap as a finding.
- P6 *open* where P1 is nearer: "not separated once the ground is matched".
- P2 *open* where P1 is nearer: "seen only through a net with the same target" if the field difference exceeds the outlook one with its interval above 0. Otherwise "not settled by the outlook eyes".
- P7 fails: we do not call the nearness learned.
- P1, P2, P6 and P7 all hold: **in layer 1, a unit's step lands nearer its old ground than a borrowed step does, also in the eyes of a net with another target.**
- If outlook seeds 10 and 11 give different words, the outlook result is "depends on the net".

## What was seen before sealing

- The first study, all of it. The new script, as it now stands, was tried on that study's narrow nets (seeds 0 to 2) through the field, make and input eyes:

  | 16×8, old seeds, paired | length arm | ground arm |
  |---|---|---|
  | layer 1, field | +0.21 [+0.14, +0.27] | +0.21 [+0.14, +0.29] |
  | layer 1, make | +0.17 [+0.10, +0.25] | +0.14 [+0.07, +0.21] |
  | layer 1, input bits | −0.05 [−0.15, +0.03] | −0.09 [−0.19, −0.00] |
  | layer 2, field (19 units) | +0.07 [−0.08, +0.20] | −0.01 [−0.11, +0.08] |
  | layer 2, make (19 units) | 0.00 [−0.12, +0.13] | −0.05 [−0.17, +0.07] |

  So P1, P3 and part of P6 are repeats. Everything at 128×64 with the new arms, everything through the outlook and untrained eyes, and so P2, P5 and P7, are new. No prediction is made for the ground arm in layer 2.
- Not seen: any reading of a fresh net. They were training while this was written; only their loss was looked at.

## Results

**In layer 1 a unit's step lands nearer its old ground than a borrowed step does, at both widths, in the eyes of a net trained on the same target.** In the eyes of a net with another target that holds for 24 neurons and is not settled for 192. In layer 2 a
smaller gap is no longer separated from zero once both steps take as much new ground (+0.03 [−0.04, +0.10] and +0.02 [−0.01, +0.06]). Three of the seven sealed predictions held.

Unrelated share, real and borrowed (length arm), and the paired difference:

| eyes | 16×8 layer 1 | 128×64 layer 1 | 16×8 layer 2 | 128×64 layer 2 |
|---|---|---|---|---|
| field | 0.18, 0.47: **+0.29 [+0.23, +0.36]** | 0.11, 0.26: **+0.15 [+0.10, +0.21]** | 0.19, 0.31: **+0.12 [+0.05, +0.20]** | 0.08, 0.16: **+0.08 [+0.04, +0.13]** |
| outlook, seed 10 | 0.31, 0.43: **+0.12 [+0.07, +0.18]** | 0.24, 0.29: +0.05 [−0.01, +0.10] | 0.36, 0.46: **+0.10 [+0.01, +0.21]** | 0.16, 0.21: +0.04 [−0.00, +0.08] |
| outlook, seed 11 | **+0.10 [+0.05, +0.16]** | **+0.06 [+0.00, +0.12]** | **+0.13 [+0.07, +0.20]** | +0.03 [−0.02, +0.08] |
| make | **+0.17 [+0.11, +0.23]** | **+0.13 [+0.09, +0.18]** | **+0.11 [+0.04, +0.18]** | **+0.08 [+0.02, +0.13]** |
| untrained | −0.02 [−0.08, +0.03] | *−0.07 [−0.12, −0.01]* | +0.06 [−0.04, +0.16] | +0.02 [−0.04, +0.08] |
| input bits | −0.04 [−0.11, +0.02] | *−0.08 [−0.14, −0.02]* | **+0.11 [+0.02, +0.20]** | +0.02 [−0.02, +0.07] |
| units read (field eyes) | 81 | 91 | 42 | 82 |

Bold: the real step is nearer. Italic: it is farther. With the borrowed step fitted to take as much new ground (ground arm):

| eyes | 16×8 layer 1 | 128×64 layer 1 | 16×8 layer 2 | 128×64 layer 2 |
|---|---|---|---|---|
| field | **+0.27 [+0.21, +0.34]** | **+0.15 [+0.10, +0.20]** | +0.03 [−0.04, +0.10] | +0.02 [−0.01, +0.06] |
| outlook, seed 10 | **+0.10 [+0.05, +0.16]** | +0.02 [−0.03, +0.07] | +0.02 [−0.07, +0.12] | −0.01 [−0.05, +0.03] |

| prediction | | |
|---|---|---|
| P1 repeat, layer 1 | nearer at both widths; whole nets resampled: [+0.21, +0.38] and [+0.08, +0.25] | **holds** |
| P2 through the outlook eyes | nearer at 16×8, open at 128×64 | **fails** |
| P3 input bits see nothing | open at 16×8, but *farther* at 128×64 | **fails** |
| P4 layer 2, 128×64 | nearer | **holds** |
| P5 layer 2, outlook eyes, 128×64 | open | **fails** |
| P6 with as much ground | holds at 16×8 through both eyes; at 128×64 through the field eyes only | **fails** |
| P7 learned | field minus untrained +0.31 [+0.24, +0.39] and +0.22 [+0.16, +0.28]; outlook minus untrained +0.14 [+0.09, +0.20] and +0.12 [+0.06, +0.17]. At 128×64 over half of the last is the untrained eyes reading *farther* | **holds** |

**The verdicts, by the sealed rules.**
- **16×8, layer 1:** P1, P2, P6 and P7 all hold there. A unit's step lands nearer its old ground than a borrowed step does, also in the eyes of a net with another target.
- **128×64, layer 1:** three sealed rules apply. The gap is larger through the field eyes than through the outlook eyes (+0.10 [+0.06, +0.15]), which reads "seen only through a net with the same target". But the two outlook seeds give different words, one just
  open and one just nearer, which reads "depends on the net". And P6 is open through the outlook eyes: "not separated once the ground is matched" (+0.02 [−0.03, +0.07] for both seeds). So: a clear gap through nets that choose moves, a small and unsettled one through nets that do not.
- **The widths disagree** on the outlook eyes, so for both widths together we claim only the gap through the field eyes.
- **Layer 2:** nearer by length through the field eyes at both widths. We had set no rule for the ground arm there, but it is open at both widths, so the layer-2 gap may be only that a borrowed step takes more ground. Nor is it shown to be learned: field minus untrained is open at both
  widths (+0.06 [−0.04, +0.16] and +0.06 [−0.01, +0.13]). We do not cite it as local growth. At 16×8 we had expected a tie by length and got *nearer*.
- No graded eyes read *farther* outside the `still` arm.

**What we did not expect.**
- **In the wide nets' first layer, real steps reach *farther* than borrowed ones on the raw input** (−0.08 by length, −0.13 [−0.19, −0.08] with the ground matched), and through untrained eyes too, while they land nearer through the eyes of nets that choose
  moves. Compared with a borrowed step, a unit takes on positions that look less alike on paper and are more alike for play. That is the kind of link the essay describes, but this
  reading came after the results, and with whole nets resampled the −0.08 crosses zero ([−0.15, +0.01]) while the −0.13 does not ([−0.20, −0.06]).
- **How local growth looks depends on who is looking.** The same real steps (128×64, layer 1) read 0.11 unrelated through the field net, 0.24 through the outlook net and 0.40 through an untrained one. A locality number without its eyes means little.
- **Layer 2 moves a good deal because layer 1 does** (post hoc). With its own weights held still, a wide layer-2 unit takes nearly as much new ground, 0.14 against 0.17 for the real step (16×8: 0.17 and 0.18; shares of strong rows, averaged over the doublings). The reverse, its own step with
  layer 1 held still, was not run.

**Checks.**
- **The outlook nets do not choose moves well**, as intended. Used to pick moves they lose 2.24 and 2.35 points a decision against 2.45 for a random legal move; the fresh wide field nets lose 0.34. The cosines two eyes give to the same pairs of rows correlate 0.51
  between field and outlook, 0.71 between field and make, 0.86 between the outlook seeds, 0.33 between field and untrained.
- **In layer 1, pairing mattered less here than on the old nets.** Unpaired, it through the field eyes gives +0.30 and +0.12; layer 2 gives +0.22 and +0.06. In layer 2 at 16×8, pairing nearly halves the gap.
- The `turn` arm gives the same words as the length arm through the field and outlook (seed 10) eyes in all four cells.
- The ground arm often has little borrowed turn left: its scale sits at the floor of 1/16 in 8 to 55 in 100 wide layer-1 units, depending on the doubling (narrow: 17 to 86; layer 2: 20 to 39 wide, 26 to 68 narrow).
  That weakens the ground arm most in layer 2.
- Three wide nets make the net-resampled intervals rough.

**What changes in [[lem-watch-units-grow-2026-12-27]].** Its exploratory layer-1 gap repeats on new seeds (it had +0.24 and +0.16). Its worry, that the other net saw order only because it was trained the same way, is half right: with another target the gap
shrinks by more than half at 16×8 and by two thirds at 128×64.

## What this can and cannot show

- The essay asks why things share a neuron: whether its branches trace back to one origin over training. This looks at one doubling at a time, and an average can hide a rare foreign branch. A pass supports "nearer than a borrowed step", not "one origin".
- A borrowed step is another unit's *learned* direction, not a model of packing. Beating it does not refute packing.
- A tie would not show packing. A tie on input bits is no evidence against the essay either: its links are often invisible in raw inputs.
- The outlook net saw the same positions and the same inputs. It is another target, not another world.
- The ground arm matches the *share* of strong rows that is new, not their number.
- These nets are small and see one position, with uniform beliefs and no history. What we learned from this model, not all of 42, yet.

## Review before sealing

A fresh-context Opus subagent read the essay whole, then a first draft of this page and the scripts. It found that the draft scored the arms on different unit-steps, which made the layer-2 gap and swelled the layer-1 one. Taken: pairing; the contrast with
untrained eyes; verdicts for ties, reversals and disagreeing widths; live donors, three to a step; the `still` arm; finished outlook nets only; a claim about layer 2 withdrawn.

**Evidence.** Scripts, the sealed page and its hashes, the fresh nets' float checkpoints, every branch's place and the full grade (`grade_read.txt`) are in the team store as `lem-borrowed-2026-12-27.tar.gz` (sha256 03955ee7b5f4984b…). The Hub upload
(`lem/borrowed-2026-12-27/`) is waiting on a login.

## Next

Ask what the wide units' farther-on-paper, nearer-in-play ground is: read a few such steps by hand and name the link. A net trained on a task outside 42 altogether would be a harder test of the eyes.

**Review after the results.** A second fresh Opus reader checked this page against the raw grades. The numbers and the seven grades stood; it found ties claimed where intervals are only open, and one sealed rule not applied. Fixed.

## Links

[[clean-neurons-42]] · [[lem-watch-units-grow-2026-12-27]] · [[lem-decided-gate-2026-12-25]] · [[lem-unit-origin-2026-10-20]] · [[lem-formation-2026-10-17]]
