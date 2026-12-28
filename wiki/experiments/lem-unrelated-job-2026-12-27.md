---
title: "Can a 42 net be made to pack? A second, unrelated job in the same units (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). This one tries to break it.

**The short answer: yes, a net can be made to pack.** We gave one small net two jobs that have nothing to do with each other: choosing a domino, and naming a piece of clothing from a photo.

- **If the two never appear together**, units do both, about as often as shuffling would give, at both widths. Which 42 job shares a unit with which photo job is arbitrary.
- **If every row carries both**, a roomy net parts them by itself. A squeezed one cannot.
- **Units that already have a trained job** still take on the other one when room is short. With plenty of room they mostly do not in the first layer, and do some in the second.

So "a squeeze makes units coarser, never mixed" does not hold without conditions. The essay itself says packing happens in a toy's world, where things are related to nothing else, and we built a world close to that. Whether 42's own ideas are ever packed is untouched.
The results come after the sealed plan.

## The question

The essay says growth is local, and that a net short on room makes its units coarser rather than folding unrelated things together. In 42 everything is related to
everything, so our squeezes could hardly have shown packing. Here one net has to do two things that have nothing to do with each other:
choose a domino, and name a piece of clothing from a small photo (Fashion-MNIST). **Does a unit that already works for one job take on the other?**

## The nets

One hidden stack (two ReLU layers, as in Zeb's field net), inputs = 42's bits and a block of 14 x 14 pixels, a move head and a clothing head.
Two widths: 16 x 8 (squeezed) and 128 x 64 (roomy). Same optimizer as the field net, 256 rows of each job a step, the two losses added, 100,000 steps.
Photos are shifted and flipped at random, and scaled so that one drives a fresh unit as hard as a position does.

- **apart**: a row is a position or a photo, never both; the other block is zero. The jobs never collide, so packing is as cheap as it can be.
- **together**: every row carries a position and an unrelated photo, and both must be answered. Sharing a unit costs interference.
- **trio**: apart, with a third job: 42 *in translation*, the same kind of positions through a second block of inputs with its own weights, answered on the same move head.
- **-split** (of each of the three): the net begins with sides. Half the units of each layer start on 42 and half on photos: every weight that crosses starts at a hundredth of its size. In trio-split the
  translation starts at a hundredth everywhere, so it has to find a home. This is the deciding arm, because an ordinary random unit answers both jobs before it has learned anything.
- **halves**: 42 alone and photos alone at half the width (8 x 4, 64 x 32).
- **frozen**: apart, hidden layers left at their random start, only the heads trained. The untrained twin.

8 seeds narrow, 4 wide.

## The instrument

Held-out deals and photos. Each unit is replaced by its own mean over the rows of one job, and we record how much that job's loss rises. A unit's **share** of a job is its rise
over the layer's total (falls count as 0).

- **Overlap** of two jobs in a layer = sum over units of the smaller share. 0: every unit takes a side. 1: every unit matters equally to both.
- **Null**: the same with one job's shares shuffled among the layer's units: importance in one job says nothing about the other. Beside it, the least and the most overlap that any reordering of the same
  shares gives, since with few units the null can sit close to the floor.
- **Ratio** = overlap / null. It is always read against *frozen* and against the net's own start.
- **Crossed share** (split arms): the part of a job's share carried by units that began on the other side. 0 at the start, one half if the start is forgotten.
- **Pairing** (support only): over pairs of units from different seeds, does likeness on 42 go with likeness on photos? A unit's profile is its mean height on 200 fixed groups of positions, and on the ten classes.
  The trio's 42 against its translation shows whether the measure can see a strong reason. A zero is weak evidence, since the jobs share no data.

Intervals resample seeds.

## Three outcomes, and what each says

- **Sides.** Split nets stay split, ordinary nets separate (ratio falls below frozen). The essay's picture holds even here.
- **Inherited sharing.** Ordinary nets keep the overlap they started with, and split nets stay split. Training neither packs nor unpacks; says little either way.
- **Packing grows.** In split nets, units that began on one job take on the other, more when room is short and when the jobs never collide. **That counts against the essay's claim** that growth is
  local and that a squeeze gives coarser units and not mixed ones. An ordinary ratio near 1 alone does not.

Scope, whatever comes out: two structured but mutually unrelated jobs, glued together by us, in a small plain ReLU net without residuals or normalization. Real data has little that is unrelated to everything
else. It says nothing about whether 42's own ideas are packed.

## Predictions, sealed before any share is computed

- **U1 (packing grows).** apart-split, narrow: crossed share at least 0.25 for both jobs in both layers.
- **U2 (room).** The crossed share in apart-split is higher narrow than wide, mean of the two jobs, both layers.
- **U3 (collision).** Narrow: the crossed share is higher in apart-split than in together-split, both layers.
- **U4 (related ground goes home).** trio-split, both widths, layer 1: at least 0.75 of the translation's share is on units that began on 42. The shared move head helps this along, so passing is a weak win for the essay; failing would be a loss.
- **U5 (inherited).** Ordinary apart, narrow: the ratio is within 0.2 of frozen in both layers.
- **U6 (support).** Pairing, narrow apart: 42 with photos has its whole interval within 0.1 of 0; the trio's 42 with its translation is above 0.3.
- Descriptive: held-out loss against the two halves; crossed share through training; two-job units.

## Review before sealing

A fresh Opus reader read the essay whole and then the first draft. It said that a ratio near 1 is indifference and not packing, that random units share from the start, that our first scope sentence
misread "ends in themselves", and that our null had an unstable range. We added the split starts, the step-0 and frozen comparisons, the attainable range and the three outcomes, and demoted pairing. It also asked for a blind reader over the two-job units with
mismatched pairs; that is **not in this run**.

## Addendum, sealed before any share of a real run was computed

Adam moves a weight by about 0.001 a step whatever its size, so a crossing weight that starts at a hundredth is back at full size in a few hundred steps. A split start is therefore a weak kind of side. So two more arms:

- **glued**: the two *trained* halves of the same seed (100,000 steps each) are set side by side in one net of full width, crossing weights fresh and at a hundredth, and training goes on for 100,000 steps on both jobs, apart. Every unit has an established job.
- **glued-trio**: the same, plus the translation, with nowhere to live yet.

- **U7 (established units are colonised).** glued, narrow: crossed share at least 0.10 for both jobs in both layers at the end. If it stays under 0.05, growth is local once a unit has a job, and that is a win for the essay.
- **U8.** glued-trio, both widths, layer 1: at least 0.75 of the translation's share is on units from the 42 half.
- Descriptive: how much each job's held-out loss falls after gluing.

## Results

Shares and ratios are means over seeds (8 narrow, 4 wide), with intervals that resample seeds. Four wide seeds make a thin interval. **Ratio**: 1 is what shuffling gives, 0 is every unit on one side.

### From an ordinary random start

| 42 with photos | layer 1 | layer 2 |
|---|---|---|
| 16×8, apart | 1.03 [0.89, 1.19] | 0.95 [0.87, 1.04] |
| 128×64, apart | 0.95 [0.89, 1.01] | 0.95 [0.91, 0.97] |
| 16×8, together | 0.92 [0.70, 1.15] | 0.91 [0.52, 1.38] |
| **128×64, together** (run late, no prediction) | **0.08** [0.06, 0.09] | **0.09** [0.03, 0.15] |
| frozen 16×8 | 1.25 [1.01, 1.58] | 1.20 [1.02, 1.42] |

The wide net whose rows carry both jobs began as mixed as any other and ended with almost every unit on one side. So the measure can see sides, and it takes both room and collision to get them.

**Related jobs shared units because they shared a reader.** In the trio, 42 and its translation met in one unit more often than chance. A reviewer pointed out that they also share the move head. So we gave the translation a head of its own, and the preference went away:

| narrow, 42 with its translation | ratio, layer 1 | ratio, layer 2 | pairing, layer 1 | pairing, layer 2 |
|---|---|---|---|---|
| same move head (trio) | 1.42 [1.22, 1.70] | 1.53 [1.30, 1.78] | 0.40 [0.27, 0.51] | 0.53 [0.34, 0.71] |
| a head of its own (added after) | 1.13 [0.97, 1.32] | 1.04 [0.91, 1.17] | 0.13 [0.04, 0.22] | 0.12 [−0.04, 0.29] |

With photos, pairing is −0.03 and −0.01. A little pairing with the translation may survive in layer 1 (shuffled units reach 0.10).

### From two trained halves, glued

How much of each job ends up on the other job's units after 100,000 more steps (0 at the start, 0.5 if sides are forgotten):

| glued | layer | 42 on photo units | photos on 42 units |
|---|---|---|---|
| 16×8 | 1 | **0.20** [0.16, 0.25] | 0.09 [0.07, 0.11] |
| | 2 | **0.32** [0.23, 0.40] | 0.13 [0.08, 0.20] |
| 128×64 | 1 | 0.02 [0.01, 0.03] | 0.01 [0.01, 0.01] |
| | 2 | 0.20 [0.16, 0.23] | 0.04 [0.03, 0.06] |

- **It was still climbing when we stopped**, at both widths.
- **These are working units, not idle ones being reused.** In the narrow nets, 77 to 96 in 100 of the crossed share sits on units that kept at least half of their own job's worth.
- **It pays when room is short.** Narrow, 42's loss falls from 0.214 to 0.181 and the photos' from 0.527 to 0.446. The same halves trained as long again by themselves reach only 0.211 and 0.520. Wide, 42 falls from 0.109 to 0.094 and photos stay at 0.318; there we did not run the longer halves.
- **Work moved as well as grew.** Hold every photo unit at its mean on 42 rows and 42's loss goes from 0.181 to 0.297, worse than the 0.214 it had before gluing. The 42 half now leans on units it once did without.

### The sealed predictions

| | | |
|---|---|---|
| U1 packing grows, split start | crossed 0.50, 0.51 (layer 1), 0.62, 0.47 (layer 2) | holds, but see below |
| U2 more when narrow | gap +0.05 [−0.04, +0.13]; +0.10 [+0.01, +0.19] | right direction, open in layer 1 |
| U3 more when the jobs never collide, narrow | +0.03 [−0.13, +0.19]; +0.22 [+0.01, +0.40] | right direction, open in layer 1 |
| U4 the translation goes home, split | 0.55 narrow, 0.52 wide; 0.75 was needed | **fails** |
| U5 ordinary ratio stays within 0.2 of frozen | 0.22 and 0.25 below it | **fails**, narrowly; the intervals overlap, so training may not have parted anything |
| U6 pairs with photos are arbitrary, with the translation not | −0.03, −0.01; 0.40, 0.53 | holds, but through the shared head |
| U7 established narrow units are colonised, at least 0.10 everywhere | three cells of four; photos in layer 1 reach 0.09 | **fails**, by one cell |
| U8 the translation goes home, glued | 0.32 narrow, 0.58 wide | **fails** |

**The split start was a bad test.** By step 300 narrow nets had moved 42 almost wholly (0.95) onto the units that were *not* meant for it. Weights that start tiny learned faster than large random ones, so our "sides" invited crossing. (In the narrow split nets the crossed share is not 0 at the start either, since
nothing has been learned yet and the shares are noise.) U1 to U4 lean on that start; trust the glued arms.

### After seeing results (exploratory)

- **Spare units did not stop it.** Glued narrow halves with as many blank units beside them (32×16) still crossed. In layer 1, 0.16 of 42 went to the 8 photo units and 0.19 to the 16 blanks: about 1.6 times as much per unit for a working photo unit as for a blank. In layer 2, 0.21 on 4 photo units and 0.28 on 8 blanks.
  Those blanks had ordinary random weights; blanks with tiny weights took less still.
- **Being awake matters.** In the glued narrow nets, a unit that is on when nothing is fed in took 0.030 of 42 on average, a silent one 0.002; for photos 0.021 and 0.001; for the translation 0.089 and 0.011. A silent ReLU unit gets no gradient, so part of this is arithmetic. More photo units than 42 units
  were awake (0.77 against 0.58), and the next layer read them with about twice the weight, which may be why the translation settled on the photo half when narrow. In the wide nets it did lean toward 42's units (ratio 1.35 and 1.70, against 1.05 and 0.99 with photos), again under the shared head.

## What we make of it

- **What it counts against.** The unconditional claim that a net short on room gets coarser units and not mixed ones. Units took on a job unrelated to the one they had, and the pairs show no reason.
- **What it does not.** Sharing at the rate of chance is indifference. It is not a second learning principle that seeks out unrelated things. And the essay names this kind of world as the one where packing happens.
- **What fits the essay.** It explains where a job lands as a race, won by whatever is already active and connected. Our awake units look like that, and so does the shared head: jobs met where one reader used both. Our guess is that in ordinary data related things share inputs, rows and readers, and that this is
  what makes growth look local. We have not tested it.
- **For reading Lem.** A unit doing two things is not by itself a sign of a hidden shared idea. When a name comes out as a list of jobs, ask whether they are ever on in the same rows, and whether anything downstream reads both. This stays below the other rungs of the ladder: inside 42 the jobs do share inputs, rows and readers.

**Scope.** Two structured jobs that we glued together, in a small plain ReLU net with no residuals or normalization, trained by Adam. The essay warns that real data has little that is unrelated to everything, and that poor architecture makes messier units. Units were read by what they are worth to each
job, not by what they mean: no reader looked at the two-job units, so "no reason for the pair" rests on the pairing measure and on the two data sets being independent. A second fresh Opus reader checked this page against the essay, the grades and the code; it asked for the separate head and the longer halves.

**Next.** The same glued test inside 42, where it could say something about Zeb: two halves of the *game* that never meet in one row, such as leading and following. And these nets again with residuals and normalization.

**Evidence:** `scratch/lem/unrelated-2026-12-27` on Jason's Mac (scripts, every checkpoint, grades, the sealed plan). The public upload waits on a Hugging Face login.
