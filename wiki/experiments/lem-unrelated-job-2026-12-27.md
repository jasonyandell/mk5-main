---
title: "Can a 42 net be made to pack? A second, unrelated job in the same units (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Part of THE ALREADY-CLEAN TEST. This one tries to break it.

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
