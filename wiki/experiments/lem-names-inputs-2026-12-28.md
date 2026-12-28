---
title: "Naming neurons with their named inputs shown (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: running
---

The next step of [[lem-names-votes-2026-12-28]], which showed a neuron's reader where its output goes. This one shows him where its input comes from.

## The question

A second-layer neuron sees no tiles. It adds up what the first layer hands it. The essay says to look around a neuron, at what flows into it as well as what it feeds, and warns that a circuit only explains a neuron in terms of others you may not understand yet. **If the first-layer neurons that feed a second-layer neuron hardest are named first, blind, does a reader who sees those names, with their signs, find a better name for the second-layer neuron, at the same number of calls on it?**

The score asks only *when the neuron is strong*. A tie would mean that the inputs do not help a reader predict firing. It would not mean that they are useless for understanding what the neuron does.

## The instrument

**Units.** 94 trained layer-2 units that no namer has seen (all 10 left in three nets of 32+16 neurons, and 28 from each of three nets of 128+64), 16 from untrained nets of 16+8, and 24 **planted circuits**.
Rows, the split of deals, the cut for *strong* (half the 99.9th percentile) and the score (MCC reweighted so that every unit is strong in 5% of rows) are as before.

**The feeders.** For each unit, the twelve first-layer units that do most to make it *strong*: the largest |weight × (mean activation when the unit is strong, less its mean otherwise)|, on the fit deals. In trained nets they make up 0.74 of the sum of that quantity over all feeders (median). A planted unit has six feeders and shows all six.
All 454 feeders are named blind and before the seal, by the same loop from rows alone: a first name and two revisions, five units a call. The namer is not told that they are feeders, or of what. On the fit deals their names score 0.62 on average for the 368 trained ones, 0.28 for the 46 untrained and 0.99 for the 40 planted. So planted feeders are named far better than real ones.

**How they are shown.** For each feeder: whether it drives the unit or shuts it off (the sign of the weight), how hard (over the largest), its mean activation when the unit is strong and otherwise, the name of at most 35 words, and how well that name predicts its feeder on the fit deals. No predicate of a feeder, no activation of a feeder on a row, no bias.

**Planted circuits.** The old planted units were named to 0.95 of their rule by rows alone, so a gain could hardly be heard there. The new ones have two layers: forty first-layer units, each one sayable condition plus clutter, written by hand; 24 second-layer units, each a ReLU over six of the forty, drawn at random, with weights 3, 2, 2, 1 for and 2, 1 against. The six are drawn from any part of the game. The forty go through the same blind naming as the real feeders. So the whole path is tested end to end: name the parts, then name the sum. A random mixture is a harder thing to say than a trained neuron, and not a picture of one.

**Arms.** Each is a chain of four calls: a first name from 46 rows, then three revisions, each shown all earlier attempts with their scores, 6 hits, 12 misses and 12 false alarms. One brief for all.

| arm | what it sees | chains |
|---|---|---:|
| `base` | rows and its 28 votes (the best recipe of the last page) | 2 |
| `inputs` | the same first rows and votes, and its named feeders | 2 |
| `lent` | the same, but the feeders of another unit of the same net | 1 |
| `rough` | planted circuits only: its feeders under loose names made by hand (a condition dropped, a cut moved; every third true), which score 0.64 on average, like those of trained feeders | 1 |

"The same number of calls" counts calls on the layer-2 unit. Naming the feeders is extra: 368 of them for the 94 trained units and 12 rehearsal ones, three calls each, about ten more a unit against the four of a chain. It is work done once for a net, and it leaves the first layer named, but it is not free, and the page will say so.
Arms and kinds are shuffled into every call, five sections a call, never two of one unit, and no `base` or `lent` section beside a list that names one of its own unit's feeders, under labels that say nothing.

**Grading.** The kept name of a chain is its best by score on the fit deals. A blind writer, who sees the sentence only, turns it into a predicate, twice in separate passes; the predicates are read on the unseen deals. A unit's score in an arm is the mean over its chains and both passes. The reader's own predicate is reported beside it at every round.

**With no reader.** What do the shown inputs hold by themselves? For each unit we add up its shown feeders, each replaced by its mean activation where its blind name's predicate is true and where it is false, and cut the sum where the fit deals say (`named`). The same with the feeders' true activations (`real`) is what a perfect account of these twelve could give by adding.

**Same idea?** A blind reader compares, for each trained unit, its `base` name with its `inputs` name, and with its `lent` name, all from the same first rows, and says whether the main idea is another. Two readings each.

**A small reading.** We read the five trained units that gain most and the five that lose most, own predicate, beside their lists, and say for each whether the inputs showed the reader a shared idea, gave him a longer list, or did nothing visible. The choice is fixed here; the judgement is ours.

## Predictions, sealed before any call on these units

**Main number: D, inputs minus base, mean over the 94 trained units, blind-written, unseen deals.** The interval over units (10,000 resamples) decides; whole nets resampled stand beside it (three nets a width, so probably too narrow). *Inputs help* if the interval is above zero; *inputs hurt* if below; *any difference is smaller than 0.02* if it lies inside ±0.02; else *not resolved*.

The size of the gain will be quoted by own predicate too, because two misread sentences made the last page's gain look twice its size.

- **G1 (planted gate, end to end).** On the 24 planted circuits `inputs` beats `base` by own predicate, interval clear of zero, and both reach at least 0.80 of the rule's own score. Blind is given beside it: it is noisier there.
- **G2 (planted gate, with names as poor as the real ones).** On the planted circuits `rough` beats `base` by own predicate, interval clear of zero. If G1 holds and G2 fails, a tie in D may only mean that our names of the first layer are not good enough yet.
- **G3.** Swapped names average within ±0.05 in every arm, trained units.
- **I1. Inputs help**: D is above zero, interval clear.
- **I2. It is this unit's inputs that do it**: `inputs` minus `lent`, blind, above zero, interval clear. Said only if D is above zero too, since lent lists may simply hurt; `lent` minus `base` is given beside it.
- **I3. Help comes early**: by own predicate the gain at the first name is above zero, interval clear. How it changes over three revisions is given with its interval.
- **I4. No new idea**: `inputs` names have another main idea than `base` names in fewer than 0.10 of units (upper end of the interval).
- **I5. A second try would do as well**: one `inputs` chain less the better of two `base` chains (chosen by fit score), own predicate, is not above zero: the interval's lower end is below zero.

Given without a prediction: the same for the untrained units (all from 16+8 nets, so training and width cannot be told apart there), D by width, `named` and `real`, terms and patterns.

**Already seen.** The names of the feeders and their scores on the fit deals. Two rehearsals of every step on 12 other trained, 3 untrained and 4 planted units. With an earlier choice of eight feeders (below) D was +0.003, spread 0.028 a unit. With the feeders as sealed D was +0.020 (spread 0.021), `lent` minus `base` +0.015, `inputs` minus `lent` +0.005, and on the planted units `inputs` minus `base` +0.054 by own predicate, `rough` minus `base` +0.05. So I1 and G1 lean on the rehearsal, and I2 is a bet against it. A first look at the feeders' weights in these nets. The planted rules' own scores on unseen deals. For the units of the study, what the *true* activations of the chosen feeders give when added up, and that 0.72 of their weights are negative: these neurons are mostly held down, and strong when what holds them goes quiet. No name of these units exists.

## What this can and cannot show

- One way of showing inputs, by name. A reader who saw each feeder's activation on every row, or could ask for a feeder's rows, might gain more.
- A feeder's name says when it is *strong*; the unit also gets its weaker activations, which the name does not describe.
- A better name may partly be a longer list copied from the feeders. The counts of terms and of patterns are given beside D.
- These nets, these inputs (one position, uniform beliefs, no history), one namer model for every step. What we learned from this model, not all of 42, yet.

## Review before sealing

A fresh-context Opus subagent read the essay, the page before this one, this page, the code and the rehearsal. It found no scoring bug and seven things to change. The main one: we had chosen eight feeders by weight × overall spread, and called their 0.92 share of the input's variance a full account. That measure is about ordinary ups and downs, not about being strong: added up with their true activations those eight predict *strong* at only 0.45 in the wide nets, below what names from rows alone reach.
Feeders are now chosen by what they do when the unit is strong, and there are twelve (0.63). Also taken: the `rough` arm; the planted gate by own predicate; two predictions dropped that could only hold for the wrong reason (names against the machine's sum, trained against untrained); I2 only with I1; an absolute bar for I4; the second try (I5); no `base` section beside a list of its own feeders; the small reading.
