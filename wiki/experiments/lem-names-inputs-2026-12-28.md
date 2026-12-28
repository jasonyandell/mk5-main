---
title: "Naming neurons with their named inputs shown (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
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

## Results

Run 2026-12-28 as sealed. Means on unseen deals of the kept name:

| arm | 94 trained, **blind** | own predicate after 0, 1, 2, 3 revisions | 16 untrained, blind | 24 planted, blind | 24 planted, own | share of the planted rule's score, blind |
|---|---:|---|---:|---:|---:|---:|
| `base` (rows, votes) | 0.613 | 0.501, 0.571, 0.597, 0.618 | 0.289 | 0.827 | 0.828 | 0.92 |
| `inputs` | **0.624** | 0.529, 0.591, 0.618, 0.631 | 0.295 | 0.868 | 0.874 | 0.97 |
| `lent` (another unit's inputs) | 0.609 | 0.495, 0.587, 0.610, 0.621 | 0.282 | 0.822 | 0.822 | 0.92 |
| `rough` (loose names) | | | | 0.851 | 0.862 | 0.95 |
| no reader: named feeders added up | 0.385 | | 0.215 | 0.886 | | |
| no reader: their true activations added up | 0.618 | | 0.913 | 0.946 | | |

**D = +0.011 [+0.001, +0.021]** over units; whole nets resampled [−0.003, +0.024]. By own predicate +0.013 [+0.004, +0.022]; nets [+0.003, +0.022]. By the sealed rule, *inputs help*. The gain is small, the size of the one from votes.

| prediction | result |
|---|---|
| G1 planted: `inputs` beats `base`, own; both ≥ 0.80 of the rule | **held**: +0.047 [+0.021, +0.087]; 0.97 and 0.92 of the rule, own (blind +0.042 [+0.014, +0.084]) |
| G2 planted: `rough` beats `base`, own | **held**: +0.034 [+0.009, +0.073] (blind +0.024 [−0.014, +0.070]) |
| G3 swapped names within ±0.05 | **held**: +0.012, +0.008, +0.006 |
| I1 inputs help | **held, barely**: the interval's lower end is +0.001, and over nets it contains zero |
| I2 the unit's own inputs beat lent ones | **held**: +0.015 [+0.002, +0.030]; own +0.010 [−0.001, +0.021]; lent against base −0.005 [−0.017, +0.007] |
| I3 help at the first name | **held**: +0.027 [+0.016, +0.040]; it shrinks by 0.015 [+0.002, +0.027] over three revisions |
| I4 no new idea | **held**: another main idea in 0.04 of units [0.01, 0.07]; `lent` 0.10 |
| I5 a second try does as well | **held**: one `inputs` chain less the better of two `base` chains −0.008 [−0.016, −0.000], own |

All eight held. The rehearsal had shown most of this, so they were safe bets, apart from I2.

## Reading it

Worked out after the results, with the second reader (below). "Own" is the reader's own predicate, before a sentence is written and read.

- **Inputs help about as little as votes did: 0.01.** One misread sentence carries part of the blind figure (without that unit +0.009 [−0.001, +0.019]); the own figure, +0.013, does not lean on it. The median unit gains 0.010 blind, 0.007 own. It is not steady: +0.018 [+0.005, +0.031] in the first chain, +0.004 [−0.009, +0.017] in the second.
- **It is not that the reader cannot use such a list.** On planted circuits, where the parts can be named and the rule is their sum, it buys 0.18 at the first name and 0.05 at the last, own; loose names, which score like our real ones, still buy 0.03. That does not show that real lists are as usable.
- **About half of the head start is gone after three revisions** (0.027 to 0.013). A second try from rows and votes does as well as one try with inputs, without having to name the first layer. Two tries with inputs still beat two without, by +0.009 [+0.001, +0.018], own.
- **Even a perfect name for a feeder loses most of what the feeder hands on.** With no reader, the twelve feeders' true activations added up give 0.62, about as good as the best sentence. Put their blind names in their place and the sum falls to 0.39. We first blamed the names. But give each feeder a *perfect* answer to "is it strong?" and the sum is still only 0.40 (perfect less ours +0.017 [−0.001, +0.035]); "is it on at all?" gives 0.51.
  What is lost is the degree: a trained layer-2 unit adds up *how much*, and a name that says *when strong* does not carry that. This is about adding up, not about what a reader could infer. It fits that units with better-named feeders do not gain more (rank correlation −0.11). Why the reader gains so little stays open.
- **Lent lists.** Where the lender shares at most two feeders (49 units, chosen after the results), the right list beats the lent one by +0.033 [+0.014, +0.055], own +0.022 [+0.006, +0.039].
- **The small reading.** Of the five units that gain most, in three (14, 82, 54) the `inputs` names use a condition that also stands in the name of one of the three hardest feeders: *the ten-count five is still out*, *the 3-3 is played or mine*, *the ten-count 5-3 is in another hand*. But in 14 and 82 one of the two `base` names had that condition too, and in 54 and in 68 the `lent` name did as well.
  So the help was a condition within reach anyway, settled on more surely. Of the five that lose most, one `inputs` name each in 79 and 16 dropped a condition that `base` had, and the others changed cuts or conditions. We saw no list that showed a reader one shared idea.

**A lead by the way (not sealed): in a wide net, brakes keep most positions out.** Take the rise of a second-layer unit's input from the rows where it is silent to those where it is on, and ask how much comes through negative weights, that is, from feeders that hold the unit down falling silent. Medians over all live units of the nets of 128+64:

| compared | trained | untrained |
|---|---:|---:|
| on, against all silent rows | **0.94** | 0.53 |
| strong, against all other rows | 0.86 | 0.36 |
| on, against the tenth of silent rows closest to firing | 0.54 | 0.40 |
| strong, against that tenth | 0.38 | 0.33 |
| strong, against on but weak | 0.22 | 0.25 |

Training makes the brakes (the second row is 0.60 against 0.32 at 32+16; at 16+8, 0.38 against 0.34, no difference to speak of). They come mostly from how large the negative weights are, 0.78 of the summed size against 0.51: weights shuffled among a unit's feeders still give 0.79 in the second row. Near the edge brakes and drivers share the work, and how strong a unit gets is up to the drivers, in untrained nets too.
We had chosen the twelve feeders by the second row, which favours brakes (0.74 of those shown in the wide nets). But 0.77 of the false alarms of `base` names there are rows where the unit is on but weak, where brakes say little. That may be one reason why the list helped so little.

**What we do from here.** Show inputs when the first layer is named anyway; do not name it for this. Two things to try, each a sealed test: feeders chosen by what separates strong rows from weak ones, and the feeders' activations on the very rows the reader got wrong, which carry the degree that a strong-or-not name leaves out.

## Review after the results

A second fresh-context Opus subagent read the essay, the sealed plan, the outputs and our draft. It found no scoring bug and six things to change, all changed. The main one: we had written that the inputs help little because our names of the first layer are poor. It put a perfect strong-or-not answer in place of every name and gained almost nothing, so that explanation fell, and the better headline is its own.
Also changed: the small reading, which credited the lists with conditions that names without them already had; "where rows leave room", which was backwards; "most of the head start is gone", which is half; a wrong label on the planted shares; and the untrained column beside the brakes, without which "drivers decide how much" looked learned. The table of brakes, the shares of false alarms and the unsteady chains are from its checks. We reran them.

## Links

[[lem-names-votes-2026-12-28]] · [[lem-names-ceiling-2026-12-28]] · [[lem-names-loop-2026-12-27]] · [[clean-neurons-42]] · [[neurons-basis-for-lem]]

**Evidence.** Prompts, answers, scripts, both reviews, both rehearsals and grades are in the team store as `lem-names-inputs-2026-12-28.tar.gz` (sha256 9a7406ec73f2ced9…). The Hub upload (`lem/names-inputs-2026-12-28/`) is waiting on a login.
