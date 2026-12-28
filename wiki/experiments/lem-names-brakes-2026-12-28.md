---
title: "Naming what holds a neuron shut, beside what makes it strong (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). It takes the step [[lem-brakes-2026-12-28]] asked for.

**The short answer: whether a trained neuron is on is a plain matter, and a reader can say it. Among positions where its drive is there, one word of our old list tells held shut from on at 0.66 [0.62, 0.70] (untrained 0.35), and a reader's sentence at 0.78, once he is shown eight positions where it is held. Mostly it is *I am not on lead* or *I hold no trump*. Showing him the neuron's brakes by name adds only 0.021 [0.012, 0.031], and nothing we can show to the name for *strong* (+0.010 [−0.000, +0.019]). One reason, found afterwards: a brake holds almost as soon as it is on at all, and we had named it by when it is strong.**

## The plan, sealed before any call on these units

The step [[lem-brakes-2026-12-28]] asked for. Training turns most second-layer neurons of a wide net into gates held shut: brakes, the negative weights, decide *whether* a neuron is on, and the drive mostly decides *how much*. Our names have only ever said when a neuron is strong.

### The question

**If a neuron's hardest brakes are named first, blind, does a reader who sees them say better what holds the neuron shut? And does a reader who is shown both halves, when it is strong and when it is held shut, find a better name for when it is strong?**

The essay says that a neuron's negative side tells what distinction matters at this point of the circuit, and that a better question than *is it monosemantic* is what a neuron lets through and what it keeps out. Both questions here are about predicting: a tie would mean that a list of named brakes does not help a reader predict, not that brakes do not matter.

### The instrument

**Units.** 96 trained layer-2 units, 32 drawn from each of three fresh nets of 128 and 64 (the plain, centred ones of the last page, seeds 534, 538, 542), 12 from two of the same nets before training, and 20 **planted gates**. No namer has seen any of them. The split of deals, the cut for *strong* (half the 99.9th percentile) and the score for a `strong` name (MCC reweighted so that every unit is strong in 5% of rows) are as before.

**Held rows.** The drive of a unit is the sum over its positive weights. A row is *ready* if the drive is at least its median over the rows where the unit is on. A ready row where the unit is silent is **held**: only the brakes keep it silent. In the trained units 0.22 of rows are ready and 0.73 of those are held (medians).

**The score for `shut`.** Among ready rows, does the sentence tell the held ones from those where the unit is on? The same MCC, with both sorts weighing half: 1 perfect, 0 chance. *Near*: the same with only the third of held rows closest to firing.

**The brakes.** The eight first-layer units with negative weight that do most to tell held rows from ready rows where the unit is on: |weight| × difference in mean activation, on the fit deals (0.83 of that sum over all brakes, median). The job had said edge rows, the closest silent rows against the weakest firings. We changed that before any name was asked for, on ten units of a rehearsal net: added up with their true activations, on unseen deals, the eight chosen this way tell held from on at AUC 0.98, those chosen on edge rows at 0.96, and held rows are what the `shut` sentence is about. All 353 brakes of trained and untrained units are named blind from their own rows (a first name, two revisions), the namer not told what they are. On the fit deals their names score 0.56 on average for the 266 trained ones, 0.29 for the 87 untrained and 0.99 for the 39 planted parts.

**Planted gates.** The forty hand-written first-layer parts of [[lem-names-inputs-2026-12-28]] with their blind names from there; each gate adds three of them (weights 2, 2, 1) and subtracts five (3, 3, 2, 2, 2), at random, and is on above a bar. So we know the rule for *strong* and for *shut*.

**Arms.** Each a chain of three calls on the unit: first names, then two revisions with all attempts and their scores on the fit deals, 6 hits, 12 misses, 12 false alarms. Every arm is asked for both sentences, `strong` and `shut` (at most 35 words each, with a predicate), by one brief.

| arm | what it sees | chains |
|---|---|---:|
| `rows` | 46 rows (hardest, strong, weak, silent, most firmly shut) and its 28 votes: the old recipe. Its `shut` is a guess, never tested | 2 |
| `held` | the same, but 8 held rows in place of the most firmly shut; its `shut` is tested too, with 6 held rows it missed and 6 rows it wrongly called shut | 2 |
| `brakes` | the same as `held`, and the eight named brakes: pull, mean activation when held and when on, blind name, how good that name is | 2 |
| `lent` | the same as `held`, and the eight named brakes of another unit of the same net, the one that shares fewest (in the study none shares any but four untrained units) | 1 |
| `rough` | planted gates only: the same as `brakes`, but under the loose hand-made names of [[lem-names-inputs-2026-12-28]], which score about as well as those of trained brakes | 1 |

"The same calls" counts calls on the unit. Naming the brakes is extra (three calls each), and `held`, `brakes` and `lent` read some 12 rows more a revision than `rows`. Arms and kinds are shuffled into every call, five sections a call, never two of one unit, and no section beside a list naming a brake of its own unit that it is not shown.

**Grading.** The kept sentence of a chain is its best on the fit deals. A blind writer, who sees the sentence only, turns it into a predicate, twice in separate passes; the predicates are read on the unseen deals. A unit's score in an arm is the mean over chains and passes. The reader's own predicate stands beside it.

**Baselines for `shut`.** Other units' `shut` sentences (chance); the unit's own `strong` sentence denied (does `shut` say anything that *not strong* does not?). That denial cannot win on ready-and-on rows, most of which are only weakly on: even a perfect `strong` name, denied, scores about 0.48 there. So the two are also compared on held rows against ready rows where the unit is *strong*. And a cheap one: the best single word of our old list of 70, or its denial, chosen for each unit on the fit deals.

**With no reader.** What the eight brakes hold by themselves: *any* of their blind names true; the names added up by weight; the same with a perfect answer to *is this brake strong?*; their true activations added up.

**A small reading.** The five trained units that gain most on `shut` from the list and the five that lose most, own predicate: we read both sentences beside the list and say whether the brakes showed one idea, a longer list, or nothing visible. The choice is fixed here; the judgement is ours.

### Predictions, sealed before any call on these units

Intervals are over units (10,000 resamples); whole nets resampled stand beside them (three nets, probably too narrow). *Helps* needs an interval above zero; inside ±0.02 is *any difference is smaller than 0.02*; else *not resolved*. Trained units unless said. "Blind" is the blind writer's score.

**First question, main number E: `brakes` less `held`, the `shut` sentence. Second question, main number D: `brakes` less `held`, the `strong` name.** Both show held rows, so only the named brakes differ. `brakes` less `rows`, both halves against the old recipe, is given beside D as *the whole package*. For E and D: *helps* if the interval is above zero and the mean at least 0.02; *helps a little* if above zero and the mean smaller; *smaller than 0.02* if the interval holds zero and lies inside ±0.02; else *not resolved*.

- **G1 (planted gate).** On the 20 planted gates, own predicate: `brakes` beats `held` on `shut`, interval above zero, and reaches 0.80 of the rule's own score. If it fails, a tie in E says nothing.
- **G2.** With loose names too: `rough` beats `held` on `shut`, own, interval above zero.
- **B1. Named brakes help to say what holds it shut**: E above zero (we expect *a little*).
- **B2. It is this unit's brakes that do it**: `brakes` less `lent`, `shut`, above zero. Said only with B1.
- **B3. They help most at the first try**: by own predicate the gain of `brakes` over `held` on `shut` is larger at the first name than at the last, interval above zero.
- **S1. The `strong` name hardly gains**: the mean of D is below 0.02 and so is that of `held` less `rows`. In the rehearsal 0.76 of the false alarms of `strong` names were rows where the unit is weakly on and only 0.07 held rows, so there is little for the brakes to mend. A small D would say nothing against brakes.
- **S2. The whole package helps the `strong` name**: `brakes` less `rows` above zero.
- **H1. The shut half is the easier half to say.** The `shut` sentence tells held from on better than the `strong` name tells strong from weakly on, both half and half: `held` arm, difference at least 0.20 at the lower end. (Two different questions on one scale; a unit's input decides both.)
- **H2. It is often one plain fact.** The best single word of our old list of 70, or its denial, chosen on the fit deals, tells held from on at 0.50 or more on average in trained units (the first reader's list of 17 already gives 0.49), and at least 0.15 better than in untrained ones (lower end, units of both sorts resampled).
- **H3. The sentence adds to the word**: `held`, `shut`, less that word, above zero.
- **H4. It is not the `strong` name turned round**: `held` arm, on held rows against ready rows where the unit is strong, `shut` less the unit's own `strong` name denied, above zero.

**Already seen.** The brakes' names and scores. One rehearsal of every step on 10 trained, 2 untrained and 4 planted other units, before `lent` lists were freed of shared brakes and before `rough`. Trained units there, blind: `strong` 0.502 (`rows`), 0.515 (`held`), 0.521 (`brakes`), 0.507 (`lent`); `shut` 0.642, 0.782, 0.795, 0.777; `shut`, `brakes` less `held` +0.013 [−0.005, +0.031], own +0.077 at the first name and +0.016 at the last; strong from weakly on 0.40; the best single word 0.70 for `shut` (untrained 0.36), 0.33 for `strong`; H4's difference +0.18. Planted: `shut` 0.58 (`held`), 0.90 (`brakes`). So every direction here has been seen once on ten units; H1 to H4 and G1 are safe bets, B1, B2 and G2 are not. No sentence about any unit of the study exists.

### What this can and cannot show

- One way of showing brakes, by name. A brake's name says when it is *strong*; the unit gets its weaker activations too.
- A better `shut` may partly be a list copied from the names. Terms are counted beside it.
- `ready` is our definition, and held rows are only about 0.18 of all silent ones (median). `shut` is about those, not about everything that keeps a neuron silent.
- Part of this is arithmetic. In a ready row *held* means that the brakes outweigh drive and bias, and the brakes shown are chosen on the same contrast. That their true activations tell held from on is no finding. The claims are only about what a reader can say, and what a word can.
- `ready`: A unit whose drive is there in a different sense may be held at other rows.
- These nets, these inputs (one position, uniform beliefs, no history), one namer model for every step. What we learned from this model, not all of 42, yet.

### Review before sealing

A fresh-context Opus subagent read the essay, the last two pages, this plan, the code and the rehearsal. It found no scoring bug and six things to change, all taken: the denied `strong` name was beaten by construction, hence the comparison on strong rows; `brakes` less `rows` on `shut` tests the held rows and not the brakes, so `brakes` less `held` is the main number; a decision rule that overlapped itself; no cheap baseline for `shut`, hence the single word; the circular part, now said; and `lent` lists that shared a brake with 73 of 96 units, now none. The `rough` arm came from its remark that planted names are far better than real ones.

## Results

Run 2026-12-28 as sealed. Means on unseen deals, blind writer (own predicate in brackets):

| arm | 96 trained: `shut` | `strong` | 12 untrained: `shut` | `strong` | 20 planted: `shut` | `strong` |
|---|---:|---:|---:|---:|---:|---:|
| `rows` (old recipe; `shut` is a guess) | 0.636 (0.636) | 0.635 (0.639) | 0.280 | 0.236 | 0.332 | 0.786 |
| `held` (held rows shown) | 0.782 (0.783) | 0.631 (0.636) | 0.336 | 0.220 | 0.619 | 0.771 |
| `brakes` (and the brakes named) | **0.802** (0.803) | **0.641** (0.649) | 0.391 | 0.242 | 0.853 | 0.833 |
| `lent` (another unit's brakes) | 0.781 (0.782) | 0.629 (0.636) | 0.368 | 0.242 | 0.617 | 0.768 |
| `rough` (loose names) | | | | | 0.735 | 0.794 |
| best single word of 70 | 0.662 | 0.330 | 0.353 | 0.187 | 0.502 | 0.318 |
| no reader: brakes' names added up | 0.650 | | 0.389 | | 0.869 | |
| no reader: their true activations added up | 0.819 | | 0.602 | | 0.892 | |

`shut` and `strong` are on different scales (half and half; 5%). Chance is 0; other units' `shut` sentences score 0.02 to 0.10.

**E = +0.021 [+0.012, +0.031]** (nets the same). By the sealed rule named brakes *help* to say what holds a neuron shut, but only just: the mean sits on the bar of 0.02, the median unit gains 0.004, and on the third of held rows closest to firing nothing is shown (+0.008 [−0.001, +0.018]). **D = +0.010 [−0.000, +0.019]**: for the `strong` name any gain is *smaller than 0.02* (own +0.013 [+0.005, +0.022]).

| prediction | result |
|---|---|
| G1 planted: `brakes` beats `held`, `shut`, own; 0.80 of the rule | **held**: +0.235 [+0.174, +0.299]; 0.96 of the rule |
| G2 planted, loose names | **held**: +0.116 [+0.074, +0.164] |
| B1 E above zero | **held** |
| B2 the unit's own brakes beat lent ones | **held**: +0.022 [+0.011, +0.034]; lent against none −0.001 [−0.010, +0.008] |
| B3 the gain is larger at the first name | **held**: 0.041 at first, 0.020 at last, own; difference +0.021 [+0.004, +0.038], over nets [−0.002, +0.042] |
| S1 the `strong` name hardly gains | **held**: D +0.010; held rows alone −0.004 [−0.011, +0.004] |
| S2 the whole package helps the `strong` name | **failed**: +0.006 [−0.003, +0.014] (own +0.010 [+0.003, +0.017]) |
| H1 `shut` is easier than *how much*, by 0.20 | **held**: 0.782 against 0.485, +0.297 [+0.258, +0.335] |
| H2 one word gives 0.50; 0.15 over untrained | **held**: 0.662; +0.310 [+0.238, +0.379] |
| H3 the sentence adds to the word | **held**: +0.119 [+0.090, +0.149] |
| H4 it is not the `strong` name denied | **held**: 0.873 against 0.754, +0.119 [+0.099, +0.140]; but untrained units give +0.119 too, so it is nothing learned |

Ten of eleven held. The rehearsal had shown H1 to H4 and G1.

## Reading it

All worked out after the results, with the second reader (below).

- **Training makes it plain whether a neuron is on.** Of the positions where the drive is there, one word of our old list tells the held from the on at 0.66 (untrained 0.35), and a sentence at 0.78 (untrained 0.34). For 54 of 96 units the best word is *I am not on lead* (31) or *I hold no trump* (23); for 23 it is which pip was trump, that is, where the count tiles lie.
- **It is the plain condition for being on, said backwards.** Held rows are not special for this: all silent rows against on rows give 0.63 by one word, and a linear readout of the 70 words gives 0.79 there and 0.80 on held rows. What held rows do is teach a reader to say it: eight of them lift `shut` by 0.146 [0.121, 0.172], already at the first name, before any test.
- **It is in which brake sits on which neuron.** Deal the brakes' weights out at random among the feeders, drive untouched, and one word falls from 0.63 to 0.44 (42 units; own less dealt +0.188 [+0.128, +0.248]). Deal the drive out instead and it falls by 0.042 [0.005, 0.080]. The last page found that how much the brakes do comes from their size, not their wiring. *What they say* is in the wiring.
- **How much is harder to say than whether.** H1's gap of 0.30 overstates it, since nobody was asked for *strong against weakly on*. One readout fitted to each question gives 0.80 against 0.53, a gap of 0.27; untrained 0.49 against 0.42.
- **Why the list of brakes adds so little: we name a brake by the wrong rows.** The best single brake of a unit, by its true activation with its own best cut, tells held from on at 0.62 [0.60, 0.65], nearly as well as the word. Its blind name gives 0.44, and a perfect answer to *is this brake strong?* no more (0.42). The best cut lies at 0.035 of the brake's near-maximum (quartiles 0 and 0.18), and we call a unit strong at 0.5. A brake holds almost as soon as it is on at all; our name says only when it shouts. The names' errors are not the trouble, the question they answer is.
  So the weak activations of a brake are not noise here. The essay expects this of dials in early layers.
- **E is not a sign of training.** Named brakes help untrained units at least as much, +0.054 [+0.023, +0.086], on twelve units. In the trained ones ten units carry 0.65 of the gain, and without the five largest it is 0.013 [0.006, 0.020].
- **The `strong` name had little to gain.** Of its false alarms 0.75 are rows where the neuron is weakly on, 0.08 held rows.

**The small reading.** In all five units that gain most, the better sentence adds a condition that stands in a listed brake's name: 53 (0.18 to 0.44: a five-count 3-2 that I hold or that is played, the hardest brake), 41 (the same with a ten-count 5-4, the hardest brake), 14 (*I hold no trump*, the hardest), 44 (0.84 to 0.97: *or I am on lead*, the third brake) and 52 (*I play second*, the third). In 44 and 52 the `lent` or `held` sentences came near it too. Of the five that lose most (0.04 to 0.05), 49 took an extra condition that did it harm, *partner is winning*; 3, 27, 48 and 85 are long lists with or without the brakes. So where the list helped, it lent a condition. We saw one idea shown in 53 and 41.
By eye the good `shut` sentences are often one clause: *the 6-5 is not a ten-count tile in this deal*, or *I hold no trump at all*. The weak ones (53, 41, 3) are lists or loose cuts in every arm, and `strong` sentences are mostly long lists of cases.

**What we do from here.** Give every neuron two sentences: when it is on at all, or what holds it shut, from held rows; and when it is strong. The first is cheap and good. Two things to try, each a sealed test: name brakes by when they are *on*, not strong, and show those; and ask for *strong against weakly on* directly, with those rows and that test.

## Review after the results

A second fresh-context Opus subagent read the essay, the sealed plan, the code, the outputs and our draft. It found no scoring bug and eight claims to change, all changed: that held rows are special (on against off is as plain); H1's gap; H4, which untrained units show too; the wiring claim, for which it built the right control; two sentences about what the reader does with the list; the size of E; and a control on planted gates that proved little. It proposed another headline, that no single brake says what the word says. We checked that with the brakes' true activations and it did not hold: one brake nearly does, if its cut is low. That check is ours and nobody has reviewed it. We reran its scripts.

## Links

[[lem-brakes-2026-12-28]] · [[lem-names-inputs-2026-12-28]] · [[lem-names-votes-2026-12-28]] · [[clean-neurons-42]] · [[neurons-basis-for-lem]]

**Evidence.** Prompts, answers, scripts, both reviews, the rehearsal and grades are in the team store as `lem-names-brakes-2026-12-28.tar.gz` (sha256 5ed488da4acb538d…). The Hub upload (`lem/names-brakes-2026-12-28/`) is waiting on a login.
