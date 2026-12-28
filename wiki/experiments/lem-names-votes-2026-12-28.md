---
title: "Naming neurons by their votes as well as their rows (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

The next step of [[lem-names-ceiling-2026-12-28]]. There, eight rounds of revising names from firing rows alone never turned up a new idea after the third round, and we guessed that the reader needed other evidence, not more tries.

## The question

A layer-2 neuron does its work through 28 output weights: when it is on, it votes for some tiles and against others. The essay asks us to read a neuron as a gate, by what it hands on and not only by what sets it off. **Does a reader who also sees a neuron's votes find a better name for when it fires, at the same number of calls?**

The score only asks *when the neuron is strong*. That favours rows: they are drawn from the very thing scored. A name can also be better by saying what the neuron is for, and this score cannot see that. So a tie here means "the votes do not help a reader predict firing". It would not mean that votes are useless for understanding.

## The instrument

**Units.** 95 trained layer-2 units that no namer has seen (14, 33 and 48 from nets of 16+8, 32+16 and 128+64 neurons, three nets each), 15 from untrained nets of the same shapes, and **24 planted units**: a ReLU over four to six sayable conditions plus clutter, the twelve of the last study and twelve written by hand before any call.
Rows, the split of deals, the cut for *strong* (half the 99.9th percentile) and the score (MCC reweighted so that every unit is strong in 5% of rows) are as before.

**How a vote list is shown.** Decided before any call:
- all 28 raw output weights of the unit, less their mean (only differences between tiles can change a play), over the largest in size, two decimals;
- laid out by the suit a tile leads, trumps first, high to low; then the six tiles most for and the six most against;
- nothing taken from the rows: no word on how often a tile could be played, which would tell the reader about firing by the back door. The price: about a fifth of the trained units have a tile they can hardly ever play when strong (under 2% of strong rows), and that vote is shown all the same. D is also given without those units.
- the brief says what votes are, that they are what the unit is *for*, and that the rows decide.

A planted unit has no readers, so its votes are fitted: over the rows where a tile can be played, the slope of that tile's score in one trained net (less the mean of the legal tiles) on the planted unit's activation. Done the same way for real units, this gives back their true weights with a median correlation of 0.6 to 0.7, trained or not.

**Arms.** Each is a chain of four calls: a first name from 46 rows, then three revisions, each shown all earlier attempts with their scores, 6 hits, 12 misses and 12 false alarms. One brief for all.

| arm | what it sees | chains |
|---|---|---:|
| `rows` | rows | 2 |
| `votes` | the same first rows, and its votes | 2 |
| `other` | the same first rows, and the votes of another unit of the same net | 1 |
| `hint` | planted units only: rows, and three of the conditions the unit really adds up | 1 |

`other` separates what the votes say from having a longer prompt with a table in it. `hint` shows whether this loop can turn good evidence into a better score at all. All arms and kinds are shuffled into every call, five sections a call, never two of one unit, under labels that say nothing.

**Grading.** The kept name of a chain is its best by score on the fit deals. A blind writer, who sees the sentence only, turns it into a predicate, twice in separate passes; the predicates are read on the unseen deals. A unit's score in an arm is the mean over its chains and both passes. The reader's own predicate is reported beside it at every round.

**Matching.** A second blind reader gets a kept name of a first chain with four vote tables, the unit's own, the lent one and two from other nets of its kind, and picks the one such a unit would have. Chance is 0.25. It does so twice, in separate calls: from the name alone, and with the at most 15 words
the reader wrote in every arm on what the unit makes me play. A reader with votes can copy those words off the table, so only the match from the name alone says whether the votes reached the name.

**Same idea?** A third blind reader compares, for each trained unit, its `rows` name with its `votes` name from the same first rows, and with the name of the second `rows` chain as the yardstick, and says whether the main idea is another. Two readings each.

## Predictions, sealed before any call on these units

**Main number: D, votes minus rows, mean over the 95 trained units, blind-written, unseen deals.** The interval over units (10,000 resamples) decides; whole nets resampled stand beside it (three nets a width, so probably too narrow). *Votes help* if the interval is above zero; *votes hurt* if below;
*any difference is smaller than 0.02* if it lies inside ±0.02, which is what five more rounds of revising were worth; else *not resolved*.

- **G1 (planted units pass).** On the 24 planted units `rows` and `votes` each reach at least 0.80 of the true rule's own score, and swapped names average within ±0.05. If `rows` fails, D is a fact about this reader only. If only `votes` fails, the fitted votes misled it.
- **G2 (the loop can use evidence).** On planted units `hint` beats `rows` after three revisions by the reader's own predicate, interval clear of zero. The same blind and at the first name are reported. If it fails, a tie in D cannot be read as "votes do not help".
- **G3 (the votes reached the names).** Trained units, from the name alone: `votes` names pick their own table more often than `rows` names, interval clear of zero.
- **V1.** Any difference is smaller than 0.02: the interval of D lies inside ±0.02.
- **V2.** Votes help at the start: by own predicate the gain at the first name is above zero, interval clear, and larger than after three revisions.
- **V3.** The right votes beat lent ones (`votes` minus `other`, blind), interval clear of zero. "The right votes help" is said only if D is above zero too; `other` minus `rows` is given beside it, since lent votes may simply hurt.
- **V4.** On planted units, too, D's interval lies inside ±0.02. (24 units with little room above them: "not resolved" is the likely other end.)
- **V5 (firing lets a reader recognise the votes).** On trained units, names made from rows alone pick the unit's own table more often than chance: interval above 0.25, from the name alone. The lead over untrained units is given with its interval; with 15 of those it is not a prediction.
- **V6 (no new idea).** Main ideas differ between `votes` and `rows` no more often than between two `rows` chains: the interval of the difference lies below +0.10.
- **V7 (shorter, but not because of what the votes say).** `votes` names have fewer terms than `rows` names, interval clear of zero, and so do `other` names; `votes` against `other` contains zero.

V1 and V5 together would mean that rows alone let a reader recognise the votes and that seeing them does not help him say when the unit fires. They would not show that votes hold nothing more.

**Already seen.** The rehearsal: all steps on 12 other trained, 6 untrained and 6 planted units (the last are among the 24 here; their calls are made anew). There D was −0.007 with a spread of 0.066 a unit, own table from the rows name 0.75, votes names two terms shorter, and lent votes did the same; V1, V5 and V7 lean on it. The rules' own scores on unseen deals. The votes of five units of this study and how often their tiles can be played, while choosing the layout. No name of these units exists.

## Results

Run 2026-12-28 as sealed. Means on unseen deals of the kept name:

| arm | 95 trained, **blind** | own predicate after 0, 1, 2, 3 revisions | 15 untrained, blind | 24 planted, blind | share of the planted rule's score |
|---|---:|---|---:|---:|---:|
| `rows` | 0.604 | 0.488, 0.571, 0.598, 0.615 | 0.247 | 0.829 | 0.95 |
| `votes` | **0.621** | 0.510, 0.586, 0.609, 0.628 | 0.254 | 0.824 | 0.95 |
| `other` (lent votes) | 0.600 | 0.474, 0.564, 0.594, 0.613 | 0.241 | 0.811 | 0.93 |
| `hint` | | | | 0.846 | 0.97 |

**D = +0.017 [+0.005, +0.031]** over units; whole nets resampled [−0.000, +0.039]. By own predicate +0.012 [+0.004, +0.021]; nets [+0.001, +0.024]. By the sealed rule, *votes help*. The gain is small.

| prediction | result |
|---|---|
| G1 planted units reach ≥ 0.80 of the true rule's score in both arms, swapped within ±0.05 | **held**: 0.95 and 0.95; +0.007, +0.008 |
| G2 `hint` beats `rows` after three revisions, own | **held, barely**: +0.016 [+0.0002, +0.034]; blind +0.016 [−0.000, +0.033]; first name +0.047 [−0.001, +0.094] |
| G3 `votes` names pick their own table more often, from the name alone | **failed**: 0.77 against 0.72, +0.053 [−0.021, +0.137] |
| V1 any difference is smaller than 0.02 | **failed**: D is above zero, and may be as large as 0.03 |
| V2 votes help at the first name, and more than after three revisions | **held in part**: +0.023 [+0.006, +0.039] at the first name; the shrinking, 0.010 [−0.007, +0.028], is not settled |
| V3 right votes beat lent ones | **held**: +0.022 [+0.006, +0.038]; lent votes against rows −0.005 [−0.023, +0.013] |
| V4 planted D inside ±0.02 | **held**: −0.005 [−0.017, +0.007] |
| V5 `rows` names pick the unit's own votes above chance | **held**: 0.72 [0.62, 0.81], chance 0.25; untrained 0.20; lead +0.52 [+0.28, +0.72] |
| V6 no new idea | **held**: another main idea in 0.02 of units, against 0.08 between two `rows` chains; −0.058 [−0.111, −0.011] |
| V7 `votes` and `other` names shorter | **failed**: `votes` names are longer by 1.0 term [0.2, 1.8], `other` −0.2 [−1.2, +0.8] |

Six of the ten held, one in part, three failed, our main one (a tie) among them.

## Reading it

Worked out after the results, with the second reader (below). "Own" is the reader's own predicate, before a sentence is written and read.

- **The votes help, and it is this unit's votes that do it.** From another unit's table we saw no gain (−0.005 [−0.023, +0.013]). The gain is alike in both chains (+0.016 [−0.003, +0.038], +0.018 [+0.001, +0.037]), and it stands without the 20 units that have a hardly ever playable tile (+0.017).
- **It is about 0.01, not 0.02.** Two of the largest blind gains (+0.37, +0.33) are not the votes' doing: the blind writer misread one `rows` sentence of each (0.79 to 0.11, 0.91 to 0.31). Without those two units D is +0.010 [+0.001, +0.019], close to the own figure of +0.012 [+0.004, +0.021]. Five more rounds of revising were worth 0.02.
  The median unit gains 0.003 blind and 0.006 own; 52 go up, 42 down.
- **A second try from rows does at least as well, at twice the calls.** One chain with votes less the better of two `rows` chains (picked by fit score): +0.001 [−0.022, +0.020] blind, −0.011 [−0.019, −0.002] own.
- **A separate finding: from when a neuron fires, a reader can often tell what it votes for.** From a name made of rows alone, a blind reader picks the unit's own votes among four tables 0.72 of the time; for untrained units 0.20, no better than chance, on 15 units with poor names. Some of this may be plain sense about what a player does in such a position:
  planted units, whose votes were fitted from a trained net's scores, are matched as often (0.71). We expected this to explain why votes add so little, but the split does not show it: units whose `rows` name already picks its votes gain as much (+0.017) as the others (+0.015).
- **Seeing votes seldom gave another main idea** (0.02 of units). The 0.08 between two `rows` chains is no fair yardstick for "less often", since those also had different first rows. Names got a term longer (over nets [−0.2, +2.2]).
- **How deaf is the loop?** On planted units, three true conditions handed over bought only +0.016, where little room was left, and fitted votes bought nothing. So a small D speaks of this reader and this score as much as of the votes.

Three units, scores by own predicate, first chain then second:

| unit | votes for, against | from rows | with votes |
|---|---|---|---|
| 32+16, seed 0, 15 | 4-1, 5-4, 4-3, 4-2; not 4-4, 4-0 | 0.51, 0.67: not leading, no four in hand, the 4-4 is a ten, and I hold a trump | 0.74, 0.73: the same, or an opponent has just played the 4-4 |
| 128+64, seed 1, 19 | fives; not fours | 0.31: I lead and no opponent can trump. 0.40: another rule, on count tiles and my trumps | 0.49, 0.45: I lead, the 4-4 is a ten, and nobody can trump or my side bid with trumps in hand |
| 128+64, seed 0, 4 | low trumps; not 6-6, 3-3 | 0.30, 0.43: not leading, I hold no trump, four or more are gone | 0.29, 0.27: the same |

**What we do from here.** Show the votes: they cost a few lines and no call. Where calls are free, try again as well. Votes are no rescue for a unit that rows leave unnamed: of the 8 units with both `rows` names below 0.4, the best `votes` name reached 0.50. The next evidence to try is what feeds a layer-2 unit: which layer-1 neurons, by name.

**Evidence.** Prompts, answers, scripts and grades are in the team store as `lem-names-votes-2026-12-28.tar.gz` (sha256 a545b489f0aefaa0…). The Hub upload (`lem/names-votes-2026-12-28/`) is waiting on a login.

## What this can and cannot show

- One way of showing votes. A reader who could ask for a tile's rows, or saw what the votes change in play, might gain more.
- D compares names by when a unit fires. It does not say which name is the better account of the unit.
- Three conditions handed over (`hint`) are stronger evidence than any vote table; G2 can show that the loop is not deaf, not how small a gain it could hear. The spread of D gives that.
- These nets, these inputs (one position, uniform beliefs, no history), one namer model. What we learned from this model, not all of 42, yet.

## Review before sealing

A fresh-context Opus subagent read the essay, the page before this one, this page, the code and the rehearsal. It found no scoring bug and seven things to change, all taken: the matching could be passed by copying the table (now also from the name alone); ±0.03 was wider than a gain the last page counted as real (now ±0.02);
the evidence gate stood at the first name, not where D is read; V3 could hold because lent votes hurt; "interval contains zero" on 24 units was no tie; V1 with V5 does not show that votes only repeat the rows; and our sentence on playable tiles was false. Also taken: the same-idea reader, the counts of terms against `other`, distractors from other nets for every kind.
Rehearsing the changed matcher then showed a bug of our own (two items could share an id), mended before the seal.

## Review after the results

A second fresh-context Opus subagent read the essay, the sealed plan, the outputs and our draft. It found no scoring bug and four claims to change, all changed: that the match between firing and votes *explains* the small gain; that the gain is under half of what five more rounds bought (it is 0.004 to 0.021 by own predicate); that votes "sharpen but do not change" a name, which leaned on a yardstick with other first rows;
and "more calls do as much", which hid that they cost twice as many and that by own predicate they do better. It also gave the figure without the two misread units, the planted match, and the count of unnamed units. We reran its checks.

## Links

[[lem-names-ceiling-2026-12-28]] · [[lem-names-loop-2026-12-27]] · [[lem-why-votes-oppose-2026-12-27]] · [[clean-neurons-42]] · [[neurons-basis-for-lem]]
