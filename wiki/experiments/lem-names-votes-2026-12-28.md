---
title: "Naming neurons by their votes as well as their rows (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: active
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

## What this can and cannot show

- One way of showing votes. A reader who could ask for a tile's rows, or saw what the votes change in play, might gain more.
- D compares names by when a unit fires. It does not say which name is the better account of the unit.
- Three conditions handed over (`hint`) are stronger evidence than any vote table; G2 can show that the loop is not deaf, not how small a gain it could hear. The spread of D gives that.
- These nets, these inputs (one position, uniform beliefs, no history), one namer model. What we learned from this model, not all of 42, yet.

## Review before sealing

A fresh-context Opus subagent read the essay, the page before this one, this page, the code and the rehearsal. It found no scoring bug and seven things to change, all taken: the matching could be passed by copying the table (now also from the name alone); ±0.03 was wider than a gain the last page counted as real (now ±0.02);
the evidence gate stood at the first name, not where D is read; V3 could hold because lent votes hurt; "interval contains zero" on 24 units was no tie; V1 with V5 does not show that votes only repeat the rows; and our sentence on playable tiles was false. Also taken: the same-idea reader, the counts of terms against `other`, distractors from other nets for every kind.
Rehearsing the changed matcher then showed a bug of our own (two items could share an id), mended before the seal.
