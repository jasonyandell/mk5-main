---
title: "Do our words fall shorter on the wide net? Names from the strongest rows, at 24 and 192 neurons (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Jason's inbox point 2 (2026-12-25), with the ruler of [[lem-names-that-can-lose-2026-12-27]].

## The question

Against concept list v2 the 24-neuron nets read cleaner than the 192-neuron ones (0.695 against 0.542, [[lem-fixed-conditioning-2026-10-20]]).
The essay expects bigger nets to have *narrower* neurons, so the gap may sit in our list: 70 coarse words fit coarse units.
**If so, a reader free to use any words should gain more on the wide net than on the narrow one**, over one word of the list (the unit needs a
sentence) and over any two (the unit needs more than a short sentence in our words).

This changes two things from the last study. Names come from a unit's strongest rows against its weak and silent ones, not from correlations over
all rows. And a name is graded on when the unit is *strong*, not on when it is open.

## The instrument

**Units (80), drawn by seed** (`prep.py`): 24 trained from each width (16 × 8 and 128 × 64; seeds 0 to 2; five from layer 1 and three from layer 2
each), 12 untrained from each width (three and one), and **eight control dials** whose rule we wrote: seven graded, such as "leading, stronger with
each trump I hold", and one unrelated OR. The dials carry random clutter over the input bits (one standard deviation is a tenth of their height), so their rows are not
spotless. They fill the gap the last study named: its known units were on or off.

**Deals** are the audit's held-out ones, split in half. Namers see fit deals. Everything is graded on the others.

1. **The namer** (`claude-opus-5-6`, no tools or memory, five units a call, all kinds shuffled) sees 46 fit rows of each unit: 12 from its hardest
   thousandth, 10 strong, 8 weak, 8 silent, 8 from the bottom of the other pole. It is told to look for the shared pattern, not a list of tiles, and to
   join two separate patterns by OR. It is not told there are several nets, widths, untrained twins or controls.
2. **The writer** (a second blind call) sees only the names. It turns each into a true/false predicate, one for each pole, and ten positions that should
   drive the unit and five near misses. The predicate language now has 15 of the list's own derived words ("I hold the highest live trump"), so that a
   name is not lost for want of a verb. No far positions this time: the last study's were quiet.
3. **The grade.** *Strong* means at least half the unit's 99.9th percentile on the fit deals.
   - **Name**: the *level score* of the predicate against *strong* on the unseen deals: MCC, with the rows reweighted so that every unit is strong in 5% of
     them. 1 is perfect, 0 is chance. It asks for precision, and it does not move with how rare *strong* is. Plain MCC, hit rate and false-alarm rate are beside it.
   - **Word**: the same for the best single word of the list on that unit, chosen on the fit deals from the 70 concepts, the raw input bits and their negations.
     This is the vocabulary the audit used. **Pair**: the best conjunction of any two of them.
   - **Gain** = name − word, and **gain over the pair** = name − pair. The name comes from 46 rows and no search; the word and the pair from a search over all fit
     deals. Each unit's heading tells the namer how often it is strong.
   - Chance: the other 79 predicates on the same unit, and the untrained units under the same treatment.
   - Off pole: MCC of the second predicate with the lowest 1% of the input. Intervals: units resampled within a width, 10,000 draws. That treats units as independent
     though they come from three nets a width, so the by-seed means are read beside them.

## Predictions, sealed before any name is written

- **C (the gate).** On the controls the median name reaches 0.6, at least 6 of 8 come within 0.2 of their own key, and swapped names average within
  ±0.05. If not, the trained names are reported but not read. The OR should come back as two jobs.
- **W1 (one word is not enough).** Mean gain is higher at 192 than at 24, and its interval excludes zero. An interval that includes zero is "open", not "no".
- **W1b (nor are two).** The same for the gain over the pair. This is the closer test of a vocabulary gap, and even it shows only "more than two of our words".
- **W2.** The names do as well at 192 as at 24: the point difference in mean name score is above −0.10.
- **W3.** The names are narrower at 192: the median share of rows where the predicate is true is lower than at 24.
- **T1.** At each width the mean trained name score is at least 0.10 above the untrained.
- **T2.** Names from strong rows find the centre: over the 48 trained units, drive positions are strong at least 0.40 of the time and near misses at most 0.20.
- **T3.** At least half of the 48 trained names beat their best single word. No prediction on the pair; our guess is that the search wins.

**Already seen.** The strong share itself, while setting the bands: the seed-0 medians in layer 1 are about 0.04 at 192 against 0.08 at 24, so the
wide units *are* narrower in raw activation, and W3 is partly settled. The controls' keys were scored to check
the grader, and four of the eight were recut after a first look. Nothing else has been scored.

## What this can and cannot show

- It asks whether units have words, and whose words. It does not ask why a unit's things are together, which is the essay's thesis.
  A gain at 192 would not be "the thesis winning"; none would not break it.
- A failed name is a bad reading before it is a bad unit. The namer sees rows, not the circuit in or out.
- The score leans on one cut for *strong*, stricter than the essay's 30% of maximum, so an offshoot may land in `weak`. AUC on the raw input and coverage are printed beside it.
- 24 units a width can see a difference in mean gain of about 0.15, not one of 0.05.

## Review before sealing

A fresh-context Opus subagent read the essay whole, then this page, the briefs and the scripts. Its main find: the first draft scored names by MCC, which would
have put the wide net 0.07 ahead with *perfect* names, only because its units are strong half as often. It showed this on synthetic units. Taken in part: its
replacement, hit rate minus false-alarm rate, has the opposite fault. It pays for loose words (on one control the best word beat the true rule, 0.87 to 0.40), so the level score
took its place. On perfect names for synthetic units (`grade.py tilt`) the gain over a word is 0.36 at 24 and 0.28 at 192 (standard errors 0.04), and over a pair 0.05 at
both: what tilt is left runs against W1. Taken in full: W1 narrowed to
what it shows and tied to its interval, W1b, the strong share in the namer's heading, the controls' keys, an invalid comparison dropped, two grader faults.

## Scope

These nets, these inputs (one position, uniform beliefs, no history), one namer model. What we learned from this model, not all of 42, yet.

## Links

[[clean-neurons-42]] · [[lem-names-that-can-lose-2026-12-27]] · [[lem-fixed-conditioning-2026-10-20]] · [[lem-width-tree-2026-10-17]] · [[lem-the-teacher]]
