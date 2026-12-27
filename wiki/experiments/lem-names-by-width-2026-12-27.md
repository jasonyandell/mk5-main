---
title: "Do our words fall shorter on the wide net? Names from the strongest rows, at 24 and 192 neurons (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

> **Later the same day:** with a reader that revises its names, the width gap W1 shrinks to +0.043 [−0.041, +0.126]. Read it as open ([[lem-names-loop-2026-12-27]]).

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
   name is not lost for want of a verb. No far positions this time: the last study's were quiet (added later, below).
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

## Results

Run 2026-12-27 as sealed. All 1,200 written positions were legal after repair and every predicate parsed. Means over units, on unseen deals:

| | units | name | best word | best pair | gain over word | gain over pair | swapped names | drive strong | near | said true |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control dials, our rules | 8 | 0.80 | 0.56 | 0.71 | +0.24 | +0.09 | −0.01 | 1.00 | 0.00 | 0.064 |
| trained, 24 neurons | 24 | 0.43 | 0.39 | 0.49 | +0.04 | −0.06 | 0.01 | 0.56 | 0.08 | 0.118 |
| **trained, 192 neurons** | 24 | **0.54** | 0.40 | 0.52 | **+0.14** | +0.02 | 0.00 | 0.45 | 0.03 | 0.086 |
| untrained, 24 neurons | 12 | 0.19 | 0.22 | 0.27 | −0.03 | −0.08 | 0.01 | 0.34 | 0.07 | 0.195 |
| untrained, 192 neurons | 12 | 0.26 | 0.26 | 0.32 | −0.00 | −0.06 | 0.01 | 0.53 | 0.12 | 0.138 |

**The namer passes on known dials**, which the last study could not test. From rows alone it named all eight rules, median 0.80, and called the unrelated OR, and no other
control, two jobs: "I play last ... and partner is currently winning it, OR I am on lead holding the 4-4".

| prediction | result |
|---|---|
| C the gate: median 0.6, 6 of 8 near their key, swapped within ±0.05 | **held** (0.80; 8 of 8; −0.01; the OR came back as two jobs) |
| W1 the gain over a word is higher at 192, interval clear of zero | **held**: +0.100 [+0.024, +0.179] |
| W1b the gain over a pair is higher at 192, interval clear of zero | **held**: +0.081 [+0.024, +0.142] |
| W2 names do as well at 192 (above −0.10) | **held**: +0.107 [−0.010, +0.223] |
| W3 names are narrower at 192 | **held** on the point only: median share of rows −0.044 [−0.089, +0.018] |
| T1 trained names 0.10 above untrained | **held**: +0.24 [+0.16, +0.33] and +0.28 [+0.16, +0.40] |
| T2 drives strong ≥ 0.40, near misses ≤ 0.20 | **held**: 0.50 and 0.06 |
| T3 half the 48 names beat their best word | **held**: 35 |

**How firm is W1?** Borderline once nets, not units, are the evidence. The registered interval treats units as independent. Resampling the three nets a width first (post hoc) gives
[−0.001, +0.214] for the word and [−0.002, +0.174] for the pair. By seed the gain is 0.01, 0.03, 0.08 at 24 and 0.11, 0.08, 0.23 at 192; seed 2 of the wide net carries about half, and
without it the gaps are +0.056 and +0.041. The untrained widths differ by +0.024 [−0.014, +0.062], so little of it comes with the architecture.

## Reading it

- **The list does not fit the wide net worse on this score: 0.39 and 0.40.** What differs is how far a free sentence gets beyond it. Names reach 0.6 on 9 of 24 wide units and
  3 of 24 narrow ones. In these nets narrower units are easier to put into words, as the essay reports of bigger models.
- **So the old clean-share gap (0.695 against 0.542) should not be read as "the narrow net is easier to understand".** On the hardest 1% of rows, one of 70 words fits a narrow
  net's unit more often. Asked when a unit is strong, a reader does at least as well on the wide net.
- **Words list v2 lacks**, from the wide units whose names most outrun any pair of its words. Each was tested on unseen deals:

| unit (128 × 64) | the name, shortened | name | best pair |
|---|---|---:|---:|
| seed 2, L1 118 | left led a low four and I play last | 0.79 | 0.49 |
| seed 2, L1 69 | I hold the 6-5, it is worth ten, and the 6-6 has not been seen in a finished trick or my hand | 0.95 | 0.73 |
| seed 2, L1 124 | right just led the 0-0 or a high four, and I am next | 0.68 | 0.54 |
| seed 2, L1 60 | I hold no trump, or one, while three or more are still out | 0.49 | 0.37 |
| seed 1, L1 2 | partner has just played the 3-3, or it is gone, and I hold low threes | 0.60 | 0.52 |

  They are *particular tiles in a particular seat*, or two facts with a count in them. The list speaks of roles ("partner is winning") and seldom of tiles.
- **A plain search is still a strong rival.** The best pair of words beats the sentence on 16 of 24 narrow units and 14 of 24 wide ones, with all the fit deals to search against 46 rows. A namer
  that could test its name on fit rows and revise it is the obvious next step.
- **The narrow units are where our reading is weakest**: 0.43, and six names of 24 offer two patterns (four of 24 on the wide net). Broad, or mixed, or badly read: this test cannot say. Watching
  them grow can.

## Added after the results: AUC, coverage and far positions

Roster job 0069 asked for the last study's columns too. The names, predicates and cuts are the sealed run's, and the AUC and coverage means were already in its log, so
those are post hoc. The far positions are new: a blind writer saw only the names and wrote five for each, "as distant from the name as you can invent". Before any was written we
sealed one bar for the trained units (at most 0.15 strong) and one for the controls (none). All 400 were legal.

| | AUC | swapped names | coverage | said true | drive strong | near | far |
|---|---:|---:|---:|---:|---:|---:|---:|
| control dials, our rules (8) | 0.990 [0.989, 0.990] | 0.50 | 0.542 [0.539, 0.544] | 0.064 | 1.00 | 0.00 | 0.00 |
| trained, 24 neurons (24) | 0.863 [0.863, 0.864] | 0.50 | 0.369 [0.368, 0.370] | 0.118 | 0.56 | 0.08 | 0.01 |
| trained, 192 neurons (24) | 0.894 [0.893, 0.894] | 0.48 | 0.469 [0.468, 0.470] | 0.086 | 0.45 | 0.03 | 0.01 |
| untrained, 24 neurons (12) | 0.712 [0.711, 0.714] | 0.50 | 0.337 [0.334, 0.339] | 0.195 | 0.34 | 0.07 | 0.03 |
| untrained, 192 neurons (12) | 0.770 [0.769, 0.771] | 0.50 | 0.313 [0.311, 0.315] | 0.138 | 0.53 | 0.12 | 0.00 |

Means over units. Brackets are 200 resamples of the 12,500 unseen deals (217,404 rows), with the units held fixed. They are narrow because deals are plentiful; units and nets are
the scarce thing. AUC ranks the raw input. Coverage is the share of all the unit's activation that falls where the predicate is true, so chance is "said true".

- **Far: held.** 2 of 240 positions on trained units were strong, none of 40 on the controls. Real rows are strong 5% to 9% of the time. Untrained units are as quiet (2 of 120), so
  this shows the names have an outside. It is not evidence that training made the units clean.
- **On these two scores the width gap is open.** 192 minus 24 is +0.030 in AUC and +0.100 in coverage. Both clear zero over deals, and neither does over units
  ([−0.023, +0.089] and [−0.006, +0.206]) or nets ([−0.046, +0.121] and [−0.047, +0.237]). W1 is about the gain over our words, which these do not measure.
- **A right name does not cover everything.** The controls' names cover 0.54, because a name says when a dial is *strong* and a dial is also weakly on elsewhere. Read the trained
  0.37 and 0.47 beside that, not beside 1.
- **The gate was not a separate run.** Controls were shuffled in with the trained units, and the rule was to leave the trained names unread if the controls failed. They passed.
- The dials now live in `lem/probe/names.py` (`CONTROLS`, `control`, `clutter`), with a test that each one's own rule reads it best.

**Evidence.** Rows, prompts, answers, scripts and grades are in the team store as `lem-width-names-2026-12-27.tar.gz` (sha256 6a4aef5e7961e20b…). The added section is `lem-width-names-far-2026-12-27.tar.gz` (sha256 bf7020e49be251fb…). The Hub upload
(`lem/width-names-2026-12-27/`) is waiting on a login; the rows and nets it reads are already public there.

## What this can and cannot show

- It asks whether units have words, and whose words. It does not ask why a unit's things are together, which is the essay's thesis.
  A gain at 192 would not be "the thesis winning"; none would not break it.
- A failed name is a bad reading before it is a bad unit. The namer sees rows, not the circuit in or out.
- The score leans on one cut for *strong*, stricter than the essay's 30% of maximum, so an offshoot may land in `weak`. AUC on the raw input and coverage are in the added section.
- Many units turn on *which tiles carry count*, which changes with the trump suit. Written positions are all sixes trump, so such a unit gets no strong drive: its 0.0 is ours.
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
