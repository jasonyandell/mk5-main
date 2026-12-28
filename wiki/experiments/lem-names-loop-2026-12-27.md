---
title: "A namer that tests its own name and revises it (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

The next step of [[lem-names-by-width-2026-12-27]]. There a reader named each unit once, from 46 rows. Searching our word list for a pair still
beat its sentence on 30 of 48 trained units. That reader never found out where its name failed.

## The question

**Does a reader that tests its name, sees the errors and revises get a better name, one that still works when only the sentence is passed on?**
The essay's method is this loop of conjecture and test, and it blames the 2023 explainers' poor showing partly on not having it.

## The instrument

**Units**: the same 80 (24 trained units from each width, 12 untrained from each, eight control dials), the same split of deals, the same cut for *strong*, the same score:
MCC with the rows reweighted so that every unit is strong 5% of the time (1 perfect, 0 chance). Everything the namer sees or is told comes from the **fit** deals.

1. **The loop (`test`).** Three rounds from the sealed first names. Each round is a fresh call (`claude-opus-5-6`, no tools or memory, five units, all kinds shuffled). It gets
   the first study's rows, every earlier attempt with its share said, caught and right and its score, and for the latest attempt 6 hits, 12 misses and 12 false alarms.
   It answers with a name of at most 35 words and the same name as a predicate. It is told to change the idea rather than add exceptions.
2. **More rows (`more`).** The same three rounds and rule language, with 30 fresh rows a round from the same bands. No score and no errors. This separates testing from more evidence and more tries.
3. **What is kept.** The loop keeps its best attempt by fit score, round 0 included. Both the last name and the best by fit score are graded for each arm, so that like meets like.
4. **The blind writer.** The sentences of round 0 and of both arms (kept and last) are shuffled together and given to fresh calls that see nothing else. They write the predicate that is graded,
   ten positions that should drive the unit five near misses, and five as far from the name as it can invent. New: a written position now chooses which pip was trump before renaming, and so which tiles are count.
   Round-0 sentences are written again, so that all sets have the same writer.
5. **The rivals**, chosen on the fit deals: the best word of the list, the best pair, and that pair grown greedily to at most six words by *and* / *or*.

**Main score**: the blind writer's predicate on the unseen deals. Intervals resample the 48 trained units, 10,000 draws; the same with nets resampled first is given beside it.

## Predictions, sealed before any call

- **G (gate).** On the control dials the loop's median is at least 0.75, and swapped names average within ±0.05. If not, the rest is reported but not read.
- **L1 (the loop helps).** Kept name minus round 0, same writer, mean over the 48 trained units: at least +0.05, interval clear of zero.
- **L2 (the bar).** The kept name beats the best pair on more than 24 of 48 (round 0, in the first study: 18), with a mean gain over the pair whose interval is clear of zero.
- **L3 (testing, not only more rows).** Loop last minus `more` last: interval clear of zero. Kept minus kept is given beside it.
- **L4 (the narrow nets).** On the 24 narrow units the kept name averages at least 0.50 (0.43 in the first study).
- **L5 (the sentence carries it).** The loop's own predicate beats the blind writer's reading of its sentence by at most 0.10 on average.
- **L6 (no overfitting).** The loop's own predicates score at most 0.02 less on unseen deals than on fit deals, on average.
- **L7 (count layouts).** Drive positions are strong at least 0.60 of the time on trained units, kept names (0.50 before, near misses 0.06). Two things change at once here, name and layout; round 0 rewritten splits them.
- **F (the names have an outside).** Far positions are strong at most 0.15 of the time on trained units and never on the controls.
- No prediction on the six-word search or the untrained units. Our guess is that the search ties the loop.

**Already seen**: the first study's scores for round 0 and the pair on these same unseen deals, unit by unit; and here the six-word search on the control dials only. The unseen deals are not fresh to us, but no namer
has seen them or a number computed from them.

## Results

Run 2026-12-27 as sealed. Every predicate and position was legal after repair. Means over units, blind writer's predicate, unseen deals:

| | units | best word | best pair | search to six words | round 0 | **loop, kept** | more rows, kept | loop, last | more, last |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control dials, our rules | 8 | 0.56 | 0.71 | 0.79 | 0.79 | 0.83 | 0.86 | 0.81 | 0.85 |
| trained, 24 neurons | 24 | 0.39 | 0.49 | 0.57 | 0.44 | **0.59** | 0.54 | 0.58 | 0.53 |
| trained, 192 neurons | 24 | 0.40 | 0.52 | 0.61 | 0.53 | **0.64** | 0.62 | 0.63 | 0.60 |
| untrained, 24 neurons | 12 | 0.22 | 0.27 | 0.31 | 0.19 | 0.27 | 0.25 | 0.26 | 0.25 |
| untrained, 192 neurons | 12 | 0.26 | 0.32 | 0.37 | 0.25 | 0.32 | 0.32 | 0.31 | 0.29 |

| prediction | result (48 trained units) |
|---|---|
| G control median ≥ 0.75, swapped within ±0.05 | **held**: 0.86, −0.004 |
| L1 the loop adds ≥ 0.05 to round 0 | **held**: +0.137 [+0.104, +0.173]; nets resampled [+0.105, +0.173] |
| L2 beats the best pair on more than 24 of 48 | **held**: 38 (round 0 rewritten: 17); mean +0.112 [+0.081, +0.145]; nets [+0.068, +0.165] |
| L3 testing beats more rows, last against last | **held**, small: +0.036 [+0.012, +0.062]; nets [+0.007, +0.067]; kept against kept +0.043 [+0.019, +0.069] |
| L4 narrow units average ≥ 0.50 | **held**: 0.59 |
| L5 the sentence loses ≤ 0.10 against the loop's own predicate | **held**: 0.003 |
| L6 fit minus unseen ≤ 0.02 | **held**: 0.000 |
| L7 drive positions strong ≥ 0.60 | **held**: 0.77, but round 0 rewritten gets 0.73, so it is the count layouts, not the names |
| F far positions strong ≤ 0.15, none on controls | **held**: 0 of 240, 0 of 40 |

## Reading it

- **A name from 46 rows undersold these units.** With three revisions a sentence of 35 words, passed to someone who sees nothing else, predicts a trained unit better than any pair of our words on 38 of 48.
- **Most of the gain does not need the test.** The arm that only saw more rows, and tried again, gained +0.087 [+0.060, +0.115] over round 0. Seeing its own errors added about 0.04 on top; on the wide net
  alone that part is not clear of zero (+0.029 [−0.006, +0.066]). Rows and second tries come first, errors second.
- **It had not levelled off.** The loop's own predicates score 0.49, 0.57, 0.59 and 0.61 over rounds 0 to 3, and 19 of 48 kept the third. The numbers are floors for this reader, not ceilings. Eight rounds reach 0.64 and are still climbing slowly ([[lem-names-ceiling-2026-12-28]]).
- **Against the longer search it is close to a tie**: +0.029 [+0.003, +0.056] over units, [−0.008, +0.070] over nets.
- **The missing idea was often which tiles are count.** The rows hide which pip was trump, but the count tiles give it away, and the units use that. The loop's kept predicates ask it on 22 units, round 0 on 13. In the ten
  where it came in, the gain averaged 0.23; elsewhere 0.11 (post hoc).

| unit | round 0 | kept |
|---|---|---|
| 24 neurons, seed 2, L1 7 | 0.44: an opponent is winning a trick that holds count, or left led the 6-6 | **0.83**: the 6-5 is a ten, I play third or last, and an opponent is winning at least five points, or won with the 6-6 |
| 192 neurons, seed 1, L2 60 | 0.24: I follow, hold trumps and no fours, and can ruff, or an opponent's 6-6 is winning | **0.68**: the 4-4 is a ten and still out, I hold no four but a trump, and I follow a lead that is not a four |
| 24 neurons, seed 0, L2 0 | 0.44: an opponent is winning with an off tile, usually a double he led | **0.76**: an off suit was led, the 4-4 is *not* a ten, and left is winning, or right is with a double |

- **Some gains are patches, not ideas.** The kept names carry more terms (median 10 against 6), and 21 of 48 name two or more patterns, against 10. One narrow unit (seed 2, L1 0) went from "partner is winning with a tile that is practically unbeatable"
  to "partner is winning, except when right played 1-0, 5-0 or 5-1": 0.60 to 0.70, and less of an idea. A list like that is a lead to follow in the unit's inputs, not a finding about its jobs.
- **It weakens the last study's width result.** There, sentences gained more over our words on the wide net than on the narrow one (W1, +0.100 [+0.024, +0.179]). With revised names that gap is +0.043 [−0.041, +0.126], and
  the gap in the names themselves +0.050 [−0.054, +0.152] (post hoc). The gap about halves and is open; the
  extra gain on the narrow net (0.156 against 0.119) is itself within the noise. "Narrow units are harder to put into words" should not be leaned on.
- **Training still shows.** Revised names on trained units score 0.33 (24 neurons) and 0.32 (192) above the untrained twins'. The untrained units gained too (+0.076), so read any single score beside them.
- No reader ever answered that it saw no pattern, untrained units included. That option is not a working alarm.
- One control got worse: "doubles in hand, early" ended at 0.48 (0.78 is possible) while the other arm found the right cut, 0.78.

**Evidence.** Prompts, answers, scripts and grades are in the team store as `lem-names-loop-2026-12-27.tar.gz` (sha256 96c13fc6bbbb5796…). The Hub upload (`lem/names-loop-2026-12-27/`) is waiting on a login.

## What this can and cannot show

- A higher score means that a sentence predicts better *when* a unit is strong. It does not show that the sentence is the right idea: "cats and cars" could score well on the V neuron. We read the names whose
  score moves most, before and after, and say whether the idea changed or only the exceptions.
- The score is a pointer, not the verdict; the essay distrusts any single one. A reader may answer that it sees no pattern (`jobs` 0), and that is counted.
- Only the positive pole is named. The most negative rows are shown, to say what shuts a unit off, but not graded.
- It says nothing about why a unit's things are together, which is the essay's claim. A unit whose name stays poor is a bad reading before it is a bad unit.
- The loop can only say what the predicate language can.
- The control dials were recut in the first study after a look at their own keys, so the gate checks the namer, not a fresh test. A written position counts as strong on a dial at half the rule's height, before clutter.
- These nets, these inputs (one position, uniform beliefs, no history), one namer model. What we learned from this model, not all of 42, yet.

## Review before sealing

A fresh-context Opus subagent read the essay, then this page, the briefs and the scripts. Taken: L3 had compared a selected name with an unselected one; far positions; the option to report no pattern (the brief
had asked for "the one pattern"); the most negative rows; repeated rows in the "fresh" samples; the word limit; the note on the dials. The ruler is `lem/probe/names.py` at e2d3a124 (22d3e417 when sealed, before a rebase; the file is the same).

## Links

[[clean-neurons-42]] · [[lem-names-by-width-2026-12-27]] · [[lem-names-that-can-lose-2026-12-27]] · [[neurons-basis-for-lem]] · [[lem-the-teacher]]
