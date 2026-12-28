---
title: "Eight rounds of revising names, and still climbing (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

The next step of [[lem-names-loop-2026-12-27]]. There a reader saw where its name failed and revised it three times. Its names were still getting better when we stopped, so they were a floor for the reader, not a ceiling.

## The question

**How good do the names get if the reader keeps going, and when it stops gaining, what stopped it?** Perhaps later rounds are only
more tries, not more thought. Perhaps the names only get longer. Perhaps the reader stops short of rules that can be said, which is a limit of the reader and not of the units.

This is the ceiling of *naming from rows*, by one score. The essay distrusts any single score, and its method also looks at a unit's inputs, its readers, what steering does and how it grew. Our reader sees none of that.

## The instrument

**Units.** The same 80 as before (24 trained units from each width, 12 untrained from each, eight control dials), the same split of deals, the same cut for *strong*, the same score: MCC reweighted so that every unit is strong 5% of
the time. New: **twelve planted units**. Each is a ReLU over a weighted sum of four to six votes from our language ("partner winning" 3, "last" 1, "trumps led" −2, ...), with the same clutter as the dials. Their true rule can be
said, and scores 0.71 to 0.95, below 1 because of the clutter. We also wrote each rule in at most 35 words and send those sentences through the same blind writer (one of the twelve, unit 81, leaves out rare cases). The weights were written by hand to look like play, before any call.

1. **`chain`.** The 80 old units go on from their sealed third round to round 8; the planted ones run rounds 1 to 8 from a first name made the old way. Same brief, same model (`claude-opus-5-6`, fresh calls, no tools or
   memory), the reader sees every earlier attempt with its score, and 6 hits, 12 misses and 12 false alarms of the newest.
2. **`again`.** Five tries from round 3 that never see each other: each gets what round 4 got, with new rows. Trained units only. Round 4 is the first of them, so chain and `again` have had the same number of calls. This is the test of
   thinking on against trying again.
   **`retry`.** The same from the *first* name, eight tries (round 1 is the first). Trained, control and planted units. It cannot tell a gain after round 3 from the known gain before it, and is only described.
3. All arms and all kinds are mixed in every wave of calls, five a call, never the same unit twice in one, under labels that say nothing.
4. **What is kept** after round k is the best name so far by fit score (round 0 included). A blind writer that sees only the sentence turns each into the predicate we grade. All sentences of all rounds are shuffled together, rounds 0 to 3 written again, and no call sees two names of
   one unit. Forty round-8 sentences are written twice, to size the writer's own noise.
5. **The search.** The best pair of our word list grown a word at a time to 20 words, chosen on the fit deals. It is read at the same number of terms as the name it is compared with. Its words are not the namer's words (it has more
   concepts and every input bit, but no sums), so a tie is not agreement.

**Main curve**: S(k), the mean blind-written score of the kept name after round k, over the 48 trained units, on deals no namer has seen. **It levels off at the first round k from 3 on whose next two rounds each add less than 0.005.** The run
always goes to round 8, whatever the curve does, and nothing is stopped by a look at the unseen deals. Intervals resample units (10,000 draws); the same with nets first is beside it. The reader's own predicate gives a second curve, reported beside the first.

## Predictions, sealed before any call of the loop

- **G (gate).** On the twelve planted units the kept name at round 8 reaches at least 0.80 of the true rule's score on average (a plain search for six words averages about 0.85), and swapped names average within ±0.05. If not, the curve is a
  fact about this reader and says nothing about the units. The control dials stood at 1.02 of our rules already at round 3 and are only reported.
- **C1 (there is more to gain).** S(8) − S(3) is at least +0.015, interval clear of zero.
- **C2 (and then it stops).** S levels off by the rule, at round 4, 5 or 6. The rule is near the noise of one step (0.004 to 0.005): in the reviewer's simulation a steady +0.004 a round passes it at 4 to 6 in 38% of runs. So we give the round over 4,000
  resamples of the units, and say "stopped" only if the upper end of S(8) − S(6) is below 0.01. Otherwise it is not resolved.
- **C3 (thinking on beats trying again).** Chain at round 8 minus `again`, kept names, blind written: interval clear of zero.
- **C4 (longer, and no better than a search).** The median kept name has at least 12 terms at round 8 (10 at round 3), and from round 3 to 8 it gains no more than the search gains over the same added words (interval of the difference not above zero).
  Longer is not patched: a wider unit needs a longer name. For that, a fresh reader who does not know which is which gets the round-3 and round-8 names of every trained unit whose name changed, in random order, and says whether the idea is the same, sharpened, patched with exceptions, or another.
- **C5 (the reader stops short).** On the planted units the kept name at round 8 scores below the true rule written as a sentence and passed through the same writer, interval clear of zero. If it holds, the limit is this reader with this brief, not the 35 words or the writer. (The brief does not say that
  yes/no terms may be added up, though the checker allows it.)
- **C6 (untrained units gain too).** From round 3 to 8 they gain by an interval clear of zero, and at least half as much as trained units.
- **C7 (35 words are enough).** The reader's own predicate beats the blind writer's by at most 0.02 at round 8.

**Already seen.** Rounds 0 to 3 of the old units on these unseen deals, unit by unit; the search on the old units at every length (rehearsal); the planted units' ceilings. The planted units' first names were made before the seal and not scored.
Nothing of rounds 4 to 8, of the retries or of the blind writing exists yet.

## Results

Run 2026-12-28 as sealed; no name or position was still broken after repair. Means on unseen deals, the kept name:

| after round | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **48 trained units, blind writer** | 0.472 | 0.586 | 0.605 | 0.620 | 0.626 | 0.628 | 0.627 | 0.637 | **0.641** |
| the same, the reader's own predicate | 0.486 | 0.589 | 0.605 | 0.621 | 0.630 | 0.636 | 0.642 | 0.649 | 0.653 |
| best of as many separate tries from round 0, own predicate | 0.486 | 0.589 | 0.613 | 0.619 | 0.623 | 0.628 | 0.630 | 0.633 | 0.639 |
| best of as many separate tries from round 3, own predicate | | | | 0.621 | 0.630 | 0.638 | 0.643 | 0.647 | 0.648 |
| terms in the name, median | 6 | 8 | 9 | 10 | 11 | 12 | 13 | 13 | 14 |
| search with as many words | 0.586 | 0.597 | 0.602 | 0.603 | 0.604 | 0.605 | 0.607 | 0.609 | 0.609 |
| AUC | 0.873 | 0.936 | 0.945 | 0.948 | 0.950 | 0.948 | 0.949 | 0.952 | 0.952 |
| coverage | 0.418 | 0.447 | 0.432 | 0.429 | 0.426 | 0.416 | 0.409 | 0.406 | 0.408 |
| 24 neurons, blind | 0.421 | 0.562 | 0.583 | 0.595 | 0.597 | 0.597 | 0.594 | 0.604 | 0.609 |
| 192 neurons, blind | 0.524 | 0.610 | 0.626 | 0.645 | 0.655 | 0.659 | 0.660 | 0.669 | 0.672 |
| 24 untrained units, blind | 0.215 | 0.256 | 0.282 | 0.295 | 0.299 | 0.305 | 0.314 | 0.318 | 0.328 |
| 12 planted units, blind | 0.549 | 0.675 | 0.751 | 0.772 | 0.785 | 0.787 | 0.793 | 0.800 | 0.802 |

| prediction | result |
|---|---|
| G planted units reach ≥ 0.80 of the true rule's score, swapped within ±0.05 | **held**: 0.98 (a plain search 0.85), +0.007 |
| C1 rounds 4 to 8 add ≥ 0.015 | **held**: +0.021 [+0.004, +0.036]; nets resampled [+0.002, +0.038] |
| C2 levels off at 4, 5 or 6, "stopped" only if the last two rounds add < 0.01 at most | **not resolved**: the rule fires at round 4, then rounds 7 and 8 add +0.014 [+0.006, +0.024]. Over resamples it fires at 3 in 15%, at 4 in 45%, never in 37% |
| C3 thinking on beats trying again | **failed**: −0.004 [−0.021, +0.010] |
| C4 longer, and no better than a search | **held as registered**: 14 terms; gain over the search's gain +0.014 [−0.004, +0.030]. But see below: one misread sentence hides a real lead |
| C5 the reader stops short of a rule that can be said | **failed**: +0.061 [−0.038, +0.184] against the true rule as a sentence |
| C6 untrained units gain too, at least half as much | **held**: +0.033 [+0.022, +0.045], against +0.021 |
| C7 the sentence loses ≤ 0.02 | **held**: 0.012 (0.003 after three rounds in the first study) |

## Reading it

What follows was worked out after the results, much of it by the second reader (below). "Own" is the reader's own predicate, before a sentence is written and read.

- **Still climbing at round 8, by about 0.006 a round.** By own predicate every step from round 3 on is clear of zero, the total is +0.031 [+0.022, +0.042], and the levelling rule never fires. The blind curve fired it at round 4 because of one unit: at round 5 the writer misread one new sentence (unit 3, 0.75 to 0.45), which alone
  costs the mean 0.006. Without that unit the blind gain is +0.027 [+0.016, +0.038]. The rule we sealed would have stopped too early. The first round still did most of the work: +0.11, against +0.02 for the last five.
- **Thinking on makes each new name a little better; keeping the best of five separate tries does about as well.** A single new name from rounds 5 to 8 of the chain beats a single separate try from round 3 by +0.014 [+0.005, +0.025] (own). Kept names tie: +0.004 [−0.002, +0.011] own. The separate tries can run at once and end shorter (12.5 terms against 14).
  Eight tries from the *first* name end at 9 terms and level when read blind, but trail the chain by own predicate (0.013 [0.001, 0.025]).
- **No unit's main idea changed after round 3.** 38 of 48 names changed. A blind reader, not told which was which, called 21 changes "exceptions added", 15 "the same idea, sharper", one the same, one split, and none another idea. The added conditions are not empty: by own predicate they gain 0.024 [0.014, 0.036] more
  than the same number of words added to the search. The names do get narrower: coverage falls by 0.021 [0.004, 0.040].
- **The gain is no evidence of training.** Untrained units gain as much (+0.031 own, the same as trained). Training's lead over the twins stayed near 0.32 from round 3. Compare scores only at the same number of rounds.
- **Where the truth can be said in our words, the reader mostly finds it.** On the planted units it went from 0.67 of the true rule's score to 0.98 (0.96 if a name that beats the rule counts as 1), and beat the search by 0.11 [0.06, 0.16]. C5 failed partly for a bad reason: two of our twelve sentences (units 85 and 91) were misread, or badly written by us.
  Against the rules themselves the names stand at −0.018 [−0.062, +0.024]. So the trained units (0.64) are harder for this reader than our planted sums (0.80, of a possible 0.82). The planted ones were written in the reader's own vocabulary, and nobody knows the ceiling of a trained unit.
- **Dense sentences are now and then misread.** All names are about 34 words long from the start; only the number of conditions grew. Of 40 sentences written twice, 36 scored the same and two moved by about 0.2. So read a unit's blind score beside its own predicate's before calling a name worse.

| unit | round 3 | round 8 | the blind reader said |
|---|---|---|---|
| 24 neurons, seed 0, L2 4 | 0.39: partner is winning; or right led an off suit and it is trick 4 or later or slack is low | 0.49: partner is winning, and I am last or he led a double or an unbeatable tile; or right led an off tile that is not a double, or slack is very low | sharper |
| 192 neurons, seed 1, L2 28 | 0.70: partner is winning where the 6-6 and 5-4 are the tens, usually with me last | 0.75: the same, and I am last, or he led an off suit by trick 5 | sharper |
| 24 neurons, seed 0, L1 6 | 0.59: a 6-6 on the trick, or left led a four, partner is out of fours and the 6-6 is a ten | 0.76: the same, but only where the 6-5 is not a ten; and also the 6-5 on a trump trick left led | exceptions |

**What we do from here.** Three rounds, then five separate tries at once from the third name, best by fit score (0.645 blind, 0.648 own). More tries still pay a little: the best of all 17 names a unit got reaches 0.665 (own). But eight rounds never turned up a new idea for a unit that the third round had missed. We would next try other evidence,
such as a unit's inputs and what reads it. That is a guess; we have not tested it.

**Evidence.** Prompts, answers, scripts and grades are in the team store as `lem-names-ceiling-2026-12-28.tar.gz` (sha256 31d5f749b9875828…). The Hub upload (`lem/names-ceiling-2026-12-28/`) is waiting on a login.

## What this can and cannot show

- A level curve is this reader's ceiling with this brief, this language, 35 words and 30 rows a round. A longer name, other rows or another reader may go on.
- Two dry rounds can be chance; the rule reads a point estimate. We give the interval of every step. Keeping the best of more tries can only raise the fit score, so a small rise is expected from luck alone: `again` measures that.
- A planted unit is a sum of ideas we can say. Reaching its ceiling does not show that a trained unit has such a rule; missing it does show that the reader can stop short of one.
- Better prediction is not a better idea. We read the names that move most after round 3 and say whether the idea changed or only the exceptions.
- These nets, these inputs (one position, uniform beliefs, no history), one namer model. What we learned from this model, not all of 42, yet.

## Review before sealing

A fresh-context Opus subagent read the essay, the page before this one, this page and the code. Taken: the `again` arm (we had only `retry`, which could have held on the old rounds alone); the gate on planted units only; the true rules as sentences; C6 and C4 as they now stand (C6 could have held with no
untrained gain, and more words were being called patches); the resampled round for C2 and the bar for "stopped"; the wave mixing; names of one unit kept apart; the double writing; the scope in the first paragraph.

## Review after the results

A second fresh-context Opus subagent read the essay, the sealed plan, the outputs and our draft. It overturned four of our readings: "more tries, not more thought" (each chained name is a little better); "the added words beat no search" (one misread sentence hid it); "long sentences break" (they are no longer than before, only denser); and a recipe that
took the weaker arm. It also found the steadier curve in the reader's own predicates. We checked its numbers.

## Links

[[lem-names-loop-2026-12-27]] · [[lem-names-by-width-2026-12-27]] · [[lem-following-only-2026-12-28]] · [[clean-neurons-42]] · [[neurons-basis-for-lem]]
