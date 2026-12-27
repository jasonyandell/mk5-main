---
title: "Names that can lose: a ruler that passes on a net we wrote, then the blind reader's names (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Issue #260, items 1 and 2, with Jason's first inbox point (2026-12-25) put in front of them: **fix the
ruler first.** The readability audit scored a net made only of known rules (0.360) no better than random
conjunctions (0.378), and called an unrelated OR clean ([[lem-hand-written-field-net-2026-11-02]]). A
ruler that cannot pass on the answer key should not grade a trained net. So the same blind writer, in the
same calls, is graded on the hand-written net and on the shipped one.

## The question

[[lem-blind-read-2026-11-03]] gave every unit of the shipped 128 × 64 net a name, from weights and the
reader's own simulator. Eight of 14 predictions held, on five circuits **the reader picked**. Do the names
hold on units nobody picked? A name holds if somebody who sees only the name can say where the unit fires.

## The instrument (`lem/probe/names.py`)

A blind writer sees a name and nothing else: no net, no weights, no rows, no word on where it came from.
For each it writes
- five positions that should **drive** the unit, five **near** misses, five **far** ones. Each is compiled
  to the net's own input row; what 42 forbids is refused;
- a **predicate**: the name as a true/false expression over the viewer's information, read on all 434,535
  held-out rows (the audit's sample).

The writer is `claude-opus-5-6` through `claude -p` with no tools, settings or memory, nine calls of seven
or eight names, hand and trained names shuffled together. One repair round returns only the rule checker's complaint.

**Units (45).**
- **Hand (20):** drawn by seed from the 202 units of the 150 × 124 hand net that fire on 0.1% to 99.9% of
  the sixes-trump rows. Their names are the rules, put by this session in the reader's short register, so that style does not give the net away. Each has a key predicate
  that reproduces the unit on every held-out row, no exceptions, so the predicate
  language can say every rule. The key is never shown to the writer and never graded: the writer's own predicate is. (The key caught an error in our own table: `partner-led-top` units also fire when
  partner *followed* with the tile.)
- **Circuit (5):** L1 53, 57, 60, 39 and L2 54, the reader's own picks.
- **Drawn (20):** drawn by seed from the other 149 units the reader named. The 192 also hold 38 it called
  "unclear" or dead, which have no name to test. The names go to the writer in the reader's words.
- **The other pole:** the reader's `−` name for the 25 trained units, where it gave one (24), as a predicate only, read on −z.

**Statistics, per unit.**
- *Strong rate:* the share of written positions with activation (after ReLU) at least 0.3 of the unit's
  largest on the held-out rows, the essay's bar. Beside it: the share of real rows that clear the bar, and
  of the other names' drive positions that do. The latter is chance.
- *AUC* of the pre-activation by the predicate: how often a row where the name holds outranks one where it
  does not. Deal bootstrap, 200 draws. Chance is the mean AUC of the other names' predicates on the same unit.
- *Rank* of the unit's own name among all names of its net by AUC (1 of 20, 1 of 25).
- *Coverage:* the share of the unit's whole activation that falls where the predicate is true, beside the
  share of rows where it is true.
- *Blind maximum:* the best drive position's activation over the held-out maximum.
- *Refusals:* a drive position still illegal after repair counts as not strong; near and far ones are dropped. All are counted.
- *Untrained floor (trained net):* the predicate's best AUC over all units of the same layer in three
  untrained twins, a search of 384 (192) units against our one.

**A name holds** if AUC ≥ 0.75 and its drive positions are strong more often than its near misses.

**What each column can see.** A drive position tests the centre. A near miss tests the edge. Coverage and
AUC test the breadth, which is where a second job would show. Known before sealing: on the hand net's unrelated-OR decoy
("partner holds the trick, or fives are trump") with the name "partner holds the trick", the old top-1%
reading is 1.000 and coverage is 0.506. The name leaves half the unit unexplained, and this column says so.

## Predictions, sealed before any name is written or scored

**The ruler (hand net).** The gate: R1 and R2 must both hold, or the trained names are reported but not graded.
- R1. Median AUC ≥ 0.95, and at least 16 of 20 names hold.
- R2. Drive positions are strong ≥ 0.80, near misses ≤ 0.20; swapped names' mean AUC between 0.35 and 0.65.

**The shipped net.**
- T1. The five circuits: at least 4 hold.
- T2. The drawn 20: between 9 and 15 hold. Median AUC ≥ 0.75.
- T3. The circuits' median AUC is above the drawn names' (the reader picked its best).
- T4. Far positions are strong ≤ 0.15 of the time over all 25.
- T5. The blind maximum beats the held-out maximum on at most 5 of 25 units. These inputs are bits, and
  434,535 rows already hold most of their combinations.
- T7. The `−` names: median AUC ≥ 0.75. No bar on the pair.
- T6. Coverage is the weak column: the median drawn name leaves at least a third of the activation outside it.

**Already seen.** r(z, lead) for L1 53 (−0.92) and L1 57 (+0.89), r(L1 60, trumps gone) 0.866, and L1 39's on
rates (0.996 and 0.277) make those four AUCs close to settled; T1 is mostly confirmatory on AUC and open on
positions. For the drawn units the audit's `poles.md` and the reader's own correlations (in its simulator)
exist; neither was opened while choosing the bars, but `neurons.csv` was, for the names, and its top
correlations are in the same rows.

## Results

Run 2026-12-27 as sealed. All 675 written positions were legal 42 after one repair round (one call of nine needed it), and every predicate parsed.

| | units | names that hold | median AUC | swapped names | drive strong | near | far | other names' drives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hand net, true names | 20 | **19** | 0.997 | 0.51 | 0.95 | 0.06 | 0.00 | 0.13 |
| shipped, the reader's five circuits | 5 | **4** | 0.953 | 0.51 | 0.56 | 0.12 | 0.00 | 0.16 |
| shipped, drawn by seed | 20 | **8** | 0.795 | 0.52 | 0.22 | 0.09 | 0.05 | 0.10 |
| shipped, `−` names (predicate only) | 24 | — | 0.863 | 0.52 | | | | |

**The ruler passes** (R1, R2 held), where the old clean share could not tell this net from random conjunctions. Two things it said about our own net:
- The one name that failed, "opponent winning, 4s led, the 4-0 would take it", belongs to **a rule that never matters**. No other four is lower than
  the 4-0, so the unit fires only when an opponent led the 4-0 itself. Nobody could write a position for it from the name, and nobody should.
- Coverage caught the loose names. Six of the "would take it" and "cannot be beaten" names cover only 0.05 to 0.10 of their unit, because the
  writer read "I hold the tile" into them and the unit does not ask that. Their AUC still reads 0.89 to 0.995. **AUC forgives a name that is
  too narrow; coverage does not.** Read both.

**The reader's names do not carry over to units it did not pick.** 8 of 20 hold [Wilson 0.22, 0.61], against 4 of its own 5.

| prediction | result |
|---|---|
| R1 median AUC ≥ 0.95, 16 of 20 hold | **held** (0.997; 19) |
| R2 drive ≥ 0.80, near ≤ 0.20, swapped 0.35–0.65 | **held** (0.95, 0.06, 0.51) |
| T1 at least 4 of 5 circuits hold | **held** (4; L1 53's near misses fire as hard as its drives, 0.6 each) |
| T2 9 to 15 drawn names hold; median AUC ≥ 0.75 | **missed** on the count (8), held on AUC (0.795) |
| T3 circuits' median AUC above the drawn names' | **held** (0.953 against 0.795) |
| T4 far positions strong ≤ 0.15 | **held** (0.04) |
| T5 blind maximum beats the held-out maximum on ≤ 5 of 25 | **held** (0 of 25; the best reached 0.78) |
| T6 the median drawn name leaves a third of the activation outside it | **held** (coverage 0.615) |
| T7 `−` names' median AUC ≥ 0.75 | **held** (0.863) |

**How the 12 fail.**
- **Five have the edge right and miss the centre** (L1 7 and 123, L2 23, 35 and 58: AUC 0.79 to 0.998, not one strong drive position in 25). "Leading"
  says when L2 35 is open almost perfectly, and does not say what drives it hard.
- **Seven are weak on the edge too** (AUC below 0.75). One is backwards: L2 61, named "leading", has AUC 0.272. The reader had put 0.2 on it.
- 12 of the 20 beat the best of all the untrained units of their layer (384 or 192) for the same predicate; all 5 circuits do.

**Post hoc: what the names leave out** (`posthoc.py`, not registered). Among rows where a name holds, the one extra fact that most separates the strong ones:

| unit | the reader's name | where it is strong |
|---|---|---|
| L1 123 | leading or 2nd | 95% are second seat, 95% with trump led (11% of the name's rows) |
| L1 117 | playing 2nd / leading | 98% second seat (39%) |
| L1 81 | leading or 2nd, holding doubles | 90% second seat (39%) |
| L1 10 | leading (or 2nd) early | 75% hold the 4-4 (24%) |
| L1 7 | I hold trumps while few have been played | 95% not leading (54%), 74% hold the 6-6 (34%) |
| L2 16 | leading → pushes trumps up | 91% hold two trumps or more (32%) |

The reader named these from correlations over all rows, which find where a unit is *open*. Its hardest firing is narrower: L1 123 reads
"right led a trump and I am next". This is the unit papers' lesson again (the pole is not the job), from the other side. These one-fact completions
are leads. Each came from the same rows it describes, so none is a tested name.

## Reading it

- **For the ruler.** Ask a blind writer for a predicate and read AUC, coverage and swapped names together. It recognised true names, refused swapped
  ones, and found two faults in a net we wrote. **Its gap:** the hand units are on or off (only one is a dial), so it proves the edge columns, not the
  centre column, on trained dials.
- **For the names.** The 192 names in `neurons.csv` are leads, not labels. Do not cite one without a check like this. The five circuits stand.
- **For the thesis:** almost nothing. The far positions stayed quiet (0.04 strong), which is what the essay expects, from 125 positions and one
  writer. The names that fail are a gap in the reader's words. No unit here is called mixed.
- **Small numbers.** Five positions a unit is coarse: a unit strong on 0.18 of its name's rows gives no strong drive in five more than a third of the
  time. Read the pooled rates (100 drives: 0.22 against 0.10 for other names' drives), not one unit's.

**Evidence.** Every prompt, answer, script and grade is in the team store as `lem-names-2026-12-27.tar.gz` (sha256 6a97b7d4acc54b1f…). The Hub upload
(`lem/names-2026-12-27/`) is waiting on a login; the rows and nets it reads are already public there.

## What this can and cannot show

- **The far positions are the only cell close to the essay's thesis** (its distant-concept control). The rest asks if names are accurate.
- Coverage is not the essay's test for a second job, which is a blind maximum per bundle of inputs with the others ablated, and
  growth over training. It says how much a name leaves unexplained.
- A layer-2 name also says what the unit "pushes". That is about its output weights and is given to the writer as the reader wrote it.

- It grades names, and the reader who wrote them. It does not test why a unit's things are together, which
  is the essay's question. A unit made of two unrelated jobs, honestly named as both, would pass.
- A name that fails is a bad name, or a bad reading of it by the writer, before it is a bad unit. An unexplained share is
  "not covered by this name", never "mixed".
- The hand units are saturated and exactly named. A trained unit is a dial with a short name. So passing the
  ruler shows the method can recognise a true name and refuse a false one. It does not say what AUC a
  good name of a dial should get.
- The essay trusts predict-the-activation tests "only up to a point": cats-and-cars would score well on the
  V neuron. The near misses are written by somebody who holds the same words as the name.
- Written positions are all sixes trump, the net's own frame. Real rows are all seven pip trumps in that frame.

## Review before sealing

A fresh-context Opus subagent read the essay whole, then this page, the brief and the scripts. Taken: names in one register (the first
draft's hand names spelled out their keys), the `−` pole, refused drive positions as misses, the far set named as the only cell near the thesis,
coverage's limits, the feature width. Not taken: a sealed bar on the decoy, whose numbers are already known; it stays as a stated
control. Two points were mistaken: the key check is a script (`key.py`, 0 rows disagree on all 20) and the draw is seeded (`draw.py`).

**Sealed** with the script hashes in `SEAL.txt` (sha256 95406936bd81…), before the writer's first call.

## Scope

These two nets, these inputs (one position, uniform beliefs, no history), the reader's words. What we
learned from this model, not all of 42, yet.

## Links

[[clean-neurons-42]] · [[lem-blind-read-2026-11-03]] · [[lem-hand-written-field-net-2026-11-02]] · [[lem-decided-gate-2026-12-25]] · [[lem-the-teacher]]
