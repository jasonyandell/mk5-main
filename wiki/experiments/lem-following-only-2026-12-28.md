---
title: "Neurons that work only when I follow: one good name each, and do they turn up again? (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: active
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-lead-bit-2026-12-28]].

## The plan, sealed before the fresh nets were read

**Where we were.** Small nets that both lead and follow grow first-layer neurons that work only when I follow: a single input, the bit that says *I lead*, shuts them otherwise. That was found after the results, 118 units in 63 of 80 nets. The page guessed: "they have one job by construction, so one good name each should do." It could not say, since its namer never saw the open trick, which these units read most. Here the namer sees it. We ask two things: does one good name describe each unit, and do the same units turn up in other nets?

**Nets.** As before: two ReLU layers of 16 and 8, 346 input bits, one head for leading and one for following, target Walt's soft choice. *Old*: seeds 100 to 139 and 200 to 239; everything was built and rehearsed on these. *Fresh*: seeds 300 to 339. Of the fresh nets we have seen the training loss and nothing else.

**Units, all in layer 1.**
- **following-only**: on in 5% of following rows or more, and less than a tenth as often in leading rows;
- **both jobs**: on in 5% of following rows, on at least half as often in leading rows, *and strong there at least half as often* (strong: half its near-maximum when following). One is matched to each following-only unit by how often it is strong when following, none twice;
- **untrained**: units of the same nets at step 0, matched the same way.

**Rows.** Following rows with a choice of tiles, from deals no net trained on. All groups are read on following rows alone, so the both-jobs units are judged on their following half.

### Part 1: names
Every following-only unit (at most 80), its partner, 12 untrained units, and 16 dials we planted in the same inputs with noise from every input: 8 with **one idea** (five from `lem.probe.names`, three more about the trick) and 8 with **two ideas** (the larger of two of them). They are shuffled together; the namer (`claude-opus-5-6`, no tools) is not told that there are groups. It sees rows with the open trick, and the trick words are back in its language. New: it is told which pip was trump before the tiles were renamed, which settles where the count is, because the old units lean on it. It revises twice on its own errors; the best of three on its deals is kept.
A unit that is strong more often gets a lower score (correlation -0.7 on the old nets, whatever the reason), and the dials are strong less often. So comparisons with dials are also given with the strong share held.
**Score**: on unseen deals, MCC of the name's predicate with *strong* (half the near-maximum) at a fixed 5% strong share: 1 perfect, 0 chance. Beside it, the best pair of words from our own list (70 concepts, tiles in hand and on the trick), chosen on the namer's deals, and that pair grown to four words, each joined by *and* or *or*.
"A good name" here is a score of 0.5 or more. That bar is ours; no untrained unit reached it in the rehearsal and every dial did.

- **G (gate).** One-idea dials average 0.7 or more, and the namer reports one pattern for at least 6 of those 8 and two for at least 5 of the 8 two-idea dials. If the second half fails, its counts of patterns are not read.
- **N1, primary.** The last page's guess, "one good name each should do": more than half the following-only units get a good name, the interval's lower end above 0.5. (Rehearsal 0.68 [0.53, 0.81]; both-jobs units 0.57, untrained 0.)
- **N2.** They are named about as well as both-jobs units: the difference in score lies within 0.15 of 0, interval and all. (Rehearsal +0.04 [-0.03, 0.10].)
- **N3.** They are named worse than one-idea dials, interval below 0, raw and with the strong share held. (Rehearsal -0.28 [-0.39, -0.19]; held -0.16 [-0.26, -0.05].)
- **N4.** The name beats the best four words of our list on following-only units, interval above 0. (Rehearsal +0.03 [0.01, 0.06]; the best pair +0.12.)

### Part 2: do the same units turn up again?
For each unit, its **best match** in every other net of the batch: the highest correlation, over 12,000 following rows, with any of that net's 16 first-layer units. A match of 0.7 is a **twin**. Whole nets are resampled for intervals, on both sides.
**Chance**, two ways. *Tiles only*: the same unit with the six off-suit pips shuffled in all its tile weights, its bias moved so that it fires as often. It keeps its reading of place, of who is winning, of trumps and of the seven count layouts. So this asks whether these *tiles* recur. *Tiles and layouts*: the same, with its pushes for the seven layouts dealt out again as well. That is easier to beat, partly because fours and fives are trump in 71% of rows, so that a common layout is often swapped for a rare one. Renaming also breaks the order of pips. Ten renamings a unit. Untrained nets are the floor.

- **R1.** Best match less the *tiles only* units' is above 0 for following-only units. (Old +0.020 [0.017, 0.024]: 0.49 against 0.47; against tiles and layouts +0.08; untrained nets 0.20.)
- **R2.** Following-only units recur about as much as both-jobs units: the difference in best match lies within 0.08 of 0, interval and all. (Old +0.02 [-0.01, 0.05].)
- **R3.** The gate recurs less than the detector: of the twins of following-only units, the share that are following-only in their own net has an interval wholly below 0.5. (Old 0.15 [0.09, 0.22]; of the twins of both-jobs units 0.06; of all units 0.09. So 0.5 is a weak bar.) Twins are matched on following rows only.
- **R4.** Families carry over. Average linkage at a correlation of 0.5 puts the 119 old units (one row sample finds 118, another 119) in 40 families; six are found in five or more of the 80 old nets. We carry the middle unit of each, whole, to the fresh nets. Together the six have more twins than 95 of 99 joint renamings, under both kinds of renaming. (Old, partly by selection: twins in 0.31 of nets, against 0.26 tiles only and 0.14 both.) Each family is also given its own p, with no prediction.
- **R5.** Twins do the same work: a unit's votes for the 28 tiles when following, through layer 2 taken as if on, are more like its twin's than like those of the twin's 15 neighbours, interval above 0. The votes play no part in choosing twins. (Old +0.33 [0.25, 0.41].)

**No prediction**: how a name does when lent to the unit's twins in other nets (old 0.44, own 0.56, a random unit 0.02); which words the names use; how many patterns the namer reports in each group; the families of the fresh nets.

### What each outcome says
- N1 holds: the last page's guess stands for most of these units, at our bar. If N2 holds too, it is not because they have one job: the following half of other units is as easy to say. (We do not name the both-jobs units' leading half, so what a second job costs is not measured here.)
- N1 fails: the guess is not shown, or, if the interval is below 0.5, withdrawn.
- N3 holds: a sentence leaves out part of what the units weigh. A layer-1 unit is a weighted sum of many tiles, so what is left out may be degree and not a second idea.
- R1 and R4 hold: nets trained apart come to some of the same units, tiles and all. The data and the teacher are shared, so this says what the problem asks of a small net, not that the units are the only way to do it. If only the tiles-and-layouts control is beaten, what recurs is a reading of the count layout.
- R3 holds: units alike when following often differ in the gate.
- None of this tests packing. Names and twins say a unit is legible and repeatable; how it grew is a different study.

**Scope.** Small plain ReLU nets with no residuals or normalization, one position at a time, uniform beliefs, tiles named relative to trump, one teacher (Walt), one namer.

### Review before sealing
A fresh Opus reader read the essay, the last page, this plan and the code, and ran checks on the old nets. It found that most of our first both-jobs units were strong only when following (redrawn, and named again); that our primary was a null result with no margin, and did not test the guess it named (now N1); that the score falls as a unit is strong more often; that our one control for chance mostly tested the count layouts (now two); that some families match by chance; and that the bar in R3 is weak (now said). The four-word rival and the votes are its ideas. It has not seen this version. One change came after the second rehearsal: every following-only unit is named, not 40.

**Sealed files** (sha256, first 16): `base.py` a9bf5d0df7269859 · `common.py` 9e6e3258de7e7581 · `grow.py` 6e3d17a670f96c9b · `seat.py` 229810d4bce5d0a1 · `train.py` 879f823a873c6b6c · `recur.py` 9c2f41ce28eb5376 · `carry.py` f9cf3a7c020c7aa5 · `prep.py` 078020aae27f4abf · `name.py` 1555270aff39a0d2 · `name_brief.md` ad9e7531ff691020 · `grade.py` c117fd5a6a8f2495 · `families_old.json` 1005c7f4de26ae57
