---
title: "Neurons that work only when I follow: one good name each, and do they turn up again? (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-lead-bit-2026-12-28]].

**The short answer: a bit more than half of them have one good name (0.59, and the interval includes half); other neurons are as easy to name. The same neurons do turn up in other nets. The clearest one is an idea any 42 player knows.**

- **Good names: 0.59 [0.48, 0.71] of 64 units**, and no untrained one. We had sealed "more than half, with the interval clear of it", so our main prediction failed, narrowly.
- **They are no easier to name than other neurons.** Following-only units score 0.55; matched units that also work when leading score 0.54, named on their following rows alone. Naming both jobs at once was not tested here.
- **They recur.** A unit's best match in another net is 0.50 on average, against 0.21 for untrained units, and twins vote more alike than their neighbours do. Most of the match survives renaming the tiles; the tiles themselves add a small, clear part.
- **The gate recurs only weakly.** 17 in 100 twins of a following-only unit are following-only themselves; of all units, 10 are.
- **One idea of play is one neuron, and it does that job** (found afterwards): *I play third, partner led a tile that is not a double, and he is still winning.* Left can still beat him. Some first-layer unit fits that sentence in 15 of the 80 old nets and 17 of the 40 fresh ones, and in no untrained net. There it raises the chance of a trump by 0.17 and lowers the chance of throwing count by 0.08.

The gate passed, and eight of the nine sealed predictions held.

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

## Results
Forty fresh nets, 64 following-only units in 36 of them. Sealed at b9a33f7f, before the fresh nets were read.

### Part 1: names

| | units | name | good names (0.5) | best four words of our list | namer says one pattern |
|---|---|---|---|---|---|
| dials, one idea | 8 | 0.86 | 1.00 | 0.77 | 8 of 8 |
| dials, two ideas | 8 | 0.78 | 1.00 | 0.65 | 2 of 8 |
| **following-only** | 64 | **0.55** [0.51, 0.59] | **0.59** [0.48, 0.71] | 0.49 | 39 of 64 |
| both jobs, following rows | 64 | 0.54 [0.49, 0.58] | 0.52 [0.39, 0.64] | 0.50 | 43 of 64 |
| untrained | 12 | 0.23 [0.19, 0.27] | 0.00 | 0.23 | 7 of 12 |

| sealed | | |
|---|---|---|
| G the dials | 0.86; one pattern in 8 of 8, two in 6 of 8 | passes |
| **N1** share with a good name, lower end above 0.5 | 0.59 [0.48, 0.71] | **fails** |
| N2 following-only less both jobs, within 0.15 | +0.01 [-0.05, 0.08] | holds |
| N3 less one-idea dials | -0.31 [-0.39, -0.22]; strong share held -0.19 [-0.28, -0.09] | holds |
| N4 less the best four words | +0.06 [0.03, 0.09] | holds |

- **The primary failed, narrowly.** The guess "one good name each" is not shown: 38 of 64 units reach our bar, and 26 do not.
- **What a sentence is worth** (after the results): roughly ten to forty of a unit's 346 inputs, by how they are chosen. Its weightiest twenty score 0.52, forty 0.63 and eighty 0.76, and for the median unit it takes forty to beat the name. Chosen one by one with the weights fitted again, ten score 0.48 and twenty 0.64. The inputs overlap a good deal.
- 98 in 100 names speak of the open trick, and 69 in 100 of which pip was trump or where the count lies.
- **Names lent.** A unit's name scores 0.23 on its best match in every other net, and 0.41 on its twins (43 units have one; units with a twin score 0.56 on themselves). On a random unit it scores 0.02.

### Part 2: the same units again

| best match in every other net | real | tiles renamed | tiles and layouts renamed |
|---|---|---|---|
| following-only | 0.495 [0.469, 0.523] | 0.466 | 0.415 |
| both jobs | 0.474 [0.441, 0.506] | 0.449 | 0.403 |
| untrained | 0.208 [0.197, 0.220] | 0.208 | 0.205 |

| sealed | | |
|---|---|---|
| R1 real less tiles renamed | +0.029 [0.022, 0.037] | holds |
| R2 following-only less both jobs, within 0.08 | +0.021 [-0.022, 0.069] | holds |
| R3 twins that are following-only too, below 0.5 | 0.17 [0.08, 0.30] | holds |
| R4 six old families in the fresh nets: twins in 0.24 of nets | tiles renamed 0.21, p 0.01; tiles and layouts 0.14, p 0.03 | holds |
| R5 votes, twin less its neighbours | +0.35 [0.20, 0.50] | holds |

- **Most of the match survives renaming.** A trained unit's best match is 0.50 where an untrained one's is 0.21, and it is still 0.47 with the tiles shuffled. A renamed unit keeps its reading of place, winner, trumps, doubles and count layout, so we cannot say which of these does it.
- **The tiles recur too** (second reader, after the results). Place, winner and layout together hold 0.47 of a following-only unit's variance and drown the rest. Take the mean of each of their 42 combinations out and match what is left: 0.41, against 0.34 with tiles renamed (+0.075 [0.063, 0.088]; both-jobs units +0.057 [0.046, 0.068]; untrained 0.00).
- **70 in 100 following-only units have a twin in some other fresh net**, 41 in at least a tenth of them. A given net holds a twin of a given unit 13 times in 100.
- **The gate recurs weakly.** Of the twins of a following-only unit 17 in 100 are following-only, of the twins of a both-jobs unit 8 [3, 15], of all units 10. Over all 120 nets (second reader, after the results) it is 0.15 against 0.10, +0.05 [0.01, 0.08], and how much less a unit fires when leading correlates 0.37 [0.28, 0.47] with the same in its twin.
- **Votes.** The likeness of twins' votes is 0.33 [0.19, 0.46]: more than their neighbours', and far from the same.
- One family at a time: only 229/2 (fours are trump, mostly) beats both kinds of renaming on twins. The middle unit of the largest family (127/5, fives are trump) has a twin in 15 of 40 nets, no more than its renamings (p 0.28); 128/6 has none.

### One idea of play, one neuron (after the results)
Three fresh nets grew units that agree at 0.88 on average, and the namer, which never saw two of them in one call, came back with nearly one sentence:

- 310/8 (0.88): *I play third: partner led and still wins after right played. His tile is no double and not 6-5 …*
- 327/9 (0.78): *Partner led a non-double and is winning; I play third; some live tile can still beat his …*
- 335/13 (0.74): *Partner led a tile that is not a double and is still winning after right played; I am third, left still to play …*

As one rule: third, partner winning, his tile not a double. Partner's double cannot be beaten in its suit; most others can, and left has yet to play.

- **How common.** Some first-layer unit scores 0.5 or more on that rule in 15 of the 80 old nets, the cleaner count, and 17 of the 40 fresh ones the sentence came from; in no untrained net. "Not a double" does real work: without it the same units fall from 0.66 to 0.39. It is not the commonest such idea: *I play last and partner is winning* reaches 0.5 in 53 of 120.
- **Walt draws the same line.** I am third, an off suit was led, partner is winning, and I have a real choice. Walt plays a trump 0.56 of the time when partner's tile is not a double and 0.21 when it is. He gives count 0.41 against 0.57.
- **The neuron does this job.** In the 33 nets that have it on this set of rows, hold it at its mean elsewhere. With it, an off suit led, a trump is 0.17 likelier and count 0.08 less likely than without (the nets' other units average -0.02 and +0.01). Losing it costs 0.116 of loss on the rule's rows and 0.003 on the others; the other units cost 0.027 and 0.028.
- **The idea recurs, not special tiles.** 310/8 itself has a twin in 17 of 119 nets, no more than its tile-renamed copies (p 0.15). Of those twins 5 are following-only, 4 work in both jobs and 8 lie between.

## What we make of it
- **For reading Lem.** The page before hoped that a neuron shut in one job would be the easy one to name. The following half of a two-job unit is as easy. Six in ten have a sentence we would call good.
- **For the essay.** It says to study a net's own neurons, and to ask what they do to the flow. Here one neuron holds one idea of play, a blind reader said it in one sentence, other nets grew it again, and taking it out spoils that play and little else. That is one neuron. The rest are less tidy: these are small plain nets, the kind the essay expects to be messy, and four in ten following-only units have no good name yet. The nets share their data and teacher, which may be all that recurrence says. We did not look at how the units grew.
- **Next.** Start from ideas of play and look for their neurons: write twenty things a 42 player would say when following, and ask in how many nets one neuron does each job. The 26 units without a good name are a second question: more rounds, or more words?

**Later the same day** ([[lem-ideas-first-2026-12-28]]): twenty ideas were tried. Counted so that a neuron must also *cover* the situation, the partner neuron is in 6 of 40 new nets, and *I play last and partner is winning* is mostly a dial for plain *partner is winning*.

**Scope.** Small plain ReLU nets with no residuals or normalization, one position at a time, uniform beliefs, no history, one teacher (Walt), one namer, tiles named relative to trump. Names' intervals resample nets, not deals. What we learned from these nets, not all of 42, yet.

**Evidence:** `scratch/lem/following-2026-12-28` on Jason's Mac (scripts, nets, names, tables); the public upload waits on a Hugging Face login. Sealed at b9a33f7f.

**Review.** Before sealing, one fresh Opus reader who had read the essay (see the plan). After the results, a second, who also read it and checked the numbers. They were right and six readings were not: we had written that the tiles add little, that the gate does not recur, that twins vote for the same tiles, that one job does not make a unit easier to name, that a quarter of the nets have the partner neuron, and that a sentence is worth twenty inputs. It also showed what the partner neuron does, which is now the headline. We ran its scripts again and got its numbers. Nobody has reviewed this version.
