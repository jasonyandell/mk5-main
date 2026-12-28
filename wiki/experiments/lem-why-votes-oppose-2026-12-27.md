---
title: "Why do some units vote opposite when leading and following? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-whole-nets-2026-12-27]].

**The short answer: it is the ruff.** Take what a unit says of the same seat just before the trick, as if the lead were its own. On hands where it may ruff, that reading asks for votes *opposite* to the lead's (likeness −0.40). When a trump is led it asks for the *same* (+0.73). All follows together come out slightly opposite (−0.15). The clearest case is **a trump that is also count**: Walt leads it less and ruffs with it more. This split was found after the results and a review; it is the same on the eight pilot nets.

- **The lean is real, and comes from training.** On 40 fresh nets the standing reading asks for opposite votes: likeness −0.15 [−0.17, −0.13]; untrained twins +0.03 [−0.02, 0.08]; coded nets −0.04 [−0.09, 0.01]. (sealed)
- **It does not explain which units are strongly opposite.** The standing reading alone explains only a sixth of a unit's following activation, and which units are most opposite goes mostly with the rest.
- **Our main prediction about names failed, and backwards.** We expected the names of strongly opposite units to look like two unrelated positions. Blind readers paired their leading and following names 40 times of 60 (chance 5), and the alike units' names 4 of 60. In the rehearsal, on other nets, it was 1 of 36 and 11 of 36. So whether a unit's two positions belong together is open. (Asked again on 60 random units: [[lem-belong-2026-12-27]].)
- **A name says when a unit is on, not what it is for.** Readers got the sign of Walt's trump lean within a job (36 of 48), but not the net's (27 of 48), nor whether the two jobs differ, for the net or for Walt.

Of ten sealed predictions six held, one failed narrowly and three failed (not counting the instrument check and the gate). The plan comes first, then the results.

## The plan, sealed before the fresh nets were read this way

**What we know** ([[lem-whole-nets-2026-12-27]]). In small nets (two plain ReLU layers of 16 and 8, 346 input bits, one head for leading and one for following, target Walt's soft choice) a layer-2 unit's 28 votes in the two jobs lean opposite: −0.13 [−0.20, −0.06] over 40 nets, untrained twins 0.03, coded nets −0.02. Some units vote alike, some opposite.

**Question.** Is an opposite unit one position that the game wants played two ways, or two positions?

**The two stories**
- *One position, two uses.* The unit marks a standing fact (my hand, what is gone, the contract) in both jobs, and 42 asks opposite things of it: good trumps to lead may be poor trumps to ruff with.
- *Two positions.* When I follow, the unit mostly reads the trick on the table. Its two uses have little to do with each other, and their votes differ because the positions do.

**Pilot.** Everything was built on the first eight nets (seeds 0 to 7), which are not used again. Of the 40 fresh nets (seeds 100 to 139) we have seen only what the older page says. The pilot numbers are given beside each prediction.

### Part 1: all 320 layer-2 units of the fresh nets
Held-out rows: 15,000 leads, 30,000 follows; 12,000 a job for worth. **Likeness**: the two vote rows from the net's own heads, less each job's mean over units, correlated over 28 tiles. **Weight**: the smaller of the unit's two shares of the work.
**Solo votes**: for each tile, among rows where it is legal, the covariance of the unit's activation with Walt's choice less the best fixed preference. This is about the first step of fitting a head on that unit alone.
**Standing reading**: what the unit says of the same seat *before this trick, with the lead mine*: the open trick's tiles go back to unseen hands, voids shown in this trick are taken back. It is a possible position, and the very function the unit computes on the lead. **Rest**: the following activation less its best multiple of the standing reading.
- **A0 (instrument).** Solo likeness goes with likeness, interval above 0.5 (pilot 0.82). Close to built in: heads are trained on these units.
- **A1.** The standing reading explains less than 0.25 of the following activation's variance, whole interval (pilot 0.14; twins 0.56).
- **A2.** The standing reading, put to both uses, asks for opposite votes: mean likeness of its solo votes on follows with the unit's solo votes on leads, whole interval below 0 (pilot −0.10 [−0.17, −0.04]). Partly expected from the known lean.
- **A3.** The same, plain less twin, below 0, units weighed alike (pilot −0.16 [−0.27, −0.06]); weighted by work also given.
- **A4.** Plain less coded, below 0, units weighed alike (pilot −0.06 [−0.20, 0.08]).
- **A5.** Which units are alike and which opposite goes more with the rest than with the standing reading (pilot 0.83 against 0.34): the two intervals do not overlap.
- **A6.** Units that read *which tiles are count* in both jobs vote more alike: the smaller of the two shares of variance a linear fit on the count bits explains goes with likeness, interval above 0 (pilot 0.25 [0.04, 0.46]).

### Part 2: 24 units, read
**Draw.** Units with weight at least 0.06, the 12 most opposite and the 12 most alike, at most two a net in each group.
**Names.** Each unit is named twice, from positions where I lead and from positions where I follow, *strong* meaning half its 99.9th percentile in that job. The namer (`claude-opus-5-6`, no tools) sees 38 rows, then revises three times with its hits, misses and false alarms, on fit deals. Task numbers are random and no call holds both jobs of a unit. It is told nothing of votes, groups or pairs. The best of four attempts on fit deals is kept and scored on unseen deals (MCC at a fixed 5% strong share). Six control dials are mixed in.
**Matching.** Five fresh readers a group get the 12 lead names and the 12 follow names, shuffled, and pair them. Chance is one in 12, by reshuffling who belongs to whom.
**Wants.** Five fresh readers see each kept sentence alone, all shuffled, with unrelated ids, and say whether a very strong player leads a trump (ruffs, when following) more or less there, and plays an off double more or less: −3 to 3, never 0. We sum the five; a sum of 0 counts as wrong for a sign and as *same* for a pair. **Truth 1**: the unit's raw vote on legal trumps less other legal tiles, over rows that offer both. **Truth 2**: Walt's share for the kind when the unit is strong less when it is not. Chance: the same answers handed to other units.
- **G (gate).** Control names: median at least 0.70 on unseen deals (rehearsal 0.69 with one revision). Otherwise part 2 is reported, not read.
- **Check of the draw.** Trumps pushed opposite ways in most opposite units and few alike ones (pilot 11 and 0 of 12). Settled by how they are drawn; no credit.
- **B1.** Alike units' names are matched above chance, p < 0.05 (rehearsal 11 of 36, chance 3).
- **B2, primary.** Alike units are matched more often than opposite ones, p < 0.05 (rehearsal 11 against 1).
- **B3.** From the names, readers get the sign of *Walt's* trump lean right above shuffled answers, p < 0.05 (rehearsal 40 and 35 of 48).
- **B4.** From the two names, readers call *same or opposite* rightly for the *net's* trump pushes above shuffled answers, p < 0.05 (rehearsal 16 and 17 of 24).
- No prediction: which way opposite units go, and what else divides the names. We will read all 48 and say.

### What each outcome says
- A2 to A4 hold: there is a real standing opposition, made by training, from reading both jobs in one language. How much of the unit it is, A1 says.
- A5 and B2 hold: what makes a unit strongly opposite is that it marks two positions, not one fact used two ways. By itself this is neither packing nor its absence: the standing reading is what the two would share.
- B2 fails with alike and opposite both matched: opposite units mark one position too, and the first story wins.
- Neither matched: our names cannot settle it.
- B4 fails while Truth 1 and Truth 2 agree in sign on at least 0.75 of the 48: the names say when a unit is on, not what it is for.

### Review before sealing
A fresh Opus reader read the essay, then the first draft and code. Taken: the first *standing part* still saw the trick through the tiles-gone bits (a bug; fixing it moved the pilot); nothing had tested whether the two positions belong together (now B1, B2); the standing share was unstated (A1); the vote prediction was close to built in (A0) and the trump split settled by the draw; coded nets added; shuffled chance instead of a coin; pairs could leak to the namer through task numbers. Not taken: watching the units grow (another job); naming the negative side. It has not seen this version.

**Sealed files** (sha256, first 16):

`common.py` 82d7c7b2ea4cc9e0 · `parts.py` ef230006c4397285 · `floor.py` 5766d72fb403cc6a · `prep.py` 63474fe1acefa99c · `name.py` 87b228904e6f82df · `want.py` 25772b522d7f5439 · `grade.py` b9bd4a2fff45d3b0 · `name_brief.md` c279d63f2fc5f318 · `want_brief.md` d580c981ffcfb2ad · `match_brief.md` 60de645b914ddc10

## Results

### Part 1: all 320 units of the 40 fresh nets
Means over nets, 95% t intervals. Weighted by a unit's work in both jobs; "even" weighs units alike.

| | plain | twin | coded |
|---|---|---|---|
| likeness, the net's own heads | −0.13 [−0.20, −0.06] | −0.01 [−0.04, 0.02] | −0.00 [−0.07, 0.06] |
| solo likeness: what Walt asks of the unit alone | −0.15 [−0.20, −0.10] | 0.03 [−0.02, 0.07] | −0.02 [−0.09, 0.04] |
| **standing reading, put to both uses** | **−0.15 [−0.17, −0.13]** | 0.03 [−0.02, 0.08] | −0.04 [−0.09, 0.01] |
| the same, even | −0.16 [−0.18, −0.14] | 0.04 [0.01, 0.08] | −0.02 [−0.07, 0.02] |
| standing reading's share of the following activation | **0.16** [0.14, 0.18] | 0.53 [0.49, 0.57] | 0.34 [0.30, 0.38] |

| sealed | result | |
|---|---|---|
| A0 solo goes with likeness, above 0.5 (instrument) | 0.68 [0.62, 0.74] | holds |
| A1 the standing reading is under 0.25 of following | 0.16 [0.14, 0.18] | holds |
| A2 it asks for opposite votes | −0.15 [−0.17, −0.13] | holds |
| A3 more than the twin's | −0.20 [−0.25, −0.16]; weighted −0.18 [−0.24, −0.12] | holds |
| A4 more than coded nets' | −0.14 [−0.19, −0.09]; weighted −0.11 [−0.16, −0.05] | holds |
| A5 which units oppose goes with the rest, not the standing reading | 0.67 [0.61, 0.73] against 0.26 [0.15, 0.37] | holds |
| A6 units that read the count layout in both jobs vote more alike | 0.18 [−0.00, 0.34] | **fails**, narrowly |

- **A sixth is not a ceiling on shared facts.** A1 measures one function, the unit run again without the trick, and a unit can be off there while the facts still matter to it. A linear fit on all the standing bits explains 0.38 [0.35, 0.40] of the following activation (even weights; twins 0.45). The rest mixes the trick with those facts.
- A5 is partly built in: the rest is most of the activation, so its likeness nearly repeats A0.
- The twins' likeness here (−0.01) is by their own untrained heads; the 0.03 in the plan is by fitted heads. Work weights mean little for a twin, so read its even row.

### Where the shared opposition comes from (after the results, not sealed)
**By kind of following hand** (added after the review; even weights; only tiles that are legal there). Likeness of the standing reading's votes with the unit's votes on the lead:

| following hands with a choice | rows | trained | the eight pilot nets | untrained twins | count bits alone, trained | count bits alone, twins |
|---|---|---|---|---|---|---|
| out of the suit led, may ruff | 7,501 | **−0.40** [−0.42, −0.38] | −0.39 | −0.14 [−0.18, −0.10] | −0.53 [−0.55, −0.52] | −0.52 [−0.54, −0.50] |
| an off lead, no trump to play | 13,337 | −0.09 [−0.11, −0.06] | −0.05 | 0.06 [0.02, 0.10] | 0.03 [0.01, 0.05] | 0.01 [−0.01, 0.03] |
| a trump was led | 3,589 | **+0.73** [0.70, 0.75] | +0.75 | 0.36 [0.30, 0.41] | 0.77 [0.75, 0.79] | 0.78 [0.76, 0.80] |

- So the small lean over all follows is the sum of two strong and contrary ones.
- **For count, the opposition is the game's, not the net's.** Even an untrained unit's random reading of the count bits is asked for opposite votes by the lead and the ruff. What training adds is on the other facts: without the count bits the ruff still gives −0.33 [−0.36, −0.30], against −0.06 [−0.09, −0.02] in twins.
- "The same" when trumps are led covers seven tiles, all trumps, and says that the trumps worth leading are the trumps worth playing there.

**By block of input bits**, over all follows.
A linear fit on one block of input bits is taken out of every unit's standing reading, or is all that is left of it. Even weights. The blocks overlap, so the shares do not add up; the pilot check uses other nets on the same rows.

| block | share of the reading | it alone: likeness of its two uses | pilot nets | likeness without it (whole: −0.16) |
|---|---|---|---|---|
| trumps in my hand | 0.17 | **+0.14** [0.12, 0.17] | +0.13 | −0.25 |
| contract and score | 0.07 | **+0.20** [0.17, 0.23] | +0.18 | −0.17 |
| other tiles in my hand | 0.15 | −0.03 [−0.07, 0.01] | −0.01 | −0.15 |
| other tiles gone | 0.09 | −0.04 [−0.07, −0.01] | −0.06 | −0.15 |
| voids | 0.07 | **−0.15** [−0.18, −0.11] | −0.20 | −0.14 |
| which tiles are count | 0.27 | **−0.20** [−0.22, −0.17] | −0.14 | −0.11 |
| trumps gone | 0.06 | **−0.25** [−0.28, −0.22] | −0.34 | −0.14 |

- Which tiles are count is the largest single source: without it a third of the lean is gone (−0.16 to −0.11; on the pilot nets a fifth). No block carries it all.
- **In Walt's own choices, no net involved** (80,000 held-out rows, deals resampled, mean over the six trumps below the double, when there is a choice):

| Walt's share for a trump, where legal | leading | ruffing an off lead | following a trump lead |
|---|---|---|---|
| it is count, less when it is not | **−0.07** [−0.08, −0.06] | **+0.14** [0.13, 0.16] | −0.22 [−0.23, −0.20] |
| every higher trump is gone, less when not | +0.19 [0.18, 0.21] | +0.07 [0.05, 0.09] | −0.04 [−0.07, −0.01] |

- **The first row is the opposite pull in plain 42**: Walt keeps a count trump back from the lead and spends it on a ruff. Following a trump lead he also plays it less, as on the lead, so over all follows the two cancel (−0.00) and only the split shows them. That a led count trump may be lost, while a ruff can bring its points home, is our reading of why.
- The second row is a fact asking the *same* of the lead and the ruff. So we have no plain reason why trumps gone leans opposite as a whole, nor the voids.
- **A guess that failed.** Holding a lone trump looked like the reason (Walt's two leans there have likeness −0.72 [−0.80, −0.60]). Taking trump length out of the units made the opposition *stronger*, not weaker (−0.16 to −0.23).

### Part 2: the 24 units, read
Names score 0.44 on average on unseen deals (opposite 0.46 leading and 0.44 following, alike 0.45 and 0.41). That is below the 0.62 of the field nets' units in [[lem-names-loop-2026-12-27]], which had other nets and a different cut for *strong*. These names are leads.

| sealed | result | |
|---|---|---|
| G control names, median at least 0.70 | 0.73 | passes, barely |
| check of the draw: trumps pushed opposite ways | 11 of 12 opposite units, 0 of 12 alike | as drawn |
| B1 alike units' names matched above chance | 4 of 60, chance 5 | **fails** |
| B2, primary: alike matched more than opposite | 4 against 40 of 60 | **fails**, reversed |
| B3 readers get Walt's trump lean from a name | 36 of 48 signs, shuffled 25.5, p < 0.001 | holds |
| B4 readers call the net's same or opposite from two names | 9 of 24, shuffled 11.8, p = 0.95 | **fails** |

- **The match.** The five readers nearly always agree, so count pairs: 8 of 12 opposite units were matched by most readers, none of the 12 alike ones; the opposite units' 40 is far beyond reshuffling (p < 0.001). It says that two *names* share cues, not that the unit holds together: the names are middling, and the readers were told that a detector reads the same facts in both jobs. We checked for a leak (list order, task numbers) and found none. Two of the matches turn on count layout alone ("the 6-5 is a ten here"), others on trumps held.
- **Why not lean on the difference between the groups.** The rehearsal, with other nets and one revision instead of three, came out the other way. And by the direct measure there is no difference at all: the standing reading's share of a unit goes with its likeness at 0.01 [−0.13, 0.17] over all 320 units. The outcome we saw, opposite matched and alike not, is not one we had written a reading for. In both draws the matched group happened to be the one with the larger standing share (0.24 against 0.09; rehearsal 0.21 against 0.15), but unit by unit that explains little: rank correlation 0.32 [−0.11, 0.67] and 0.10 [−0.31, 0.48].
- **B4's failure is the sealed "says when, not what for".** The unit's push and Walt's lean agree in sign on 0.81 of the 48 trump cases. Readers got Walt's sign within a job, but the net's only 27 times of 48 (shuffled 22.7, p = 0.12), and called Walt's own *same or opposite* rightly for 14 of 24 (shuffled 12.8, p = 0.46). In the rehearsal B4 had passed (17 of 24, p = 0.045). For most alike units readers said *don't lead trumps, do ruff*, because "an opponent is winning" sounds like a time to ruff.
- **Which way do opposite units go?** Both ways. Eight of the 12 push toward leading trumps and away from ruffing, three the reverse (pilot: six and five).

**Two kinds that recur**, in our reading:

| unit | when I lead | when I follow | votes on trumps |
|---|---|---|---|
| seed 106, unit 1 | three or more trumps played, I hold at most one, low off tiles | an opponent is winning a trick with no trump on it, and it has count | do not lead one; ruff |
| seed 122, unit 1 | I hold the 4-4 and another double; the 6-6 is mine or gone | partner is winning and I am last or his tile is a double; or an opponent played the 6-6 | lead one; do not ruff |

The first looks like *my last trump is for catching a trick, not for leading*. The second like *things are in hand*: pull trumps when leading, leave partner's trick alone when following. Readers matched the second unit's names and not the first's.

## What we make of it
- **For the essay, in part.** An opposite vote is not by itself evidence of packing: a shared fact can be worth opposite things in two jobs, and the ruff is where 42 does that. Training makes this tie, and it needs one language for both jobs.
- **Not shown.** That this accounts for the strongly opposite units, or that a unit's two positions belong together. Two draws of 24 units answered the second question in opposite ways.
- **For reading Lem.** "Following" is not one job. Split it by whether trumps were led, the suit can be followed, or a ruff is open, before comparing votes. And do not infer a unit's votes from its name.

**Scope.** Small plain ReLU nets, no residuals or normalization, one position at a time, uniform beliefs, no history of how others play, tiles named relative to trump, one teacher (Walt). The 24 read units are extremes, so part 2 does not describe a typical unit. *Strong* is set within a job, and on the lead most units run at about 0.4 of their following height. Only the positive pole is named. The five readers are one model asked five times. What we learned from these nets, not all of 42, yet.

**One flaw in the instrument.** Taking the trick back also erases a void that a seat had already shown earlier, when it fails to follow the same suit again, and tiles it shares with another void suit. It touches void bits in 34% of following rows. With voids left alone the standing likeness is −0.17 [−0.19, −0.15] and its share 0.15, both even: the same result.

**Review.** Before sealing, one fresh Opus reader who had read the essay (see the plan). After the results, a second one, who also read the essay and checked every number against the outputs: none wrong. It found that we had given count trumps as the reason without testing it, had read a sixth as a ceiling on shared facts, had left out the net's trump signs, and had claimed too much from the matching; and it found the flaw above. All are repaired here, and the split by kind of hand is the test it asked for. Nobody has reviewed that split.

**Evidence:** `scratch/lem/opposite-2026-12-27` on Jason's Mac (scripts, prompts, answers, grades, the rehearsal); the public upload waits on a Hugging Face login. Sealed at a8b19c38.
