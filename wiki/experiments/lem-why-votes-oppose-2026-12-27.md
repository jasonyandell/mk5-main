---
title: "Why do some units vote opposite when leading and following? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-whole-nets-2026-12-27]].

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
