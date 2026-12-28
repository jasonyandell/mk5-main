---
title: "Leading and following, glued: does a unit's meaning steer what it takes on? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). Sealed plan; results to come.

Follows `lem-unrelated-job-2026-12-27`: there a unit working for 42 took on naming clothes, when room was short and the two never met in a row. The pairs had no reason.
Here both jobs are 42: **leading** a trick (34% of rows) and **following** (the rest). No row is both.
**Question.** When a unit that works for leading takes on following, does what it already means steer it?

## Nets
Two ReLU layers, 346 input bits, one head for leading rows and one for following rows (a shared head would by itself draw the jobs together; the last study paid for that). Each job also has its own input weights into the shared units, so neither
has to give way to the other there. 256 rows of each a step, Adam, 100,000 steps. 16x8 (8 seeds), 128x64 (4 seeds).
**Halves**: a leading net and a following net, half the width, unrelated random starts, 100,000 steps alone. Before gluing, a weight on a bit that is never on in a half's rows (still random) is set to 0, and one on a bit that is always on goes into the bias.
**Glued**: the halves of one seed side by side. The weights from one half's layer 1 to the other's layer 2, and to the other job's head, start fresh at a hundredth of ordinary size. Then 100,000 steps on both.
The arms differ in one thing only, the input weights through which a unit first sees the *other* job:
- **same**: a copy of its own trained weights. It starts by meaning in following what it means in leading.
- **renamed**: that copy with one random renaming of the 28 tiles, the same in every block (hand, played, trick, voids, count). "I hold this tile" is still a holding; suits and doubles are lost.
- **scrambled**: the copy with every block shuffled by itself, and the steps of need, slack and bid too. Same sizes, no meaning.
- **blank**: fresh weights at a hundredth.
Capacity, starting losses (up to the small crossing weights) and batches are the same in all four.
Also: both halves trained as long again alone (**more**); same and scrambled with crossing weights at ordinary size (**big**); same and scrambled with hidden layers fixed and only heads trained (**heads**); and **tied**, same with one set of input weights for both jobs, as in an ordinary net.
A second split, narrow only: rows where **my side bid** and rows where **they bid**; same and scrambled.

## Instrument
- **Crossed share**: hold a unit at its mean over one job's rows; its share is its rise in that job's held-out loss over the layer's total; crossed is the part on units from the other half. Also the part on units that kept at least half of what they were worth to their own job, and the crossing at every checkpoint.
- **Gain**, for each job: how far held-out loss falls below the halves trained as long again alone.
- **Lean**: hold the whole other half at its means, both layers; how far does the job's loss rise?
- **Steered** (layer 1): over 12,000 rows of the other job, rank-correlate how far a unit was from its mean on each row *before* gluing with how much the row's loss changes when the unit is taken away *at the end*. Units with at least a quarter of an equal share. Null: another unit's start, same half and net.
- **Same votes** (layer 2): a unit has 28 weights on each head, one a tile. Remove each head's mean over units, correlate the two rows, weight units by the smaller of their two shares. Nulls: units shuffled within the net; the tiles of one head shuffled.
- **Awake**: how often a unit is on in the other job's rows at the start, by arm and layer.
- **Blind match**: for 24 two-job units an arm (smaller share at least a quarter of an equal share, at random over seeds and layers), a reader sees 6 leading rows where taking the unit away costs most, and the like 6 following rows of four units of that net and layer that
  all work for following. Which of the four is the same unit? Opus, no tools, one question a call, told neither the arm nor our hopes. Chance 1 in 4. Arms: same, scrambled, heads-same.
Everything is paired by seed; intervals resample seeds.

## Predictions (sealed before any glued net is trained)
- **L1.** Crossed share, narrow, mean of the two jobs: same above scrambled in both layers, interval above 0.
- **L2.** Gain, narrow, mean of the two jobs (each also alone): same above scrambled, and scrambled above 0.
- **L3.** Narrow gain falls in the order same, renamed, scrambled.
- **L4.** Same votes, narrow: same at least 0.2 above both shuffles; scrambled within 0.1 of them.
- **L5.** Blind match: same at least 0.5, and above heads-same; scrambled's interval includes 0.25.
- **L6.** The bidding split shows L1 and L2 too.
- **L7 (room).** Same crosses more at 16x8 than at 128x64, in both layers.

## What each outcome says
- Same crosses and gains more, with votes and matches: inside 42 a unit takes the work its meaning suits. That is the essay's local growth.
- Alike, with an interval that shuts out a difference of 0.1 in crossed share: a unit's meaning does not steer how much it takes on, even inside 42. **That counts against the essay.** A wide interval says nothing.
- Same crosses *less* but gains as much or more: the halves already know the same things. Then crossing is the wrong measure of growth.
- Scrambled crosses and gains too: the last study's indifferent sharing again, not a principle that seeks out unrelated things.
- A failed blind match alone is weak: good readers took the essay's V neuron for two unrelated things.
Scope: small plain ReLU nets, no residuals or normalization, halves made by us.

## Review before sealing
Two fresh readers read the essay and the first draft. The first ran on Haiku and was too weak to seal on, though the tile shuffle and the prediction about room are its. The second (Opus) found that our halves shared a random start, that translating the rows made one set of weights serve two languages, and that unseen
bits keep random weights. All three are repaired here. It also asked for the fixed-hidden arm, the checkpoints and the lean.
