---
title: "Leading and following, glued: does a unit's meaning steer what it takes on? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). Follows [[lem-unrelated-job-2026-12-27]], this time inside 42.

**The short answer: a unit's meaning steers the new work it takes on when there is room, or when the two jobs are close kin. In a squeezed net, between leading and following, it hardly shows.** We trained one small net to lead tricks and one to follow, set them side by side, and went on training both jobs. Then we compared units that keep their meaning when they first see the other job with units whose meaning we scrambled.

- **Squeezed (24 neurons), the net ends up as good either way** (difference 0.000 [−0.001, 0.001]), and in the sealed contrast we found no reliable effect on how much crosses over. The plan counts this against the essay. Our other narrow contrasts, one shared set of input weights among them, do show more crossing in layer 1 with meaning.
- **With room (192 neurons), units that keep their meaning take on three times as much of the other job in layer 1** (0.17 against 0.05), and the net ends up slightly better.
- **Early on, squeezed, wrong meaning is a handicap** more than true meaning is a help: a scrambled unit learns slower than a blank one.
- **Bidding and defending are closer kin**: a unit comes to vote for the same tiles in both; between leading and following it does not. With one shared set of input weights, as in an ordinary net, understandable rows then bring far more sharing (+0.29 in layer 1) and a better net (0.030 gained against 0.019 when one job is in code). That arm was added after the results. **Corrected later the same day:** nearly all of that gain comes from one readable language serving both jobs throughout, not from what a unit already meant (see the table below, and [[lem-whole-nets-2026-12-27]]).

One of seven sealed predictions held outright, one in part. The results come after the sealed plan.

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

## Results

Means over seeds (8 narrow, 4 wide), with intervals that resample seeds. Four wide seeds make a thin interval. Loss is counted above the best possible.

### Crossing and gain

| leading and following | crossed, layer 1 | crossed, layer 2 | gain |
|---|---|---|---|
| 16×8, same | 0.317 [0.282, 0.348] | 0.319 [0.284, 0.361] | 0.029 [0.027, 0.030] |
| 16×8, renamed | 0.255 [0.224, 0.290] | 0.305 [0.267, 0.346] | 0.028 [0.026, 0.030] |
| 16×8, scrambled | 0.275 [0.232, 0.318] | 0.298 [0.260, 0.333] | 0.029 [0.027, 0.030] |
| 16×8, blank | 0.179 [0.142, 0.221] | 0.321 [0.289, 0.353] | 0.024 [0.023, 0.026] |
| 128×64, same | 0.169 [0.153, 0.186] | 0.106 [0.094, 0.118] | 0.011 [0.010, 0.011] |
| 128×64, scrambled | 0.051 [0.046, 0.055] | 0.109 [0.104, 0.113] | 0.009 [0.009, 0.010] |
| 128×64, blank | 0.012 [0.011, 0.013] | 0.137 [0.117, 0.157] | 0.007 [0.007, 0.008] |

| same less scrambled, by seed | layer 1 | layer 2 | gain |
|---|---|---|---|
| **16×8, leading / following (sealed)** | +0.042 [−0.006, +0.089] | +0.021 [−0.028, +0.069] | **0.000** [−0.001, +0.001] |
| 16×8, crossing weights at ordinary size | +0.097 [+0.041, +0.144] | +0.054 [−0.001, +0.092] | 0.000 [−0.001, +0.002] |
| 16×8, we bid / they bid | +0.061 [+0.005, +0.119] | +0.059 [+0.007, +0.113] | +0.001 [0.000, +0.002] |
| 16×8, one set of input weights, leading / following (added after) | +0.109 [+0.073, +0.139] | +0.009 [−0.024, +0.043] | −0.002 [−0.004, −0.001] |
| 16×8, one set of input weights, bidding split (added after) | +0.290 [+0.244, +0.336] | +0.175 [+0.123, +0.229] | +0.011 [+0.010, +0.012] |
| **128×64, leading / following** (trained as planned, contrast not predicted) | **+0.118** [+0.098, +0.136] | −0.003 [−0.015, +0.009] | +0.001 [+0.001, +0.002] |

- In the sealed contrast each job alone also gains the same (0.000 and 0.000). Same less renamed is +0.062 [0.032, 0.095] in layer 1, gain 0.000. So the lean toward meaning in layer 1 is real but small; the ordinary-size and bidding rows do not shut out a difference of 0.1.
- The bidding contrast is probably understated: we left the bits for seat, side, winner and kind of contract alone, and there they carry 41% of the starting weights' variance (0.5% for leading and following), so "scrambled" kept some meaning.
- Nearly all of the crossed share sits on units that still do at least half of their old job (narrow, same: 0.28 of 0.32 in layer 1). They took on work; they were not recycled.
- With hidden layers fixed, new heads alone gain almost nothing: 0.002 with meaning (0.05 crossed in layer 1), −0.001 scrambled (0.007). What meaning gives for free is small; the gain is learned.
- Weights that say nonsense still beat blank ones, by 0.004 [0.003, 0.006] narrow. A unit that already varies on the new rows is worth something whatever it says, as in the last study.
- **Lean.** Hold the whole other half at its means, and the loss rises by 0.088 (leading) and 0.119 (following) with meaning, 0.090 and 0.108 scrambled. Wide: 0.064 and 0.064 against 0.037 and 0.033. Each half has come to need the other.
- **Awake.** Units of the other half were on about as often in both arms in layer 1 (0.59, 0.60 against 0.55, 0.60), but more often with meaning in layer 2 (0.72, 0.74 against 0.62, 0.68). That could favour meaning a little.
- **Still moving.** Crossing and loss were changing when we stopped (narrow, same, layer 1: 0.23 at step 30,000, 0.32 at the end). "Ends up" means at 100,000 steps, and L7 may partly be that wide nets are slower.

### Who learns first (not sealed)

The essay's argument is about who learns first, so we read the loss at every checkpoint, less that of the same arm:

| step | 300 | 3,000 | 10,000 | 30,000 | 100,000 |
|---|---|---|---|---|---|
| 16×8, scrambled | 0.002 [0.002, 0.002] | 0.002 [0.002, 0.003] | 0.002 [0.001, 0.003] | 0.000 [−0.001, 0.002] | 0.000 [−0.001, 0.001] |
| 16×8, blank | 0.001 [0.001, 0.002] | 0.000 [0.000, 0.001] | 0.002 [0.001, 0.003] | 0.003 [0.001, 0.004] | 0.004 [0.003, 0.006] |
| 16×8, bidding split, scrambled | 0.004 [0.003, 0.004] | 0.005 [0.003, 0.006] | 0.003 [0.002, 0.004] | 0.001 [0.000, 0.003] | 0.001 [0.000, 0.002] |
| 128×64, scrambled | 0.000 [0.000, 0.001] | 0.002 [0.002, 0.003] | 0.003 [0.003, 0.003] | 0.002 [0.001, 0.002] | 0.001 [0.001, 0.002] |
| 128×64, blank | 0.000 [0.000, 0.001] | 0.003 [0.002, 0.003] | 0.004 [0.004, 0.004] | 0.004 [0.003, 0.005] | 0.003 [0.003, 0.004] |

Narrow, true meaning leads scrambled until about step 10,000 but barely leads blank before then: wrong meaning is a handicap. Wide, true meaning leads both and keeps a small lead to the end.

### Is there a reason in the pair?

- **Same votes.** Bidding and defending: 0.68 [0.58, 0.79] with meaning, 0.04 [−0.10, 0.17] scrambled. The crossing votes started fresh, so this likeness grew. Leading and following: 0.11 [0.05, 0.20], and 0.14 [0.05, 0.24] scrambled, so nothing there that is due to meaning.
- **Steered.** What a unit did before gluing says a little about where its new work lies: 0.09 (following units on leading rows) and 0.04 (leading units on following rows) above another unit's start, against 0.01 and 0.00 scrambled.
- **Do the weights agree?** (not sealed) Correlate a unit's leading weights with its following weights. With meaning: 1.00 at the start, 0.60 [0.56, 0.65] at the end. From a blank start: 0.04 [−0.02, 0.11]. Training kept a shared meaning in part and did not build one. It also rewrote nonsense more than sense: the crossing weights end up correlated 0.63 [0.58, 0.67] with their own start when that start meant something, 0.29 [0.24, 0.34] when it did not.
- **Blind match.** Chance is 0.25. With meaning 4 of 24 (0.17 [0.03, 0.35]), scrambled 6 of 24. With hidden layers fixed, where the meaning cannot move, 9 of 20 (0.45 [0.21, 0.61]; only 20 units there had two jobs, not the 24 planned). Even that is not distinguishable from chance, so the test had little power and says little.

### An ordinary net has one set of input weights (partly not sealed)

Giving each job its own input weights made the comparison fair, but Zeb's net has one set for everything. So we also shared them (**tied**). After the results we added the same with following rows written in a scrambled code, the first draft's design.

| 16×8, one set of weights | crossed, layer 1 | gain, first job | gain, second job |
|---|---|---|---|
| leading / following, real rows | 0.329 [0.295, 0.366] | 0.013 [0.012, 0.014] | 0.025 [0.021, 0.028] |
| following in code | 0.221 [0.181, 0.262] | 0.013 [0.011, 0.015] | 0.029 [0.026, 0.032] |
| we bid / they bid, real rows | 0.468 [0.447, 0.487] | 0.028 [0.026, 0.030] | 0.032 [0.028, 0.036] |
| they bid in code | 0.178 [0.142, 0.222] | 0.018 [0.016, 0.019] | 0.020 [0.017, 0.023] |

This is a different problem and not only a different start: in code, one weight has to serve two languages all the way through. For leading and following, real rows bring more sharing in layer 1 (+0.109 [0.073, 0.139]) and a slightly *worse* net (−0.002 [−0.004, −0.001]).
For bidding and defending they bring much more sharing (+0.290 [0.244, 0.336], and +0.175 [0.123, 0.229] in layer 2), the same votes (0.97), and a better net (+0.011 [0.010, 0.012]). A shared language pays when the jobs really are alike.

**Where the 0.011 comes from** (added after a cold look, t intervals). Compare with the arms that have input weights for each job:

| loss | one set of weights costs, real rows | in code | difference |
|---|---|---|---|
| we bid / they bid | 0.002 [0.000, 0.004] | 0.012 [0.012, 0.013] | 0.010 [0.008, 0.012] |
| leading / following | 0.010 [0.009, 0.011] | 0.008 [0.006, 0.010] | −0.002 [−0.004, 0.000] |

With separate weights, a unit that kept its meaning was worth only 0.001 [0.000, 0.002]. So about 0.010 of the 0.011 is the price of making one weight read two languages, and a readable language saves it only for the kin jobs. Leading and following pay for sharing weights either way.

### The sealed predictions

| | | |
|---|---|---|
| L1 same crosses more, narrow | +0.042, +0.021, both intervals include 0 | **fails** |
| L2 same gains more; scrambled gains | 0.000; 0.029 | **fails**; the second half holds |
| L3 gain falls same, renamed, scrambled | 0.029, 0.028, 0.029 | **fails** |
| L4 same votes with meaning, not without | 0.11 to 0.13 above the shuffles, 0.2 was needed; scrambled 0.14 to 0.16, 0.1 allowed | **fails** |
| L5 a blind reader matches the pairs | 0.17; 0.5 was needed; below the fixed arm | **fails** |
| L6 the bidding split shows L1 and L2 | crossing yes, both layers; gain +0.001 with its interval touching 0 | in part |
| L7 more crossing when narrow | +0.148 [0.110, 0.184], +0.213 [0.174, 0.259] | holds |

## What we make of it

- **Against the essay.** Squeezed, a unit that knows nothing of the other job ends up as useful to it as a unit that half knows it. In the sealed contrast the intervals shut out the 0.1 we set beforehand.
- **For it.** Where jobs are close kin and share their input weights, a common language pays: more sharing, the same votes, a better net. That is a point for reuse, not for a unit's earlier meaning steering it. With room, the work goes to the units whose meaning suits it. Squeezed, layer 1 leans the same way in every contrast, mostly by a little. Nonsense gets rewritten more than sense, and the closest pair of jobs comes to share its votes.
- **Our reading, not tested.** Squeezed, every unit is needed and ends up drafted. With room, the work goes to whoever is quickest to it.
- **For reading Lem.** A guess, since most of these nets had separate input weights and Zeb's has one set: in a 24-neuron net, name what a unit does when leading and when following apart, then ask whether the two agree. In a wide net a shared reason is likelier in layer 1.

**Scope.** Small plain ReLU nets, no residuals or normalization, halves glued by us, one position at a time as input, mostly separate input weights. The essay warns that poor architecture makes messier units. Crossed share says who does the work, not what the unit means.

**Review.** A fresh Opus reader checked this page against the essay, the code and the outputs. It found that we had left out the blank arm's early path, which turned our "head start" into a handicap for wrong meaning, and several departures from the plan that are now stated. The bidding split with one set of weights finished after that review. It had its own cold look later: code and numbers right, one inference too strong, corrected above.

**Next.** The same contrast without glue: does an ordinary narrow net's unit do related things when leading and when following, more than its untrained twin? And these nets with residuals and normalization.

**Evidence:** `scratch/lem/lead-follow-2026-12-27` on Jason's Mac (scripts, every checkpoint, grades, the sealed plan, the match questions and answers). The public upload waits on a Hugging Face login.
