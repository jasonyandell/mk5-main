---
title: "Leading and following without glue: does one unit do related things in both jobs? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). Follows [[lem-lead-follow-2026-12-27]], where the nets were glued from halves.

**The short answer: yes when the two jobs are nearly one job, hardly when they are not.** We trained small nets on both jobs from the start, with one set of input weights and a separate output head for each job.

- **Bidding and defending: yes, almost by necessity.** A unit votes for the same tiles in both (likeness 0.99; its untrained twin 0.60) and matters in the same positions. But a net that learned only one of the two already shows it: as Walt plays them, given the position, they are close to one job.
- **Leading and following: related, weakly, and leaning opposite.** Units that serve both matter in somewhat similar positions, but what a unit votes for on the lead it tends to vote slightly *against* on the follow (likeness −0.13 [−0.20, −0.06] on 40 fresh narrow nets). Untrained twins (0.03) and equally good nets that read the two jobs in different codes (−0.02) show neither. We had predicted no relation.
- **One output head forces like votes.** Narrow nets with one head for leading and following vote alike in both (0.88); with a head for each, about 0. Zeb's field nets have one head, so their likeness there (0.89 narrow, 0.85 wide) is no sign of a shared reason.

Of twelve sealed predictions, six held, one held in part, four failed, and the main one got no verdict until a second, sealed batch of nets. The results come after the sealed plan.

Two pairs of jobs, no row in both: **leading / following** a trick, and **we bid / they bid** (bidding / defending).
**Question.** In a net trained whole on both jobs, with one set of input weights, does a unit do related things in the two jobs, more than a unit of its untrained twin? We read votes and worth, not firing: a unit is one function of the input bits, so some likeness is free.

## Nets
Two plain ReLU layers, 346 input bits, target Walt's soft choice, 256 rows of each job a step, 100,000 Adam steps from a fresh start. 16x8 with 8 seeds, unless said.
- **plain**: one set of input weights and a head for each job, so nothing in the output asks a unit to vote alike. Also 128x64, 4 seeds. This is the clean test.
- **twin**: the same start, hidden layers never trained.
- **coded**: plain, but the second job's rows are written in a scrambled code (hand, played, trick, voids, count, need, slack and bid permuted; seat, side, winner and output tiles not). Same targets and nearly as good at 42, but the two jobs' inputs share little meaning. The second baseline.
- **apart**: input weights for each job.
- **onlya, onlyb**: one job alone; the other is read with a new head. Likeness that comes free with one job.
- **onehead**: plain, with one head for both jobs.
- **Field nets**: the finished 16x8 and 128x64 nets, 3 seeds each, one head, 900,000 steps. The nets we care about, described and not tested: three seeds, and their units grew under a shared head.

## Instrument
Held-out deals only, 12,000 rows a job (the field nets hold out the same deals).
- **New heads.** Freeze the hidden layers, scale each layer-2 unit to spread 1, fit a softmax head from zero (convex, small ridge) on 60,000 of a job's training rows. The same for every net. Two heads a job, on disjoint rows. **Cross** = one job's head against the other's, on as many rows as the **ceiling** = two heads of one job. **Room** = ceiling less twin's cross.
- **Votes.** Layer 2: a unit's 28 weights, one a tile (tiles named relative to trump). Layer 1: the average slope of the 28 outputs in the unit, through layer 2 and the new head, over the job's rows where the unit is on, so it inherits from layer 2. Remove each job's mean over units, correlate the unit's two rows, weight units by the smaller of their two shares of worth. We also give the summed weight and the effective number of units.
- **Worth.** Hold a unit at its mean over a job's rows: the rise in loss. **Worth profile**: rank-correlate the size of a unit's worth over rows with each input bit that varies in both jobs; correlate the two profiles, less other units' pairs. **Pure profile**: the same with the unit's own distance from its mean regressed out, since that part is firing again.
- **Overlap.** Sum over units of the smaller share, less the same with units shuffled.
- **Kinship without units.** Read one job's rows with the other job's head: loss against its own head and against no head.
Contrasts are paired by seed, 95% t intervals.

## Predictions (sealed before any of these nets is trained or read)
- **W1, primary.** Leading / following, plain 16x8, layer 2 votes: plain less twin has its whole interval inside ±0.2. If room is under 0.4, or the interval is wider than that, no verdict.
- **W2.** Bidding / defending, plain 16x8, layer 2 votes: plain less twin at least +0.2 with its interval above 0, and plain less coded above 0.
- **W3.** Leading / following, plain 16x8, layer 1 worth profile: above the twin and above coded, both intervals above 0.
- **W4.** One shared head raises layer 2 vote likeness for leading / following (onehead less plain above 0).
- **W5 (room).** Leading / following, layer 1 votes, less twin: larger at 128x64 than at 16x8.
- **W6.** Overlap, less twin, is larger for bidding / defending than for leading / following (plain 16x8).
- **W7 (a common language).** Coded less plain loss, from a fresh start: at least 0.007 for bidding, between -0.004 and +0.004 for leading.
- **W8.** Bidding, layer 2 votes: plain above onlya and onlyb: doing both jobs draws a unit's votes together beyond what one job gives.

## What each outcome says
- Plain above twin **and** above coded: whole nets grow units whose two jobs belong together, the essay's generalization. Above twin only: could be nothing more than being good at 42.
- Votes no better than twin, tightly, on units that do both jobs, and worth profile no better either: sharing with no reason we can see, against the essay for this pair and this instrument.
- Votes no, worth yes: a unit marks the same kind of position in both jobs and the heads use it for different tiles. That is a shared pattern with two uses, which the essay allows. Strongly opposite votes would also be a relation.
- Bidding yes, leading no: goes with kinship only if the swapped heads also say bidding is the closer pair.
- W7: coded less plain is what one common language is worth to a net learning from scratch. It includes the chance to build shared meaning, not interference alone.

## The arm no reviewer had seen
The bidding split with one set of weights in [[lem-lead-follow-2026-12-27]] had a cold look first (this session, and a fresh Opus reader who checked code, starting losses and every number). Code and numbers are right. One inference was too strong. That page's own nets already split the 0.011 that readable rows gained:

| loss, 16x8 glued | cost of one set of weights, real rows | the same, in code | difference |
|---|---|---|---|
| bidding / defending | 0.002 | 0.012 | 0.010 [0.008, 0.012] |
| leading / following | 0.010 | 0.008 | -0.002 [-0.004, 0.000] |

With separate weights, kept meaning gained only 0.001. So about 0.010 of the 0.011 is one common language serving two kin jobs, not what a unit already meant. W7 asks the same from a fresh start.

## Review before sealing
One fresh Opus reader read the essay and the first draft. It asked for the coded nets as a second baseline, one-job nets, ceilings on the same number of rows, an equivalence bound for W1, a primary prediction, t intervals, the pure profile and the swapped heads; all are here. It had made a crude version of the twin reading (8 random 16x8 nets: 0.38 for bidding, -0.08 for leading; ceilings 0.70, 0.64, 0.81, 0.34), so we knew roughly where the twin sits when we wrote W1 and W2. We had also seen one field twin's ceiling, from a test of the script.

## Second seal: a fresh batch for W1 (written after the first results, before these nets exist)
W1 came out −0.052 [−0.349, +0.244]: no verdict, the interval is too wide. So 40 fresh seeds (100 to 139), leading / following, plain 16x8 and their twins, judged **alone**, with the same bound.
- **X1.** Layer 2 votes, plain less twin: whole interval inside ±0.2.
- **X2.** Squared vote likeness, a unit's own pair less other units' pairs, in the plain nets: interval includes 0. (Squared, so that steadily *opposite* votes count as a relation too.)
Also one descriptive run, no prediction: one head at 128x64, 4 seeds, to see whether a shared head by itself parts leading and following units, as the wide field nets seem to.

## Third seal: the coded baseline on the same fresh seeds (written after the second batch, before these nets exist)
A second look by the same reader pointed out that the fresh batch beats the twin but was never held against coded nets, which our own plan asks for. So: coded, leading / following, 16x8, seeds 100 to 139, paired by seed.
- **C1.** Layer 2 votes, plain less coded: interval below 0.
- **C2.** Layer 2 squared votes (own pair less other units' pairs), plain less coded: interval above 0.
If neither holds, the opposition may be no more than what any net good at both jobs shows.

## Results
Means over seeds with 95% t intervals. Loss is counted above the best possible. Likeness is plain correlation for votes; for profiles, other units' pairs are taken off (times (n−1)/n, which shrinks narrow layer 1 scores by a sixteenth and layer 2 by an eighth).

### Likeness between the two jobs, layer 2, 16x8

| | votes | worth profile | pure profile | share of the work on both-job units |
|---|---|---|---|---|
| **leading / following**, plain | −0.03 [−0.22, 0.17] | 0.13 [0.06, 0.21] | 0.09 [0.03, 0.15] | 0.72 |
| twin | 0.03 [−0.15, 0.21] | 0.05 [0.00, 0.10] | −0.05 [−0.10, 0.00] | 0.63 |
| coded | 0.07 [−0.13, 0.27] | 0.07 [0.01, 0.14] | 0.04 [−0.01, 0.10] | 0.63 |
| one head | 0.88 [0.79, 0.97] | 0.25 [0.17, 0.34] | 0.22 [0.17, 0.27] | 0.49 |
| **bidding / defending**, plain | 0.99 [0.98, 0.99] | 0.28 [0.25, 0.30] | 0.24 [0.21, 0.26] | 0.87 |
| twin | 0.60 [0.48, 0.71] | 0.10 [0.07, 0.13] | 0.03 [0.00, 0.05] | 0.63 |
| coded | 0.32 [0.06, 0.58] | 0.10 [0.02, 0.18] | 0.07 [0.02, 0.11] | 0.62 |
| one head | 0.99 [0.99, 0.99] | 0.30 [0.27, 0.33] | 0.23 [0.19, 0.26] | 0.86 |
| only bidding, or only defending, learned | 0.99, 0.99 | 0.33, 0.26 | 0.25, 0.22 | 0.87, 0.86 |

The ceiling (one job read twice) is 0.92 to 1.00 for votes. For profiles it is only 0.2 to 0.4 in plain nets and 0.1 to 0.2 in twins, so profiles are noisy and a trained net has more room to score.

### The contrasts (plain less the other, paired by seed)

| | votes, layer 2 | votes, layer 1 | worth profile, layer 1 | pure profile, layer 1 | pure profile, layer 2 |
|---|---|---|---|---|---|
| leading / following, less twin | −0.05 [−0.35, 0.24] | −0.18 [−0.51, 0.16] | 0.12 [0.06, 0.18] | 0.04 [−0.03, 0.11] | 0.14 [0.06, 0.22] |
| less coded | −0.10 [−0.35, 0.15] | −0.19 [−0.57, 0.20] | 0.14 [0.07, 0.20] | 0.01 [−0.05, 0.07] | 0.05 [−0.01, 0.11] |
| 128x64, less twin | −0.03 [−0.18, 0.12] | −0.15 [−0.30, 0.00] | 0.18 [0.07, 0.29] | 0.23 [0.18, 0.28] | 0.23 [0.21, 0.26] |
| bidding / defending, less twin | 0.39 [0.28, 0.51] | 0.35 [0.13, 0.57] | 0.12 [0.06, 0.19] | 0.10 [0.05, 0.16] | 0.21 [0.18, 0.24] |
| less coded | 0.67 [0.41, 0.93] | 0.33 [0.18, 0.47] | 0.11 [0.06, 0.16] | 0.06 [0.02, 0.10] | 0.17 [0.14, 0.20] |
| 128x64, less twin | 0.30 [0.26, 0.34] | 0.18 [0.10, 0.25] | 0.08 [−0.01, 0.17] | 0.12 [0.07, 0.17] | 0.29 [0.27, 0.32] |

- The narrow layer 1 result for leading / following is mostly firing: with that regressed out it is gone. Nets that learned only leading, or only following, score as high there (0.24 and 0.30, against 0.17). So that likeness comes free with one job.
- **Doing both jobs does not make layer 1 more related, and may make it less.** Its pure profile is 0.11 and 0.14 in nets that learned one job, 0.02 in plain nets; plain less only-following is −0.13 [−0.23, −0.02].
- The wide layer 1 votes lean the *opposite* way in the two jobs (−0.21 [−0.30, −0.12]; the contrast with the twin touches 0). Not predicted.

### The fresh batch: 40 new seeds, leading / following
Plain nets and twins, 16x8, judged alone as sealed.

| | plain | twin | plain less twin |
|---|---|---|---|
| votes, layer 2 | **−0.13** [−0.20, −0.06] | 0.03 [−0.02, 0.09] | **−0.16** [−0.25, −0.07] |
| votes, layer 1 | −0.21 [−0.29, −0.13] | 0.01 [−0.05, 0.06] | −0.22 [−0.32, −0.11] |
| squared votes, own pair less other units' pairs, layer 2 | **0.08** [0.05, 0.11] | 0.01 [−0.01, 0.03] | |
| worth profile, layer 1 | 0.18 [0.16, 0.19] | | 0.09 [0.06, 0.11] |
| pure profile, layer 1 | 0.04 [0.02, 0.06] | | 0.025 [−0.003, 0.052] |
| pure profile, layer 2 | 0.08 [0.06, 0.09] | | 0.10 [0.08, 0.13] |
| share of the work on both-job units, layer 2 | 0.71 [0.68, 0.74] | 0.56 [0.53, 0.60] | |

- X1 and X2 both fail, in the same direction: there is a relation, and it is opposition. It varies a lot between nets (−0.59 to 0.43).
- **Which tiles?** (not sealed) The nets' own trained heads, without refitting, say the same: −0.12 [−0.19, −0.05]. Of that, −0.07 [−0.11, −0.03] comes from the six trumps below the double, −0.03 [−0.05, −0.01] from the other doubles, nothing from the rest. But units are not simply for trumps in one job and against them in the other: weighted by work, exactly half push trumps as a group the same way in both (0.50 [0.44, 0.56], chance). So we had no reason to give here; [[lem-why-votes-oppose-2026-12-27]] finds part of one.
- Nets that learned **only leading** lean opposite too (−0.29 [−0.42, −0.17] in layer 2, 8 seeds), though the following head fitted on them barely works (loss 0.295, against 0.328 with no head). Only following: 0.08 [−0.03, 0.20].
- **Mixed signs.** (after the review, not sealed; the nets' own heads) The mean hides units that vote alike and units that vote opposite. Squared likeness, own pair less other pairs: 0.14 [0.07, 0.22] in the first eight narrow nets, 0.25 [0.17, 0.33] at 128x64 where the mean is about 0, 0.05 [−0.05, 0.15] in the first eight coded nets.
- The work on both-job units is 0.71 against the twin's 0.56, but beyond what shuffled units give it is no more than the twin's (+0.002 [−0.047, 0.052]).
- **Against coded nets on the same 40 seeds** (third seal), where the two jobs share no readable language and the net is just as good (loss 0.000 [−0.001, 0.002] apart):

| layer 2 unless said | plain | coded | plain less coded |
|---|---|---|---|
| votes | −0.13 [−0.20, −0.06] | −0.02 [−0.08, 0.04] | **−0.11** [−0.20, −0.01] |
| squared votes, own pair less others | 0.08 [0.05, 0.11] | 0.01 [−0.01, 0.04] | **0.07** [0.03, 0.10] |
| pure profile | 0.08 [0.06, 0.09] | 0.01 [−0.01, 0.03] | 0.07 [0.04, 0.09] |
| pure profile, layer 1 | 0.04 [0.02, 0.06] | 0.00 [−0.02, 0.01] | 0.04 [0.02, 0.07] |
| work on both-job units | 0.71 | 0.65 | 0.06 [0.02, 0.11] |

  Both predictions hold, C1 narrowly. So the relation comes from reading both jobs in one language, not from being good at them. Our first read of these coded nets used the wrong seed's code; a loss 0.059 too high gave it away, and the numbers here are from the corrected read.

### How alike are the jobs, without looking at units?

| loss, plain 16x8 | own head | the other job's head | no head |
|---|---|---|---|
| bidding, defending | 0.181, 0.172 | 0.188, 0.176 | 0.356, 0.334 |
| leading, following | 0.160, 0.167 | 0.563, 1.327 | 0.349, 0.328 |

A bidding head reads defending almost perfectly. Those units can still see which side bid. In nets that learned one job, where that bit is dropped, the head carried over loses 0.189 on defending and 0.213 on bidding, against 0.168 and 0.175 for nets trained on them: small, not nothing. A leading head read on following rows is worse than no head at all. (Part of that is reach: a leading head never saw a trick in progress.)

### What is one common language worth?

| loss, 16x8, from a fresh start | bidding / defending | leading / following |
|---|---|---|
| one set of weights less a set for each job | 0.000 [−0.005, 0.006] | 0.008 [0.005, 0.011] |
| second job in code less readable | **0.013** [0.008, 0.017] | **0.001** [−0.001, 0.003] |
| one head less two | −0.003 [−0.007, 0.000] | 0.010 [0.006, 0.014] |

To a narrow net, leading and following might as well be written in two languages: scrambling one of them costs nothing we can see. For bidding and defending a common language is worth 0.013, about what the glued nets gave (0.011), with no earlier meaning to keep.

### The field nets (three seeds each, described only)

| layer 2, trained less twin, by seed | votes | pure profile | work on both-job units, trained and twin |
|---|---|---|---|
| leading / following, 16x8 | 0.63, 0.84, 1.15 | 0.31, 0.22, 0.14 | 0.47, 0.65 |
| leading / following, 128x64 | 0.94, 0.86, 0.92 | 0.44, 0.47, 0.36 | **0.19**, 0.54 |
| bidding / defending, 16x8 | 0.58, 0.27, 1.27 | 0.32, 0.30, 0.20 | 0.89, 0.51 |
| bidding / defending, 128x64 | 0.36, 0.34, 0.30 | 0.32, 0.41, 0.30 | 0.72, 0.56 |

Even with a new head for each job, units grown under one head vote alike. In the wide field nets the jobs have mostly parted: only 0.19 of layer 2's work sits on units serving both leading and following. A shared head does that by itself: at 128x64 (4 new seeds) one head leaves 0.24 [0.22, 0.26] there, two heads 0.42, a difference of −0.18 [−0.23, −0.13]. Our reading, not tested: a unit that can vote only one way serves two jobs badly when they want different votes, so with room the net gives each job its own units. Squeezed, one head costs 0.010 of loss; wide, 0.004 [0.001, 0.006].

### When does it come? (not sealed)
Bidding and defending, plain 16x8, layer 2 votes: 0.60 untrained, 0.58 [0.22, 0.94] at step 1,000, 0.98 at 10,000, 0.99 at the end. Leading and following: 0.03, −0.22, −0.30, −0.17 (at 30,000), −0.03, every interval reaching 0 or nearly.

### The sealed predictions

| | | |
|---|---|---|
| W1 leading / following votes no better than twin, inside ±0.2 | −0.05 [−0.35, 0.24]; room 0.97 | **no verdict**, interval too wide; see the fresh batch |
| W2 bidding / defending votes | +0.39 over twin, +0.67 over coded | holds |
| W3 leading / following worth profile, layer 1 | +0.12 and +0.14, both above 0 | holds, but it is mostly firing |
| W4 one head raises vote likeness | +0.91 [0.66, 1.16] | holds |
| W5 wide above narrow, layer 1 votes | +0.03 [−0.31, 0.37] | **fails** |
| W6 overlap larger for bidding | layer 1 +0.26 [0.11, 0.42]; layer 2 +0.13 [−0.05, 0.32] | in part (we had not said which layer) |
| W7 a common language | 0.013 for bidding, 0.001 for leading | holds |
| W8 both jobs draw votes together beyond one job | 0.000 and 0.001, all at 0.99 | **fails**: one job had already done it |
| X1 fresh batch: votes inside ±0.2 of the twin | −0.16 [−0.25, −0.07] | **fails**: opposite |
| X2 fresh batch: squared votes no more than other pairs | +0.08 [0.05, 0.11] | **fails**: a relation |
| C1 votes, plain less coded, below 0 | −0.11 [−0.20, −0.01] | holds, narrowly |
| C2 squared votes, plain less coded, above 0 | +0.07 [0.03, 0.10] | holds |

## What we make of it
- **Bidding and defending** fit the essay, but could hardly have failed: their heads are nearly interchangeable, so units that serve one serve the other.
- **For the essay: leading and following.** Even squeezed to 24 neurons, the pairing is not random. A unit's two uses are related beyond the twin and beyond an equally good coded net, in where they matter and in what they vote for. The relation is weak: −0.13 where bidding and defending have 0.99.
- **Against it, or not for it.** Most of what a unit does in one of the two is not explained by what it does in the other, by our measures. A squeezed net gains nothing we can see from leading and following sharing a language, and doing both does not make a unit's positions more alike than doing one. A gap in our measures comes before packing as the reason, but we have not closed it.
- The nearest thing in the essay is its small playground, where two tasks read the same units, each with its own weights.
- **For reading Lem.** One name can cover bidding and defending. For leading and following, name the position a unit marks, then read its two votes apart. In a one-head net like Zeb's, like votes in the two are forced by the head, so do not count them as a finding.

**Scope.** Small plain ReLU nets, no residuals or normalization, one position at a time, tiles named relative to trump, one teacher (Walt). Votes are average slopes and heads are fitted afterwards. Worth profiles are noisy.

**Review.** The reader who criticised the plan also checked this page against the code and outputs: no bug found, numbers right, eleven sentences too strong or missing something. All are repaired here, and it asked for the third seal. It is the same reader both times, so not a fresh pair of eyes, and nobody has reviewed the third seal's results or the wording that rests on them.

**Evidence:** `scratch/lem/whole-2026-12-27` on Jason's Mac (scripts, every checkpoint, reads, all three seals; `train.py` had a crash fixed after the first seal and before any training). The public upload waits on a Hugging Face login.
