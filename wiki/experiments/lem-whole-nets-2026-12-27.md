---
title: "Leading and following without glue: does one unit do related things in both jobs? (Lem)"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). Follows [[lem-lead-follow-2026-12-27]], where the nets were glued from halves.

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
| bidding / defending | 0.002 | 0.012 | 0.010 [0.009, 0.011] |
| leading / following | 0.010 | 0.008 | -0.002 [-0.004, -0.001] |

With separate weights, kept meaning gained only 0.001. So about 0.010 of the 0.011 is one common language serving two kin jobs, not what a unit already meant. W7 asks the same from a fresh start.

## Review before sealing
One fresh Opus reader read the essay and the first draft. It asked for the coded nets as a second baseline, one-job nets, ceilings on the same number of rows, an equivalence bound for W1, a primary prediction, t intervals, the pure profile and the swapped heads; all are here. It had made a crude version of the twin reading (8 random 16x8 nets: 0.38 for bidding, -0.08 for leading; ceilings 0.70, 0.64, 0.81, 0.34), so we knew roughly where the twin sits when we wrote W1 and W2. We had also seen one field twin's ceiling, from a test of the script.

## Second seal: a fresh batch for W1 (written after the first results, before these nets exist)
W1 came out −0.052 [−0.349, +0.244]: no verdict, the interval is too wide. So 40 fresh seeds (100 to 139), leading / following, plain 16x8 and their twins, judged **alone**, with the same bound.
- **X1.** Layer 2 votes, plain less twin: whole interval inside ±0.2.
- **X2.** Squared vote likeness, a unit's own pair less other units' pairs, in the plain nets: interval includes 0. (Squared, so that steadily *opposite* votes count as a relation too.)
Also one descriptive run, no prediction: one head at 128x64, 4 seeds, to see whether a shared head by itself parts leading and following units, as the wide field nets seem to.
