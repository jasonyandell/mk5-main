<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

# Interpreting a distilled imperfect-information player against an inspectable teacher

*Jason Yandell. Living draft, started 2026-10-16. CC0.*

> **The thesis under test (#193).** Cammarata's "already clean" [1]: a network's own neurons are
> mostly clean, and squeezed layers grow coarser, not mixed. On the field net, 24 neurons are cleaner
> than 192 against our concept list v2: 0.83 vs 0.61 in the first single-seed read, and, read raw with a
> play-count baseline over three seeds, 0.695 vs 0.542 (one seed pair reverses; untrained floors 0.375 and
> 0.276; #233). The essay predicts coarser, not cleaner, units, so this measures fit to our list, and whether
> the units are coarser or mixed is the live question (#231–#233). They carry 0.684 of the play's gap to the
> teacher (§7). The result looks
> impossible to a superposition prior. The paper tests it until it breaks or holds: #194–#200.
> Every result is scoped to this net, these inputs (one position, uniform beliefs, no
> player-behaviour history) and this vocabulary (Silas concept list v1 or v2). A unit we cannot
> name is "not named in list vN", a vocabulary or data gap before it is superposition (#202). We
> can say what we learned from this model, not all of 42, yet.

Every claim below links to the experiment page that measured it and to the evidence on
Hugging Face. Numbers carry their interval and their chance baseline. Sections marked
**[gap]** name a measurement that does not exist yet; the Gaps list at the end is the work
order (the Lem desk's, [`wiki/topics/lem-the-teacher.md`](../../wiki/topics/lem-the-teacher.md)).

## Abstract (draft)

Interpretability work on game-playing networks usually lacks ground truth for what the network
*should* represent. We study a small network distilled from a teacher whose computation is
explicit: Walt, an imperfect-information planner for Texas 42 that samples the worlds a seat
cannot tell apart, holds exact beliefs over them, and chooses one plan per information set. Its
vocabulary is executable: Silas, a typed relational language over those worlds, names the
game's concepts (the master, the boss trump, a seat's shown void, count on the table) and
computes exact posteriors. Every feature found in the student can therefore be checked against
what the teacher computes. On the shipped 192-neuron field net, three poles in five have one
main job in the teacher's vocabulary (0.597 [0.581, 0.608] of live poles; shuffled chance 0.000),
a reader with only the viewer's cards names most of them (0.758 detected; shifted null 0.124),
and the play nonetheless needs 165 of 192 neurons to match itself 95% of the time: clean units,
dense decision. Across nets trained on 5k, 50k and 250k deals the nameable share rises
(0.297, 0.519, 0.597) while the declaration detectors are present from the start and the play
stays dense. Retrained from scratch at 24 neurons, the net reads cleaner against our concept list
than at 192. Read raw with a play-count baseline over three seeds, it averages 0.695 against 0.542,
with one seed pair reversed and untrained floors of 0.375 and 0.276. It still closes 0.684 of the
gap from random play to the teacher. The essay predicts squeezed units grow *coarser*, not cleaner,
so this measures fit to the list. Whether the units are coarser or mixed is open: read by how they
grew, most broadened units sprouted or were born coarse, and someone downstream reads the union.
Our family-based statistics failed their own calibration and are withdrawn. Three later field-net
studies calibrate the instruments and separate target from mechanism: a hand-written boolean net of
named rules closes 0.74 of the random-to-shipped regret gap with zero forward passes and 0.82 with
26 budgeted passes (−0.55 marks per game in the arena), yet reads 0.360 clean against 0.378 for
random conjunctions and lets an unrelated-OR decoy pass as clean; a blind weight read with no data
passes 8 of 14 unseen predictions on real rows (3 in part, 3 missed), naming functional verbs the
noun audit missed; and a December re-test shows that an apparent missing "contract decided" gate was
Walt's lowest-tile tie-break on all 94,566 decided rows, whereas nets trained on `make` alone grow a
three-unit silencing gate in all three seeds and `make + margin` controls grow none. We set out the
belief probes, checkpoint studies and causal tests that an answer key makes possible.

## 1. The lab

- **The game.** Texas 42: 28 dominoes, four seats in two partnerships, seven tricks, a bid,
  a declaration (seven pip trumps, doubles trump, no trump). The suit algebra separates suit
  membership, following and trick order; count is five tiles (5-5, 6-4 worth ten; 5-0, 4-1,
  3-2 worth five). Rules: [`wiki/topics/rules-of-42.md`](../../wiki/topics/rules-of-42.md);
  algebra: [`wiki/topics/suit-algebra-spec.md`](../../wiki/topics/suit-algebra-spec.md).
- **Why it is a laboratory.** Small enough to be exact (a seat's fiber of hidden worlds is
  enumerable late in the hand; Silas counts 399,072,960 deals a bidder cannot tell apart at the
  auction and answers exact odds over them), rich enough to carry beliefs, partnership and the
  modeling of other seats. [`wiki/entities/silas.md`](../../wiki/entities/silas.md).
- **The fence.** No clairvoyant value, no perfect-information solve, enters a label, a target or
  a player. The teacher solves information states; a double-dummy value per world averaged over
  worlds is strategy fusion and is fenced by a repository-wide test.
  [`wiki/topics/strategy-fusion-fence.md`](../../wiki/topics/strategy-fusion-fence.md).

## 2. The inspectable teacher

Walt ([`wiki/entities/scenario-player.md`](../../wiki/entities/scenario-player.md)):

    Walt = R_live[ R_model[ U ] ]
    V(C) = max_a Σ_o V(C_{a,o})   at the seat's own turn
         = Σ_o V(C_o)             at another seat's turn

A seat holds a weighted set of scenarios, chooses one action across every scenario it cannot
tell apart, and lets its plan branch only where an observation separates them. The other seats
are the same construction one rung down; the bottom rung is a field (random legal play, or a
learned field net). Everything the teacher computes is inspectable: the sampled worlds and their
weights, the per-world outcome of every legal move (the *splat*), the chosen plan. Walt beats the
oracle's expected value E[Q] at play, +0.74 marks per game (2026-10-10), without consulting it.

Silas supplies the vocabulary and exact beliefs: a query returns the answer tuples that hold in
each hidden world consistent with a seat's information; a belief is an exact measure over those
worlds; a policy may read the viewer's information only (a rule that reads a hidden hand does not
compile). The book's concepts (Roberson, *Winning 42*) are written in it
([`silas/lib/book.silas`](../../silas/lib/book.silas)). The book is the authority on reasons
([`wiki/topics/book-authority.md`](../../wiki/topics/book-authority.md)).

## 3. The students

- **Now: the field net.** `zeb/net/margin_d250k_h128x64.fnet`, a 343-input integer MLP with
  hidden layers of 128 and 64 (192 neurons, 384 poles), trained on 250,000 poured deals to
  reproduce the teacher's move distribution at the modeled seats (softmax of the teacher's
  per-move mean points margin, τ = 2). Its inputs are the viewer's information only: hand, tiles
  gone, the open trick by relative seat, shown voids, where the count sits, side, position in the
  trick, points needed. It plays the modeled seats inside Zeb, the shipped player. Note the target
  split: Walt plans under `make` (probability of making the contract, breaking ties by lowest tile
  id), while the shipped field net trains on `margin` (points), a difference that governs behavior
  once the contract is decided or one point short (§7c).
  Training lane: `scenario/field_train.py`; data: [texas-42-zeb-pour-250k](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-pour-250k).
- **Hand-written baseline.** `lem/handnet.py` compiles named boolean rules into the same integer
  field-v2 format (100 × 85 with zero forward passes; 150 × 124 after 26 budgeted passes), with no
  gradient, giving an inspectable ground-truth net to calibrate both play and the audit (§7a).
- **Later: Lem's nets.** A transformer over the information state predicting every seat's
  next play (the model of others) and the teacher's value, trained from a league of mixed tables
  (#178, #182). **[gap]**

## 4. Concept audit against the teacher's vocabulary

Pre-registered before any pole was scored; [`wiki/experiments/lem-field-net-audit-2026-10-15.md`](../../wiki/experiments/lem-field-net-audit-2026-10-15.md);
evidence [`lem/field-net-audit-2026-10-15`](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-10/tree/0982f55bd74a92d6819cf29e2fe7f309e998dab5/lem/field-net-audit-2026-10-15).

- Sample: the trainer's own held-out rows, 434,535 positions the net never trained on.
- Labels: 48 yes/no Silas queries over the viewer's frame, each evaluated on a belief that
  resolves no hidden tile (a query reading a hidden hand is refused), plus the 343 raw inputs as
  the trivial baseline. A pole's label is the concept of highest precision on its top 1% of
  rows; clean means precision ≥ 0.9.
- **Result.** 222 of 372 live poles clean, **0.597 [0.581, 0.608]** (row Wilson envelope, about 1.17× too narrow in SE by the split-half A/A of #191, which replicates the share at 0.594 / 0.599 on disjoint deal halves); shuffled-label chance
  **0.000**. 122 by a Silas concept (where the seat sits in the trick 60, partner winning 10, no
  trump held 10, trump led 6, the boss trump 3, three-plus trumps 5, voids 10, count 7), 100 by
  a raw input, of which 43 are **declaration detectors**: the net spends an eighth of its live
  poles knowing which pip is trump, a concept the sealed list had no word for. 12 of the 64
  second-layer neurons never fire.
- **A cheap reader agrees.** A language model shown 12 of a pole's top cards (viewer's
  information only) names the pole and then marks 20 held-out cards: 282 of 372 poles detected
  (0.758; mean balanced accuracy 0.843; chance 0.5) against 46 (0.124) when handed another
  pole's description.
- **Against the teacher's ladder.** The teacher's vocabulary has a ladder: the trump double, the
  highest unplayed trump, the master of any suit. In the student every "master" pole is a trump
  master: on the three boss-trump poles the precision of `holds-master` and `holds-trump` is
  1.00; no live pole has `holds-master` ≥ 0.9 with `no-trump-held` ≥ 0.5 (nearest 0.70 / 0.28).
  The trick-position poles are conjunctions: three "lead" poles carry `no-trump-held` at 1.00,
  "last" poles carry `safe-trick` or `winner-cannot-be-beaten`. Read-outs:
  `audit/reads.md` in the evidence.
- Predictions on record before the run: the clean share (0.3–0.6) landed inside at the top; the
  reader's detection (0.5–0.8; null about 0.1) landed inside; the layer prediction did not hold;
  the knee prediction (40–120) was wrong.
- **Instrument calibration (later).** On a hand-written net built entirely from named rules, this
  same audit reads 0.360 clean (below random conjunctions at 0.378) and calls an unrelated-OR decoy
  clean (§7a), while a blind weight read recovers functional verbs that the audit's noun labels
  miss (§7b).

## 4b. Where the student strays from the teacher

([`lem-fidelity-by-concept-2026-10-16`](../../wiki/experiments/lem-fidelity-by-concept-2026-10-16.md),
pre-registered.) The student's regret under the teacher's plan is 0.0084 [0.0083, 0.0086] make
probability over 434,535 held-out positions, and the top decile of positions carries 0.825 of
it. It sits where the decision is open: on lead (0.0102), as the bidder with the contract within
ten points (0.0101), holding five-count tiles (0.0098); it is lowest where the trick is already
decided (safe trick 0.0054, winner cannot be beaten 0.0066, count on the trick 0.0066) and zero
once the bid is made or set (where all legal moves tie in Walt's `q`, so Walt falls back to its
lowest-tile tie-break while the shipped net keeps following its points target; §7c). It grows with
how much the teacher cares: 0.0008 where the teacher's best two moves tie, 0.0214 where they differ
by more than 0.1. The lead is both the student's best-labelled region (32 clean `lead` poles) and
its least faithful: a legible unit is not an accurate one. It is also where hand-written book rules
lose the most ground to the trained net (§7a).

## 5. Belief probes

The teacher's belief at a position is exact and computable: for every hidden tile and seat,
P(seat holds tile | the viewer's information), under the uniform fiber and under the field's
posterior. The question: does the student encode it? Linear probes from each hidden layer to
the teacher's posterior, scored against the prior that counting alone gives (the uniform fiber
marginal), on the audit sample; then the same for the book's reads (a seat shown void, a seat
that must hold the master). This is the measurement an answer key makes possible.

**First result** ([`lem-belief-probe-2026-10-16`](../../wiki/experiments/lem-belief-probe-2026-10-16.md),
pre-registered): on 20,000 held-out rows from deals disjoint from the fit, the raw input bits
recover **0.79** (R²) of what the voids tell the teacher's posterior, the first hidden layer
**0.24**, the second **0.04** (deal-clustered 95% bands of about ±0.004, ±0.007 and ±0.003; the reverse split gives 0.78, 0.20, 0.02); shuffled targets give 0 (−0.02 to 0.00). The field net's inputs
carry the teacher's belief and its hidden layers discard most of it on the way to a move: the
student plays without a readable belief over who holds what. Without the input baseline the
first layer's 0.24 would have read as "the net represents the posterior"; with it, it reads as
compression. Next arms: the field's posterior from reading plays as the target, Lem's nets, and
a nonlinear probe as an upper bound.

## 6. Concept formation across data and checkpoints

Exploratory, not pre-registered ([`§ Exploratory`](../../wiki/experiments/lem-field-net-audit-2026-10-15.md),
evidence `series/`): the same sample and labels read against the three published nets of this
architecture, one net per size.

| deals | live | clean share | by Silas | by raw feature (declaration) | not named in v1 | dead | knee |
|---:|---:|---|---:|---:|---:|---:|---:|
| 5,000 | 384 | 0.297 [0.273, 0.333] | 30 | 84 (68) | 35 | 0 | 176 |
| 50,000 | 378 | 0.519 [0.505, 0.553] | 104 | 92 (71) | 20 | 6 | 170 |
| 250,000 | 372 | 0.597 [0.581, 0.608] | 122 | 100 (69) | 14 | 12 | 165 |

With more data the nameable concepts rise and the units list v1 cannot name fall; the declaration is learned
first and stays; the play stays dense. This is a snapshot per size, not checkpoint evidence, and
shows no branching. Checkpointed retraining and a width family are the registered next step
**[gap]** (Cammarata's recursive-generalization hypothesis predicts concepts that extend along
their facets; [`wiki/topics/recursive-generalization.md`](../../wiki/topics/recursive-generalization.md)).

## 7. The feature-count curve

Greedy forward selection of neurons, fidelity = share of rows on which the reduced net picks the
whole net's tile (20,000 fit rows, 20,000 eval rows): bias-only play 0.389; k = 20 for half;
k = 155 for 0.9; **k = 165 of 192 for 0.95**; random 128 neurons give 0.582. So far the answer to
"is there a small set of features that covers 42?" is no, at the level of this net's play, while
its units are individually legible. The curve on nets that grow is the falsifiable form of the
question (stage 4).

**The squeeze** (G2's pilot, registered at [`wiki/experiments/lem-squeeze-2026-10-16.md`](../../wiki/experiments/lem-squeeze-2026-10-16.md)).
A pruned curve overstates what is needed; a net trained at width k is the honest point. Nets
retrained from scratch at 128×64, 32×16, 16×8, 8×4 and 128×8 test the essay's squeeze [1]: narrow
neurons should cover coarser families of the teacher's concepts, not unrelated mixtures. Under a
fine label a coarse neuron scores partial, so the test is whether a pole's best two-concept union
lies within one concept family more often than random families give. **Result:** narrow nets read cleaner
against the list (see the re-reads below; the family test itself was withdrawn, #200). The clean share is 0.610 at 192 neurons and 0.833 at 24 (three seeds 0.65–0.83). Where
units broaden, they broaden within a family, chiefly one coarse unit, "late in the trick". 24
neurons close 0.684 of the gap from random play to the teacher (192 neurons: 0.804; 12: 0.615).
A small clean vocabulary, the trick in front of the mover, carries most of the play. **Formation**
([`wiki/experiments/lem-formation-2026-10-17.md`](../../wiki/experiments/lem-formation-2026-10-17.md),
#194): across 15 in-run checkpoints, 0.82 of the wide net's clean units end in the concept family
they first became clean in (null 0.28). Position and trick units form first, and count and mastery
later. An untrained net already scores 0.15–0.28 clean, the honest floor for every clean share. **The width tree**
([`wiki/experiments/lem-width-tree-2026-10-17.md`](../../wiki/experiments/lem-width-tree-2026-10-17.md),
#195): a narrow unit's closest counterparts in a wide net trained from scratch come from its own
concept family at 2.4–2.9 times the random-family rate. The coarse unit spreads along one
concept's facets (the wide net has 47 `last` units), not into its sibling seats. *Correction (#200, #229; this also covers every "family kept" figure, which is mostly the same label persisting under a
continuity-blind null):* the
family nulls behind this and the squeeze's family test permute family labels, and untrained nets beat
them too (a sharper statistic scores untrained 0.583 against 0.5), so both family claims await a check
against untrained twins. **The drop-out order**
([`wiki/experiments/lem-dropout-order-2026-10-17.md`](../../wiki/experiments/lem-dropout-order-2026-10-17.md),
#196): three seeds at seven widths, each with its untrained floor. Narrower nets are cleaner down
to 12 neurons (means 0.633 at 192, 0.759 at 24, 0.735 at 12; floors 0.17–0.23; wide seeds
within 0.06). The concepts give out in order. The last words are the mover's place in the trick
(`lead`, the coarse `late`). Before them go the trick in front of the mover and the mover's trump,
then count and trump on the table, then whether the winner can be beaten. Mastery outside trump
and the setters' voids need 136 neurons. Two neurons close only 0.28 of the gap. Two of three
six-neuron nets failed to learn the play, and their units fell to the floor with it. **Naming** ([`wiki/experiments/lem-naming-2026-10-17.md`](../../wiki/experiments/lem-naming-2026-10-17.md),
#197): with concept list v2 and Haiku readers, 201 of the 210 live units of the 12- and 24-neuron
nets have a name, and readers detect 0.80–0.87 of the units the list cannot name (null 0.13). Of the
nine named by neither, seven of the eight that got a reader description describe who is winning the
trick together with where the mover sits: a gap in the list, not in the inputs. The list's size moves the floor: an untrained net scores 0.11–0.23
clean under the 48 concepts of v1 and 0.28–0.39 under the 70 of v2, while trained nets barely move.
Every clean share is quoted against the floor for its own list. **Causal** ([`wiki/experiments/lem-causal-2026-10-17.md`](../../wiki/experiments/lem-causal-2026-10-17.md),
#198): switching off a named unit of a 24-neuron net makes the play worse where its concept holds
(45 of 45 units). The median rise in teacher regret is 0.0093 there and 0.0037 elsewhere, and among
rows where the unit fires either way, the move changes more often inside the concept for 39 of 45.
The unit's own concept separates the effect better than a random other concept for 33 of 40
(median in/out ratio 1.49 against 0.94). A clamp
at the 99th percentile changes 46% of all moves and cannot show steering. Adding a matched dose
(k·σ) barely separates inside from outside: 0.60–0.64 of `+` poles, below chance for `−` poles. Compared
within the play count and against random units on the same rows (#205), steering cost is still at
chance (0.41–0.54; pooled median −0.0001). Ablation is the evidence of use; steering read by cost
adds nothing for or against.

**The first transformer**
([`wiki/experiments/lem-gus-formation-2026-10-20.md`](../../wiki/experiments/lem-gus-formation-2026-10-20.md),
#194 on Gus). Gus is a two-block GPT that sees a seat's hand and the public play. Read with the same
audit across 15 checkpoints of its own run, it exposes a limit of the instrument. Untrained Gus units
score 0.91–0.94 clean, nearly all by the mover's seat in the trick, because a transformer's decision
token reads its position and the play count fixes the seat. Against that floor trained Gus (0.517)
reads lower, so the clean share is not comparable across architectures until it conditions on
position (#226). Within the run, training dissolves the free units (0.29 by step 5,000) and builds
units named by the declaration, the contract and the count (0.52–0.54). They keep their concept
family as they form, 0.825 against a 0.291 null, as the field net's did (0.82 against 0.28). **Conditioned
on the play count**
([`wiki/experiments/lem-conditioned-audit-2026-10-20.md`](../../wiki/experiments/lem-conditioned-audit-2026-10-20.md),
#226), each unit is z-scored within each play count before its top 1% is read. The untrained floors
fall to near zero (Gus 0.014; field net 0.077). Trained Gus reads 0.275 and the trained 128×64 field
net 0.406, on different rows. Gus's units keep their family as they form, 0.981 against 0.266. The
field net carried position too: about a third of its unconditioned share, and most of its 0.31 floor.
Comparisons made under one instrument (squeeze, drop-out, naming) stand, but their absolute shares
overstated what units name beyond position. *Superseded (#233):* the conditioned read amplified noise where a unit is nearly silent. Raw
activations with a play-count baseline in the labeller replace it, and the numbers under that read
are in the abstract and [`wiki/experiments/lem-fixed-conditioning-2026-10-20.md`](../../wiki/experiments/lem-fixed-conditioning-2026-10-20.md).
The conditioned figures in this paragraph and the next are kept as history. Re-read conditioned
([`wiki/experiments/lem-squeeze-conditioned-2026-10-20.md`](../../wiki/experiments/lem-squeeze-conditioned-2026-10-20.md),
#227), the squeeze holds: 24 neurons are cleaner than 192 (0.549 against 0.406, three seeds; floors
0.014 and 0.077). Below 12 neurons the units do the play count's own job, the mover's place in the
trick, which a read conditioned on the play count cannot credit by construction. The last words
beyond position are the mover's trump. On pour A, with every declaration
([`wiki/experiments/lem-squeeze-pour-a-2026-10-20.md`](../../wiki/experiments/lem-squeeze-pour-a-2026-10-20.md),
#199), the squeeze holds (conditioned 0.504 at 192 neurons, 0.626 at 24, 0.677 at 12), and doubles
trump is the declaration a narrow net keeps: `trump-is-doubles` survives to 12 neurons after every
pip trump is gone. No trump never gets a clean unit.

**The words need data**
([`wiki/experiments/lem-overbake-units-2026-10-20.md`](../../wiki/experiments/lem-overbake-units-2026-10-20.md),
#207). The same architecture trained on 3,988 deals agrees with the recorded move on 0.53 of held-out
decisions at its validation best, yet its units stay at the untrained floor, conditioned (0.034
against 0.014). Training past the best memorizes: agreement falls to 0.43, and the words never form.
Gus on 500,000 deals formed them after about 10,000 steps. Play can be learned to a fair level without
nameable units; the units come with data. With one initialization and three amounts of data
([`wiki/experiments/lem-words-need-data-2026-10-20.md`](../../wiki/experiments/lem-words-need-data-2026-10-20.md),
#228), the conditioned share at step 20,000 is 0.019 on 4,000 deals, 0.173 on 50,000 and 0.237 on
500,000, and the 50,000-deal net's units keep their family as they form (0.978 against 0.233).

**Coarse or mixed, read by origin**
([`wiki/experiments/lem-unit-origin-2026-10-20.md`](../../wiki/experiments/lem-unit-origin-2026-10-20.md),
#231; reviewed twice against the essay's full text before sealing). For each broadened unit, its
own training checkpoints show how its second concept arrived. At 16×8, 16 of 21 resolved units
sprouted it or were born coarse, and 24 of 27 have a layer-2 reader of the union. At 128×64, 248 of
271 did. Two units, both starting from `lead`, pass three of the four parts of the sealed refutation
clause; the observer checks are #232.

## 7a. A hand-written field net and instrument calibration

Pre-registered ([`wiki/experiments/lem-hand-written-field-net-2026-11-02.md`](../../wiki/experiments/lem-hand-written-field-net-2026-11-02.md);
evidence [`lem/hand-written-field-net-2026-11-02`](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-11/tree/7b3ddc3ae095f0bf09abad72bb91f360dfd0ff03/lem/hand-written-field-net-2026-11-02)).
Following Takehi et al.'s weight-space programming protocol [2], `lem/handnet.py` compiles named
boolean rules from *Winning 42* directly into integer field-v2 weights with no gradient: layer 1
reads table facts (each unit 0 or 1), layer 2 states conjunction rules, and output weights rank
tiles by priority, bit-identical in `scenario/core/src/field.rs`. Two arms were frozen on an
86,495-row dev split before grading on the 434,535 held-out rows: a **zero-pass** arm (100 × 85,
written from the layout and book alone before any forward pass) and a **budgeted** arm (150 × 124,
26 forward passes over 18 distinct candidates).

- **Fidelity to Walt (G1).** On the 434,535 held-out rows (deal-bootstrap 95% intervals): random
  legal play 0.0413 [0.0410, 0.0417]; untrained 165 × 124 twin 0.0434 [0.0430, 0.0438]; **hand,
  zero passes** 0.0170 [0.0168, 0.0172] (closing **0.74** of the random-to-shipped gap); **hand,
  budgeted** 0.0143 [0.0141, 0.0145] (closing **0.82** of the gap); shipped 128 × 64 net 0.0084
  [0.0083, 0.0086] (1.7× lower regret); trained 165 × 124 twin 0.0076 [0.0075, 0.0077]. The
  budgeted hand net matches Walt's exact tile as often as the shipped net (0.535 vs 0.533) but
  trails on zero-regret agreement (0.700 vs 0.754; trained twin 0.764). Its excess regret over the
  shipped net is largest on the lead (0.0073: 0.0175 vs 0.0102), matching §4b's finding that the
  lead is where soft trade-offs matter most.
- **Arena cost (G2).** Seated inside Zeb (`walt:k0,n512,f=16`, heuristic bidding, 384 games in 192
  mirrored pairs to 7 marks; chance 0, MDE 0.31), the budgeted hand field loses **−0.55 marks per
  game [−0.76, −0.34]** against the shipped field, winning 167 of 384 games (0.435). Field fidelity
  moves Zeb's marks.
- **Instrument calibration (G3).** Audited raw with the play-count baseline against list v2 (#233),
  the all-rules hand net (with three unconsumed decoy units) scores **0.360** clean of live poles
  (195 of 542; rows permuted 0.356, 193 of 542), below a structure-matched random conjunction net
  at **0.378** (163 of 431) and barely above the untrained 165 × 124 twin at **0.320** (185 of 578),
  beside the trained 128 × 64 net's 0.542 (floor 0.276). Exact `+`-pole recovery is 0.35 (12 of
  34; mostly synonyms or base-rate-capped concepts) and rises to 0.59 (20 of 34) with the on/off
  column (#236). Of 188 live per-tile rules that v2 has no word for, 0.20 are called clean by a
  facet or raw bit; across all 273 live `+` units, 0.21 are called clean outside the key (0.61 of
  clean `+` poles). Crucially, the **unrelated-OR decoy** (`partner-winning` OR `trump-is-fives`)
  passed as clean `partner-winning` at precision 1.000 because only its stronger half filled the
  top 1%; the on/off column exposed `trump-is-fives`. For the paper's existing claims, this cuts
  both ways: a low clean share is weak evidence of mixing (an all-rules net with missing per-tile
  vocabulary scores 0.360), and a clean top-1% label is weak evidence against packing in a weaker
  branch. Scope: saturated boolean detectors on list v2; trained units are graded dials, so this
  calibrates the audit's blind spots rather than refuting the trained shares.
- **Voids (exploratory).** Zeroing the shipped net's void input block changes 8.6% of moves across
  all 434,535 rows and 12.8% of the 271,356 rows (62.4%) where a void is shown, raising regret from
  0.0084 to 0.0091 overall (0.0090 to 0.0100 where shown). The shipped net uses voids modestly; the
  hand net reads none.

## 7b. A blind weight read of the shipped net

Pre-registered ([`wiki/experiments/lem-blind-read-2026-11-03.md`](../../wiki/experiments/lem-blind-read-2026-11-03.md);
evidence [`lem/blind-read-2026-11-03`](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-11/tree/37e3bacc76c6343d077922fb6f27dd1c4ddd3d1b/lem/blind-read-2026-11-03)).
A cloud Claude session (Opus 5.5) with no memory, instructions, or web access was handed only
`net.npz` for `zeb/net/margin_d250k_h128x64.fnet` (an earlier contaminated local read was
discarded). In Round 1 (arithmetic alone) it recovered Texas 42, the tile indexing, the five count
tiles, the trump-to-sixes relabel, and the trick blocks by seat. In Round 2 (given the input block
layout and contract), it built its own 42 simulator (84,000 states, 20% random play, every bid 30),
named all 192 units, and proposed five headline circuits.

Graded on the 434,535 held-out rows (25,000 deals; 95% deal-bootstrap intervals; untrained floor
from three 128 × 64 zero-epoch twins), **8 of 14 unseen predictions held, 3 held in part, and 3
missed**, with all five headline circuits surviving in their main claim:

- **Lead/follow switch (P1, held).** Ablating follow units {L1 53, L1 70} on follow rows raises
  lead-head {L2 45, 63, 57, 15} on-rate from 0.0002 to 0.071 and changes 14.5% of moves (L1 53
  rank 1 of 128). Ablating L1 57 on lead rows raises follow-head {L2 40, 6, 3} on-rate from 0.0014
  to 0.185 and changes 21.6% of moves (rank 1 of 128).
- **Count smearing (P2a–P2b, held).** In last seat with legal count and non-count tiles, the
  count-minus-non-count score gap is +7.85M [7.72M, 7.98M] on partner's trick (10,204 rows) and
  −5.74M [−5.85M, −5.63M] on an opponent's trick (36,893 rows). The count-play rate difference
  (partner minus opponent) is 0.645 [0.637, 0.653] against 0.014 for random play and −0.03 to +0.02
  for the untrained twins.
- **Trump-exhaustion gate (P3, in part / held).** L1 60 tracks trumps gone at r = 0.866 (twins'
  best 0.56–0.70). On "lead, trump out" (34,753 rows), ablating {L1 13, 60, 125} together raises
  trump leads by +0.137 [0.132, 0.141], above 99% of 200 random triples (p95 +0.070) and nearly
  double L1 60 alone (+0.071, rank 2): three units with different on-rates (0.18, 0.26, 0.90) share
  one job.
- **Second-best-trump hold-back (P4, in part / held).** L1 39 fires when holding 6-5 with 6-6 out
  (on-rate 0.996, mean dose 711 on 25,994 rows) and drops 19× in dose once 6-6 is gone (on-rate
  0.277, mean dose 38 on 32,217 rows). Ablating it with 6-6 out raises 6-5 play by +0.121 [0.115,
  0.128] (rank 1 of 128); forcing it on after 6-6 falls lowers 6-5 play by −0.033 [−0.037, −0.029].
- **Block-ablation ranking (P5, held).** Replacing the count block with another declaration's
  layout and zeroing each other block changes 36.3% (count), 27.7% (gone), 17.9% (winning), 13.3%
  (need), 11.9% (slack), 8.6% (void) and 3.2% (side) of moves—Spearman ρ = 0.964 against the
  reader's ranking (untrained twins put `winning` last at 4–5%).
- **Misses and two-pole checks (P2c, P6.5, P7, P8).** Three unseen predictions missed: count-block
  swaps touch a count slot on only 0.651 of changed moves against 0.563 chance (P6.5, showing the
  count block drives non-count choices too); the net plays 6-6 *more* than Walt rather than less
  (P7: 0.447 vs 0.370 on 46,755 legal rows; 0.594 vs 0.452 on 17,529 leads—a simulator artifact);
  and the count gap on partner's trick grew 20% [16%, 24%] when thermometer-decided instead of
  flattening (P2c, resolved in §7c). Of the reader's five "packs two things" candidates (P8: L1 14,
  1, 3, 5, 106), two (14, 1) read as two-pole gates, two (5, 106) as one shared pattern, and one
  (L1 3) remains unnamed.

This grades the reader and our instruments, not the already-clean thesis. Against §4's audit, it
sharpens the lesson of §7a: the audit labelled L1 39 "holds 6-5" and L1 60 "partner-out-of-trump"
(nouns), whereas the blind reader's verbs ("hold back 6-5 under a live 6-6", "shut trump leads")
predicted ablation effects ranked first for L1 39 and second for L1 60. Circuits 1–5 were the reader's own pick; blind-maximum tests and a
seeded random sample of the 192 names are parked as open follow-ups (#260).

## 7c. The decided-gate correction and target dependence

Pre-registered ([`wiki/experiments/lem-decided-gate-2026-12-25.md`](../../wiki/experiments/lem-decided-gate-2026-12-25.md);
evidence [`lem/decided-gate-2026-12-25`](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-11/tree/main/lem/decided-gate-2026-12-25)).
A post-hoc breakdown of P2c in §7b saw Walt feed count on partner's trick 0.706 undecided (7,849
rows) vs 0.360 thermometer-decided (2,355 rows), while the shipped net fed 0.841 vs 0.887, and
filed the gap as a "contract decided" gate the net failed to learn. The December re-test showed
that explanation was ours, not the net's:

- **Walt's lowest-tile tie-break (Part A).** On all **94,566 of 94,566** true-decided rows (Silas
  `made` or `set`), every legal move ties in Walt's `q`, and Walt plays his lowest legal tile id
  (`Config.tie = "lowest"`) in 94,566 of 94,566 rows. On true-decided partner's trick (1,858 rows),
  Walt's 0.3595 count rate is identically the rate at which the lowest legal tile happens to be a
  count tile (0.3595). Meanwhile the shipped net was trained on `margin` (mean points under random
  play after the decision), where the points teacher still feeds count on 0.842 of true-decided
  partner's-trick rows (net 0.890, net − points +0.048 [0.037, 0.061]; live 0.811 vs 0.841, +0.030
  [0.024, 0.036]). Off the ties on live partner's trick (5,751 rows where `q` separates count from
  non-count; 27% = 2,098 of 7,849 live rows tie), net and Walt choose the same side in 0.892 of
  rows, though the net still feeds +0.074 [0.067, 0.082] more. Where the two goals genuinely part
  is **one point short**—covered by an empty 2-point `need`/`slack` thermometer even though the
  contract is still live: on partner's trick where `q` separates count (242 rows), Walt feeds count
  0.417, the points teacher 0.843, and the shipped net 0.926.
- **Make-only training grows the gate (Part B).** Keeping the trainer, rows, 128 × 64 width, 60
  epochs and seeds 0–2 fixed, changing only the utility `U` to `make` (`42 × P(make)`, flat after
  the decision) makes all three seeds go quiet on true-decided rows. Measured by `S` (total
  variation distance of `softmax(scores)` from uniform, on 91,972 matched decided rows; 2,594
  dropped with no live stratum), the `make` nets score **0.011, 0.011, 0.009** (target 0; own
  matched live `S` 0.240, 0.228, 0.232; untrained twins 0.06–0.09 on both), and their decided count
  gap on partner's trick collapses to **0.004, 0.001, −0.002** of live. Neither the `margin` nets
  (decided `S` 0.299, 0.306, 0.302 against target 0.385) nor the **`make + margin` controls**
  (which add `make` while live and equal `margin` after the decision: decided `S` 0.305, 0.313,
  0.303, within 0.007 of `margin` seed by seed) grow any gate.
- **Three-unit mechanism and formation.** Forcing the single best layer-1 unit to its decided mean
  on live rows removes **0.78, 0.82, 0.75** of `(live S − decided S)` on the held-out deal half.
  Post-hoc, the same three unit jobs appear in every make seed: *over, fours trump* (L1 112/69/71),
  *over, fives trump* (L1 71/113/26), and *over, any trump* (L1 62/7/1). Each writes negative
  weights to 58–64 of the 64 layer-2 units, shutting layer 2 down; zeroing all three on decided
  rows restores `S` to 0.14–0.15 (57–65% of the silence). Across checkpoints the gate forms in
  place: decided `S` never rises above its untrained 0.09, sharpening to 0.03 after epoch 1 and
  0.01 after epoch 40. On one-point-short rows, `S` falls further short of its target when total
  points banked is even than odd (+0.010, +0.011, +0.014 across the three seeds, all intervals
  clear of 0), matching the parity limit of the 2-point thermometers plus tiles gone.
- **Fidelity and arena (Part C).** On held-out make regret, `make + margin` beats `margin` in all
  three seeds by **−0.0007, −0.0009, −0.0007** (0.0074–0.0075 vs 0.0081–0.0084; `make` alone
  0.0077–0.0079), about a tenth of 0.008. In the arena (seed-0 nets, 384 games in 192 mirrored
  pairs each; MDE 0.27–0.28), neither differs detectably from `margin`: `make + margin` +0.11 marks
  per game [−0.09, +0.29] (199 of 384 wins), `make` +0.09 [−0.11, +0.28] (195 of 384).

For the paper as a whole, §7c adds a discipline to §4–§7: an absent unit or gate is a fact about
the training target before it is a fact about the net. Score a student against its own target, off
the ties, before calling a gap a failure to learn.

## 8. Models of others **[gap]**

The book's lessons assume opponents who model you, partners who read a system, fallible
opponents, a styled field ([`wiki/topics/book-assumptions.md`](../../wiki/topics/book-assumptions.md)).
The first measured case where the right strategy depends on who you face: against a Demon that
contests point bids, Zeb 0.4.1's refit wins 57.0% [53.1, 60.9] of games where 0.4.0 won 32.6%
[28.9, 36.1] on the same seeds, and gives back about 3 points against a table that passes
([`rematch-zeb-041-vs-demon-2026-10-15`](../../wiki/experiments/rematch-zeb-041-vs-demon-2026-10-15.md)).
A hand-tuned constant per opponent type does not scale; a net that infers the table in context
is the scalable form. The league (#182): mixed-partner self-play with hand-written Silas and
language-model seats as the bootstrap, partners drawn from the population too, a payoff matrix
with Nash-averaged ratings so cycles stay visible. The interpretability question: do
table-type units form, and do they read what the teacher's posterior over policies would read?

## 9. Honest limits

- One contract in every pour so far (seat 0 bids 30); pip trumps only in the shipped net (pour A,
  all nine playable declarations, is running: [`lem-pour-a-2026-10-16`](../../wiki/experiments/lem-pour-a-2026-10-16.md)).
- Precision on top activations is correlation, not use. We now have single- and multi-unit
  ablations and dose swaps (#198, §7b, §7c), but no per-concept activation patching yet, and the
  blind read's five circuits were hand-picked rather than sampled from all 192 units (#260).
- "Clean" is relative to a list and blind to weak branches: on a hand-written net of named boolean
  rules, the audit reads 0.360 clean (below random conjunctions at 0.378) and passes an
  unrelated-OR decoy as clean (§7a). An unnamed unit is a gap in the list before it is a mixture,
  and a clean top-1% label does not rule out packing in a weaker branch.
- Student-vs-teacher discrepancies depend on the training target and tie-breaks: Walt breaks `make`
  ties by lowest tile id, while the shipped field net trains on `margin` (§7c).
- The inputs are one position against uniform beliefs: no bidding history, no record of how
  a seat has played, no model of the table. A unit computing something those inputs cannot show
  would read as unnamed here (#202), as the essay's comma neuron read as mixed until a longer
  context showed it tracked Colorado.
- One net per data size; no seeds; the series is exploratory.
- The reader is a language model; its agreement with the exact label is read, not scored.
- The teacher is a finite-budget planner, not an optimum; fidelity to the teacher is not
  strength, and strength is measured separately on the ladder.

## Gaps: the work order

| # | measurement the paper needs | status |
|---|---|---|
| G1 | **Belief probes**: linear probes from hidden activations to the teacher's exact posterior P(seat holds tile), against the counting prior; then the book's reads | first arm done (play-only, linear): inputs 0.79, a1 0.24, a2 0.04; next arms: the reading posterior, Lem's nets, a nonlinear bound |
| G2 | **Checkpointed retraining + width family** on the 250k pour, 3 seeds; concept formation and the knee per checkpoint and width | width pilot (the squeeze) done 2026-10-17: narrow nets cleaner (0.61 → 0.83); checkpoints next; $0 on the M5 Max |
| G3 | **Causal tests**: per-concept ablation and activation patching between matched legal positions, against matched random units | ablation on the 24-neuron nets done (#198): 45 of 45 named units raise regret where their concept holds; circuit ablations and dose swaps done on the shipped and `make` 128 × 64 nets (§7b, §7c); steering read by cost is null (#205); activation patching next |
| G4 | **The first field-v3 net** on pour A (all nine declarations) and its audit with concept list v2 | done 2026-10-17: clean share 0.628 (halves 0.633/0.625), pip regret 0.0082, doubles/no trump 0.0120; the declaration detected (32 doubles units) but doubles played worse |
| G5 | **Lem's transformer** with a next-play head over league data (#178); its audit | not started |
| G6 | **Table-type probes**: does a net trained on a mixed population encode who it faces | needs G5 and the league (#177, #182) |
| G7 | **Fidelity to the teacher by concept region**: where the student's regret under the teacher's plan concentrates | done ([`lem-fidelity-by-concept-2026-10-16`](../../wiki/experiments/lem-fidelity-by-concept-2026-10-16.md)): mean 0.0084, top decile carries 0.825; highest on lead and with the contract close, lowest where the trick is decided; the lead is the best-labelled and least faithful region; decided-row target split and lowest-tile tie-break resolved in §7c |
| G8 | **Meet the book**: the clean units against the book's rules (Silas gates); which rules have a unit and which do not | hand-written boolean net of ~270 book rules done (§7a: closes 0.74/0.82 of regret gap, −0.55 marks/game); matching learned units directly to Silas gates not started |
| G9 | **Replication across seeds** for every share and interval in §4 | needs G2 |
| G10 | **THE ALREADY-CLEAN TEST** (#193). Done: the drop-out order #196; naming #197; causal #198 (ablation shows use, steering null); pour A #199; the instrument #226/#233 (raw read with a play-count baseline replaces conditioning); unit origin #231 (mostly sprouts or born coarse; two candidates were instrument artifacts, #232); hand-written instrument calibration (§7a); blind weight read (§7b); decided-gate correction and target dependence (§7c). Withdrawn or not yet shown: the family statistics and family kept (#200, #229). Open: coarse versus mixed by a test that reads relatedness the essay's way; blind-maximum and random-sample grading of the 192 blind-read names (#260) | the core thesis; queued ahead of G3–G8 |

## References

1. Nick Cammarata, "Neural Networks Are Already Clean", Goodfire, <https://already-clean.goodfire.com/>.
   The program's foundation: a network's own neurons are mostly clean when tools, architecture,
   data and training are sound; remaining mixing is recursive generalization ("generalization is
   fractal"); squeezed layers grow coarser concepts, not mixed ones; formation is watched across
   checkpoints. Informal essay, companion paper announced. Summary in our words:
   [`wiki/topics/clean-neurons-42.md`](../../wiki/topics/clean-neurons-42.md).
2. Rikiya Takehi et al., "Sparks of Weight-Space Programming", 2026-11-02,
   <https://rikiyat.github.io/blog/weight-space-programming/>.
   Protocol behind the zero-pass / budgeted hand-written field net (§7a) and the blind weight read (§7b).

## Links

Program: [`wiki/topics/lem-the-teacher.md`](../../wiki/topics/lem-the-teacher.md). Desk notebook:
[Lem Desk](https://claude.ai/artifact/6nYMW1xcA4wxpqdJsytTgr). Epics #176–#180, league #182.
