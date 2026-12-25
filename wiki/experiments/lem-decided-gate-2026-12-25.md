---
title: "The missing 'contract decided' gate: is it the net, or the target we gave it? (Lem)"
kind: experiment
first_seen: 2026-12-25
last_updated: 2026-12-25
status: complete
---

The blind weight read ([[lem-blind-read-2026-11-03]], P2c) found that Walt stops feeding count to
partner's trick once the contract is decided (0.71 to 0.36) and the shipped field net does not (0.84 to
0.89). It filed this as rung 3, a gate Walt has and the net failed to learn (#260, item 3). This page
asks which of the two is wrong, the net or that sentence.

## The suspicion, from the code (no graded row looked at)

- **The net never trained on what Walt decides by.** The pours are planned under `make`: Walt picks by
  `q`, the probability his side gets its way at the bid. The shipped net's target (`margin`) is
  softmax(mean margin in points / 2). Points keep counting after the contract is decided.
- **Walt's tie rule is the lowest tile id** (`scenario/planner.py`, `Config.tie = "lowest"`). Once the
  contract is made or set, every legal move has the same `q`. So Walt's move there is a tile index, not
  a judgment, and 0.36 would be how often the lowest legal tile happens to be a count tile.
- The project has said the general fact before: "under `make` most positions are already decided and
  their pmake vectors are flat" ([[scenario-player]], the `pmake` target).
- **"Decided" was read off the net's inputs**, thermometers in steps of two points. An empty `need` or
  `slack` also covers "one point short", where the contract is still live.
- **What the margin target says after the decision.** Every plan is settled there, so the planner plays the
  rest of the hand from its random tape. The target is then "my points if everyone plays randomly from
  here", not planned points. That is what the shipped net was taught.

If this is right, the net has no hole. It has a different goal, which we gave it. The gate should
appear when the target goes flat after the decision, with the same rows, inputs, width and seeds.

## What this tests, and what it does not

It tests a claim we made about the net, and where a gate comes from: the learning signal. It does not
test the already-clean thesis (why things share a unit), and no outcome here is evidence for or against
superposition. An absent gate says only that this target did not reward it here.

## Rows and definitions

- **Rows.** The audit's 434,535 held-out rows (`deal % 10 == 0` of the five pours), all bid 30. Net
  forward: `lem.probe.net.forward`. Intervals: 95%, bootstrap over deals (2,000, seed 0).
- **Decided (true)**: Silas `made` or `set`. **One short**: an empty `need` or `slack` thermometer, and
  neither `made` nor `set`. **Live**: the rest.
- **The four cells** are the blind read's: last seat, a legal count tile and a legal non-count tile,
  partner or an opponent holding the trick; now split true-decided / one short / live.
- **Points teacher**: the slot with the best mean margin (`adv`), the `margin` target's own mode.

## Part A. Whose gate is it?

- **A1 (confirmatory; follows from the code).** On true-decided rows every legal move ties in `q`, and
  Walt's move is the lowest legal tile id, in ≥ 99.9% of rows.
- **A2.** The net's own rates are published (0.841 live, 0.887 on the thermometer's "decided"). Unseen: on
  partner's trick, true-decided, the points teacher feeds count in ≥ 0.80 of rows, and the net is within
  0.05 of the points teacher both there and on partner's trick, live.
- **A3, unseen.** The blind read's "the net over-feeds count" (0.851 against Walt's 0.627 on partner's
  trick) is mostly ties. On live rows of partner's trick where `q` separates the best count tile from the
  best non-count tile, |net − Walt| in count rate is ≤ 0.05, and row by row the two land on the same side
  (count or not) in ≥ 0.85. Beside it: the share of live rows that tie.
- **A4, unseen.** L1 75, which the blind reader named "late in hand, contract decided", is on in ≥ 0.7 of
  true-decided rows, but does not gate count: given its mean activation on matched live rows, it moves the
  count gap on decided, partner's-trick rows by under 10%. Its dose on both sides and its rank among 128
  are reported; if the two doses barely differ, the test is empty and is graded so.

## Part B. Change the target only, and watch for the gate

Same trainer (`scenario.field_train.train`, untouched), rows, 128 × 64, 60 epochs, seeds 0, 1, 2. The loss is
the same cross-entropy to softmax(U / 2) over the legal moves. Only U changes:

| arm | U, in margin units (bidders' points minus defenders') | after the decision |
|---|---|---|
| **margin** (exists: `dropout-2026-10-17/nets`, same v3 trainer and inits) | mean margin | still ranks by points |
| **make** | 42 × P(my side gets its way) | flat: every move ties |
| **make + margin** | the sum of the two | the margin arm's target exactly |

42 is fixed here and not tuned. The third arm separates the two things the second changes. It adds the
make signal while the contract is live, and on decided rows its target **equals the margin arm's**. So if
the flat target makes the gate, the third arm has none.

- **S**, how much a row's move distribution says: the total variation distance of softmax(scores) from uniform
  over the legal moves, scaled so 0 is indifferent and 1 is one move. The integer net's logit scale is
  the one constant that best fits its own target on live rows. S is computed for the net **and for its
  target**, on true-decided rows and on live rows reweighted to the decided rows' mix of tricks played,
  count tiles not yet played, legal tiles and seat in the trick. Decided rows whose stratum has no live row
  are dropped and counted.
- Untrained twins (`dropout-2026-10-17/floor`, seeds 0–2) give the floor.
- **B1, unseen.** On decided rows: S ≤ 0.10 in all three make nets, whose target is 0; S within 0.05 of the
  target's in the margin nets; and the make + margin nets within 0.05 of the margin nets', seed by seed. A uniform
  target asks for this, so a hit shows that the net *can* draw the line from these inputs at this width,
  and that its absence was the target's doing. A miss would implicate the inputs or the learning.
- **B2, unseen.** The count gap on partner's trick, decided, in logits: in the make nets at most 0.25 of
  their own matched live gap. The other six are reported against their targets (the shipped net's gap was
  already seen to grow by 20%, so no bar).
- **B3, unseen. The gate sits on units.** The reverse swap: on live rows give one layer-1 unit its mean
  activation on matched decided rows. A gate unit should flatten the net; an arbitrary disturbance has no
  reason to. Score: the share removed of (live S − decided S). Choose the unit on half the deals, score it
  on the other half. In at least two make seeds of three, the best unit removes ≥ 0.20. Beside it: the
  same swap in the margin and make + margin nets, the forward swap (live mean onto decided rows), both doses,
  and the joint swap of the top k. A miss shows a distributed job, no more than that.
- **B4, unseen. One point short.** The net sees 29 and 30 alike in the empty thermometer. But the tiles gone
  give both sides' points together, and with the other side's thermometer that tells 29 from 30 when the
  total banked is odd, and not when it is even. In the make nets, S against its target's S falls short by
  more on even rows than on odd rows, in all three seeds.
- **Formation.** The six new nets save the usual checkpoints. When S on decided rows separates from S on live rows is
  reported, with no bar.

## Part C. Does it play better?

- **C1, unseen.** Held-out regret in make probability: make + margin is lower than margin in every seed pair.
  Make alone: reported, no bar (an earlier `pmake` target, per-tile BCE, was worse: 1.9 pp against 1.3).
- **C2, unseen.** Zeb with the make + margin field against Zeb with the margin field, and Zeb with the
  make field against Zeb with the margin field. Seed-0 nets, `walt:k0,n512,F=<net>,f=16`, heuristic
  bidding, base seeds 1–24 at 16 games (384 games each match). The last such match had a minimum
  detectable effect of 0.31 marks a game. Against it stands a published result: a `pmake`
  field (BCE, 512 × 256, 5,000 deals) lost to the champion, −0.46 [−0.76, −0.15], where the margin field read
  −0.01. **Prediction:** make + margin's interval includes 0; make alone has a negative point estimate. A
  tie is not equality: anything under about 0.3 marks is invisible here. Nothing ships from this page.

## Results (run 2026-12-25 as sealed, 223f03c0)

**There was no hole in the net. Walt has no gate there; he has a tie-break. When we changed the target to
one that goes silent after the decision, the gate grew, on two or three units, the same way in all three
seeds.**

| | prediction | result | grade |
|---|---|---|---|
| A1 | decided rows all tie; Walt plays the lowest tile | 94,566 of 94,566 tie, and 94,566 of 94,566 are his lowest legal tile | held (confirmatory) |
| A2 | the points teacher feeds partner ≥ 0.80 when decided; the net within 0.05 of it | teacher 0.842; net − teacher +0.048 [0.037, 0.061] decided, +0.030 [0.024, 0.036] live | held, narrowly |
| A3 | off the ties, the net and Walt agree on count | same side 0.892 (bar 0.85), but the net still feeds 0.074 [0.067, 0.082] more (bar 0.05); 27% of live rows tie | in part |
| A4 | L1 75 reads "decided" but gates no count | on in 0.50 of decided rows (bar 0.7), 0.40 of matched live rows; swapping its dose (443 → 168) moves the gap 1%, rank 60 of 128 | in part |
| B1 | make nets silent when decided; margin nets at their target; make + margin like margin | make 0.011, 0.011, 0.009 (target 0, own live 0.23–0.24); make + margin within 0.007 of margin, seed by seed; margin 0.30 against a target of 0.385 (bar 0.05) | in part: the gate clauses held, the margin nets are softer than their target |
| B2 | count gap when decided ≤ 0.25 of live, make nets | 0.004, 0.001, −0.002 of live | held |
| B3 | one unit, forced to its decided dose, removes ≥ 0.20 of the live signal | 0.78, 0.82, 0.75 (held-out half of the deals) | held |
| B4 | one point short, the shortfall is worse when the total banked is even | even − odd +0.010 [0.003, 0.017], +0.011 [0.005, 0.018], +0.014 [0.007, 0.021] | held, small |
| C1 | make + margin has lower make regret than margin | −0.0007, −0.0009, −0.0007 (each interval clear of 0), about 10% of 0.008 | held |
| C2 | the arena | make + margin +0.11 marks a game [−0.09, +0.29], 199 of 384 games; make +0.09 [−0.11, +0.28], 195 of 384; minimum detectable effect 0.27–0.28 | in part: make + margin includes 0; make was predicted negative and is not |

Untrained twins: S is 0.06–0.09 on decided and live rows alike. No gate comes free.

**What the blind read got wrong.** On partner's trick, decided, "Walt feeds count 0.36" equals the rate at
which his lowest legal tile is a count tile (0.3595), because it is the same thing. The net feeds 0.89 where
its own teacher, points, says 0.84. We had compared the net with a coin we took for a judgment. That is rung 2, our
explanation, not rung 3.

**Where the target really does cost something: one point short.** There the contract is live, and the two goals
part. On partner's trick, where the choice matters to the contract, Walt feeds count 0.42, the points
teacher 0.84 and the net 0.93 (242 rows).

## The gate, read (post hoc)

Three units in each make net, found by the swap, with the same three jobs in every seed:

| job | units (seeds 0, 1, 2) | on, live rows | on, decided rows |
|---|---|---:|---|
| **over, fours trump** | L1 112, 69, 71 | 0.000 | 0.89 under fours, ≤ 0.06 elsewhere |
| **over, fives trump** | L1 71, 113, 26 | 0.000 (seed 0: 0.97 under fives) | 0.92–1.00 under fives, 0.00 elsewhere |
| **over, any trump** | L1 62, 7, 1 | ≤ 0.001 | 0.56–0.72 under every trump |

- **Each is a gate.** It writes a negative weight to 58–64 of the 64 layer-2 units, so when it opens it shuts
  the next layer and every move scores alike.
- **Each is used where its name says.** Zeroed on decided rows, the fives unit brings the signal back under
  fives and nowhere else (S 0.009 → 0.111, 0.008 → 0.118, 0.006 → 0.099). The fours unit does the same under fours
  (0.007 → 0.099, 0.009 → 0.100, 0.007 → 0.089). These two are ranks 1 and 2 of 128 in every seed. The
  general unit is rank 3, and moves the other trumps by 0.03–0.04.
- **They compose.** All three zeroed: 0.14–0.15, against 0.23–0.24 on live rows. So 57–65% of the silence
  sits on three units.
- **Seed 0's fives unit is not the same gate.** It is on in live fives rows too, at a lower dose. The job is the
  same (its dose rises when decided), and a graded word fits it better than on and off.
- **Why fours and fives?** A likely reason, not tested: the net relabels tiles so trump is always sixes, and the
  tens then move. Under blanks to threes they sit in the same two slots (4-4 and 5-3). Under fours they are 4-4 and 6-5, and
  under fives 6-6 and 5-4. Knowing the hand is over takes the points banked, and points sit in different slots
  there. The units' largest inputs are those slots. Sixes moves its tens too and has no such unit;
  its silence comes from units we have not traced.
- **It forms in place.** S on decided rows never rises above 0.09, its untrained level, while live S climbs from
  step 300 (0.09) to 0.23. The gate sharpens through training: 0.03 after one epoch, 0.01 after forty. The net
  does not learn a preference after the decision and then unlearn it.

In the essay's terms, this is a gate, a unit better described by what it lets through than by a noun. A
one-line change in what the net is paid for decides whether it exists.

## Reading it

- **An absent unit is a fact about the target before it is a fact about the net.** Before writing "the net
  lacks X", compute what the target says on those rows, and what the teacher's move means there. Filed as a friction log on the
  `clean-neuron` skill.
- **What it does not show.** One gate from one target change. It is not a test of why unrelated things would share a unit,
  and says nothing about superposition.
- **For Zeb.** Adding the make signal to the field's target cut its make regret by a tenth in all three seeds, at no
  measurable cost in marks and with no measurable gain. Neither tie shows equality. Make alone, trained by cross-entropy on
  250,000 deals, does not repeat the older `pmake` field's loss (per-tile BCE, 5,000 deals). Make + margin is the
  better target on fidelity, and a candidate for the next field net, if one is trained.

## The scope clause

This net, these inputs (one position, uniform beliefs, no history, every bid 30), this vocabulary
(Silas `made` and `set`, S and the count gap). What we learned from this model, not all of 42, yet.

## Review before sealing

A fresh-context Opus reader read the essay whole, then this draft and the code. It said not to seal, and
found:
- the make + margin control failed by arithmetic under the first statistic (a ratio of decided to live
  spread, which the make signal inflates on live rows);
- almost any disturbance of a flat net raises its spread, so the unit test had no floor;
- "the net cannot see one point short" was too strong, and it gave the odd/even test above;
- the published `pmake` arena loss was missing, and several seen numbers were marked unseen;
- after the decision, the margin target is points under *random* play.

All of these were adopted, with its matching on remaining count, per-row agreement in A3, doses and rank in
A4, and checkpoints. No held-out row of any net had been looked at when this was sealed.

Scripts at sealing (sha256): `grade.py` ae57a66a3b5f…, `train.py` 6afdc188d059….

Evidence: [Hub, `lem/decided-gate-2026-12-25/`](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-11/tree/main/lem/decided-gate-2026-12-25)
(nets, checkpoints, `grade_*.json`, `posthoc_*.json`, every script).
