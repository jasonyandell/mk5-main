---
title: "The missing 'contract decided' gate: is it the net, or the target we gave it? (Lem)"
kind: experiment
first_seen: 2026-12-25
last_updated: 2026-12-25
status: registered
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
