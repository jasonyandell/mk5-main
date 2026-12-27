---
title: The crisis as read, priced in the book player's stack (#162's next step, 2026-10-14)
kind: experiment
first_seen: 2026-10-14
last_updated: 2026-12-27
status: complete
---

## Summary

`silas/examples/book/crisis-read.silas` is the book's crisis as Hand 31 reads it: its two-trump
trigger asks that one setter certainly holds both trumps out, read from the setters' plays under
`protect-the-count`, where `crisis.silas` fires on any two trumps out the bidder cannot draw
([[silas]] § the record as evidence). It is the first book rule that acts on a reading of another
seat's plays ([[book-assumptions]] A2). This study prices it in the book player's stack before the
stack adopts it, under [[book-authority]]: the book's crisis is the read one.

## Results (complete, 2026-10-14; 48 of 48 registered batches ran, none dropped)

**One line.** Putting the crisis as read in the book player's stack costs nothing measurable:
Q = R − C = +0.01 [−0.02, +0.04] marks/game over 192 game pairs, its MDE 0.04 (the per-pair SD came
in at 0.20, far under the 1.0 sized for). The two stacks played out differently in 23 of 192 game
pairs (12%). In the book's game to 250 they are level too. Under the registered rule (adopt unless
Q's interval lies below 0) the stack adopts `crisis-read`.

Data: [texas-42-zeb-research-2026-10](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-10)
`book/crisis-read-reprice/`.

| contrast | value [95%] | pairs | SD/pair | MDE |
|---|---|---|---|---|
| **primary Q = R − C, marks/game** | **+0.01 [−0.02, +0.04]** | 192 | 0.20 | 0.04 |
| 250: PR − PC, share of games won | +0.5 pts [−1.0, +2.1] | 96 | | 2.5 pts |
| 250: PR − PC, settled points/game | +1.8 [−0.5, +4.2] | 96 | 11.8 | 3.4 |
| game pairs that differ, marks / 250 | 23 of 192 (12%) / 14 of 96 (15%) | | | |

Each arm against deployed Zeb: C −0.90 [−1.13, −0.68], R −0.89 [−1.11, −0.67] marks/game; to 250,
PC 33.9% [28.1, 39.6] and PR 34.4% [28.6, 40.1] of games.

### Reading, under [[book-authority]]

- **Assumptions.** The change restores one reading the book makes (A2, a seat reading another's
  play); everything else is the head-to-head's block c, violating A1, A3, A4 and A6.
- **What our model can see.** The book's own crisis, the one it knows from a count play, plays
  as well as the encoding's broader trigger at a twentieth of a mark's resolution, and differs from
  it in about one game pair in eight. The encoding's two-trump crisis fired where the book would
  still be drawing; the read one waits. Neither changes the book player's standing against Zeb.
- **Adopted.** `arena/book_play.py`'s lead order names `crisis-read` where it named `crisis`;
  `crisis.silas` stays as the encoding the head-to-head and the investigation priced. Every block
  run before this commit used `crisis`.

### Receipts

Pre-registered at f105f56a (`scenario/crisis_reprice.py`); 48 batches through `scripts/cpu-slot`, two
at a time, one queue copy checked; none dropped. Timing pilot seed 2390 excluded (its first run
failed on the binding's default work cap and was rerun after the cap was raised; no measured batch
ran before the registration). At adoption the runner's arms were rewritten so each plays as
registered: C swaps the stack's `crisis-read` back to `crisis`, R plays the stack.

The study ran under a work cap of 10^12 per decision, which is no cap in practice. Each decision's
work is now recorded. Replaying R at seed 2401 and PR at seed 2451, the most any decision of the
whole stack spent was 3.95 × 10^7, four times the binding's default, and the replayed games were
byte-identical to the published batch. The cap is now 10^9 (`arena.book_play.BUDGET`).

## Design (pre-registered before any measured batch; see `scenario/crisis_reprice.py`)

- **Players.** Team B is deployed Zeb 0.3.0; both teams bid by the heuristic rule at caution 0.
  Team A is the head-to-head's book player, block c ([[book-head-to-head-2026-10-13]]): **C** the
  stack as it stands, **R** the same stack with `crisis` compiled from `crisis-read` (`BookPlay`'s
  `swap`). They differ only where `crisis` fires and `crisis-read` does not.
- **Arms.** Marks: C, R. The book's game (250 points): PC, PR.
- **Primary.** Q = R − C marks/game; the prediction is Q ≥ 0, and the stack adopts `crisis-read`
  unless Q's interval lies below 0. Reported with the share of game pairs whose outcome differs.
- **Secondaries.** PR − PC on games won and settled points; each arm's margin; the share of
  differing game pairs by game.
- **Size.** 192 game pairs per marks arm (seeds 2401–2416 × 12), 96 per points arm (2451–2458 ×
  12): MDE 0.20 at SD 1.0. 48 batches through `scripts/cpu-slot`, two at a time. The book
  player's policies run under a work cap of 10^12 per decision (a reading exceeds the binding's
  default 10^7; a cap changes no tile a policy allows within it).
- **Estimator, batch-drop rule and fence.** As [[book-small-n-2026-10-14]].

## Links

[[book-authority]] · [[book-assumptions]] · [[book-head-to-head-2026-10-13]] · [[silas]] ·
[[no-plan-2026-10-14]] · [[strategy-fusion-fence]]

## Stack version and the re-run (#245)

The numbers above were played on the book stack as it stood before #245 (2026-10-22) and reproduce at commit `64ecc6cf`.
Two repairs to the bidder's rules followed: an off's guard is its double or the top tile left in the suit
(`bidders-plan`, W42 p. 77), and the bidder wins the trump trick whose loss sets him (`helper-stretch`, W42 p. 77).
On 2026-12-27 all 48 batches were re-run on the stack at `4e42bdd8`, each game pair against its published twin on the same
deals. The predictions are the ones sealed at 898a58f8 (`scenario/book_rerun.py`): for these arms a change of 0 or more and small,
perhaps a null, and no registered reading changing sign.

**The repairs leave this study where it was: Q is the same in every game pair.** `crisis-read` stays adopted.

| arm | published | new | change, paired [95%] | game pairs that differ |
|---|---|---|---|---|
| C, marks/game | −0.90 | −0.90 | +0.01 [0.00, +0.02] | 7 of 192 |
| R, marks/game | −0.89 | −0.89 | +0.01 [0.00, +0.02] | 7 of 192 |
| PC, share of games won | 33.9% | 33.9% | 0, no win changed hands | 2 of 96 |
| PR, share of games won | 34.4% | 34.4% | 0, no win changed hands | 2 of 96 |

- **Q = R − C is again +0.01 [−0.02, +0.04].** The repairs moved the same seven pairs in both arms by the same marks, and the
  same two pairs to 250, so every registered contrast is unchanged. C and R are not two independent looks at the repairs.
- **Where the rules act.** In R, 7 of the 2,100 hands the book declared part from their twins: 2 sets became makes, 5 kept
  their result. C has the same seven. The change rests on those two hands, so its interval is rough.
- **The points arms show no change, which is not proof of none.** With no win changed in 96 pairs, a change in up to about 3% of
  pairs is still possible (the 95% limit).
- **The control, added for this run.** Both arms seat the book, so the runner's own byte check had nothing to check. Instead one
  batch of each arm was played at `4e42bdd8` with the book's rule files as of `64ecc6cf`. All 4 match their published games
  byte for byte, so on those batches the rules are the only thing that moved.

### What this closes: a bound, not a re-run of each study

#245 listed 13 studies. Two were re-run whole, this one and [[no-plan-2026-10-14]]. The narrated hands of
[[book-line-play-out-2026-10-22]] were already replayed under each repair, and [[light-every-core-2026-10-16]] measures the machine, not play.
**The other nine were not re-run.** For them we carry this bound: over the three marks arms where Zeb chooses inside the
rule's set (C, R, F16) and the one over the lowest tile (K0), the repairs changed the book player's score by 0.00 to +0.02
marks a game, and every 95% interval lies between −0.02 and +0.06. To 250 points (PC, PR, PK0) it moved the share of
games won by 0 to +0.3 points, PK0's interval reaching +0.8.

- It is measured at one table: pip trumps only, both teams bidding by the heuristic rule, deployed Zeb 0.3.0 opposite.
- Carrying it to the arms with a reading partner, a reading opponent, or a field that forgets or overbids is our inference. No repaired batch was
  played there.
- The bidding arms of [[deviant-field-2026-10-14]] and [[overbidders-2026-10-14]] (`risk-budget` over Zeb's play) use no repaired rule.
- It says nothing about a table that declares doubles, the trump both lessons were taught under. That table is next
  ([[book-assumptions]] A10, #201).

Data: every batch, the control, the comparison and the scripts are in one archive, not yet on Hugging Face:
`~/code/shared/416bb4b9860552ebf1066572/book-crisis-reprice-rerun-245.tar.gz`. The published twins are `book/crisis-read-reprice/` above.
