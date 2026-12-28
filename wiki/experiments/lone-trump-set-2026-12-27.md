---
title: "Lone trump in the trump-set rules"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-27
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## Question

`silas/examples/book/trump-set.silas` required a second legal trump (`(own-legal other) (trump-tile other)`) in its three ruff rules (`trump-a-big-double`, `trump-a-double`, `trump-in-on-count`), inherited from the old C22 gate's proxy for a trump-rich holder (#141). Under sane bidders, the trump-set holder is almost always left with a lone trump, so the ruff rules fired 0 times in 3,000 deals under `bid-only-enough` and `risk-budget` and once under `marginal-30`.

When we drop the second-trump clause and allow a lone remaining trump to ruff a non-trump double, how many additional frames fire across bidding populations, and does ruffing with a lone trump help or hurt the setters?

**Verdict: ruffing with a lone trump helps the setters.** It gains points in every population. It decides the contract mostly against the optimists; under the three saner bidders the contract is usually set either way (§ Limits). The second-trump clause is removed from `silas/examples/book/trump-set.silas`.

## Coverage across populations (`silas coverage --random 3000`)

Exact commands (run from `silas/`, comparing `trump-set.silas` before vs. after dropping `(own-legal other) (trump-tile other)`):

```sh
silas coverage examples/book/trump-set.silas --random 3000
silas coverage examples/book/trump-set.silas --random 3000 \
  --bidders <BIDDER> --offered P6,P5,P4,P3,P2,P1,P0 \
  --play examples/populations/draw-trump.silas
```

| Population | Contracts (dealt) | Orig ruffs: frames (deals) | New lone-trump ruffs: frames (deals) | Total lone-enabled frames | New choice / forced | New breakdown (big / double / count) |
|---|---:|---:|---:|---:|---:|---|
| `random-unbid` (no `--bidders`/`--play`) | 3,000 (3,000) | 0 (0) | 2 (2) | 2 | 2 / 0 | 1 / 0 / 1 |
| `bid-only-enough` | 3,000 (3,561) | 0 (0) | 25 (22) | 25 | 13 / 12 | 7 / 6 / 12 |
| `risk-budget` | 3,000 (3,189) | 0 (0) | 22 (19) | 22 | 10 / 12 | 8 / 6 / 8 |
| `marginal-30` | 3,000 (6,835) | 1 (1) | 19 (18) | 20 | 5 / 14 | 8 / 6 / 5 |
| `optimist-2` | 3,000 (19,134) | 38 (29) | 100 (85) | 138 | 72 / 28 | 29 / 34 / 37 |
| `optimist-3` | 3,000 (477,138) | 88 (65) | 240 (172) | 328 | 183 / 57 | 109 / 69 / 62 |

Notes:
- `feed-the-trump-holder` and `lead-a-high-trump` counts are unchanged across all six populations.
- In `silas coverage` output, `trump-a-double` also counts frames where `trump-a-big-double` already decided (its `allowed`/`answered` totals are `big + double`); the table above counts `decided` frames so the three rules partition the ruff decisions.
- Forced frames are trick-7 positions where the lone trump is the only legal tile left. All evaluations below restrict to the **285 non-forced choice frames** (`legal.len() > 1`).

## Evaluation on the 285 lone-trump choice positions

Every newly triggered choice position was evaluated in two complementary ways:

1. **Double-dummy reference (`ClairvoyantSolver`, `--features clairvoyant`)**: open-hand reference only ([[strategy-fusion-fence]]; never a seat's value), comparing ruffing against the best non-ruff play (`best_non`) and against the lowest non-count non-trump play (`low_nc`).
2. **Closed-hand paired playout under `draw-trump`**: zero strategy fusion — 20 continuations of each arm per position (5,700 an arm; the arms draw separate random tiles) from the dealt hands, comparing immediate ruff vs. `draw-trump`'s `keep-trump` decline, with all remaining plays drawn from `draw-trump`.

| Population | Choice frames | DD Make: ruff sets / best_non sets | DD Make: uniquely sets / blows set | DD Make vs `low_nc`: W / L | DD Margin vs `best_non`: W / T / L | `draw-trump` playout sets: ruff vs decline | Playout pos W / T / L | Playout bidder pts diff / run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random-unbid` | 2 | 2 / 1 | 1 / 0 | 1 / 0 | 2 / 0 / 0 | 40/40 vs 20/40 (100% vs 50%) | 1 / 1 / 0 | −15.95 |
| `bid-only-enough` | 13 | 13 / 10 | 3 / 0 | 3 / 0 | 11 / 1 / 1 | 257/260 vs 158/260 (98.8% vs 60.8%) | 7 / 6 / 0 | −7.78 |
| `risk-budget` | 10 | 10 / 10 | 0 / 0 | 0 / 0 | 7 / 1 / 2 | 189/200 vs 170/200 (94.5% vs 85.0%) | 2 / 7 / 1 | −10.49 |
| `marginal-30` | 5 | 5 / 4 | 1 / 0 | 1 / 0 | 3 / 2 / 0 | 97/100 vs 71/100 (97.0% vs 71.0%) | 2 / 3 / 0 | −9.16 |
| `optimist-2` | 72 | 53 / 30 | 23 / 0 | 32 / 0 | 58 / 9 / 5 | 898/1440 vs 401/1440 (62.4% vs 27.8%) | 47 / 23 / 2 | −6.97 |
| `optimist-3` | 183 | 115 / 76 | 43 / 4 | 60 / 1 | 145 / 20 / 18 | 1942/3660 vs 619/3660 (53.1% vs 16.9%) | 117 / 60 / 6 | −6.56 |
| **Total** | **285** | **198 / 131** | **71 / 4** | **96 / 1** | **226 / 33 / 26** | **3423/5700 vs 1439/5700 (60.1% vs 25.2%)** | **176 / 100 / 9** | **−6.90** |

Each ruff rule is positive over all populations together:
- **`trump-a-big-double`** (111 choice frames): DD uniquely sets 28 / blows 3; `draw-trump` playouts 1,249/2,220 (56.3%) vs 451/2,220 (20.3%).
- **`trump-a-double`** (79 choice frames): DD uniquely sets 7 / blows 0; `draw-trump` playouts 863/1,580 (54.6%) vs 520/1,580 (32.9%).
- **`trump-in-on-count`** (95 choice frames): DD uniquely sets 36 / blows 1; `draw-trump` playouts 1,311/1,900 (69.0%) vs 468/1,900 (24.6%).

## Limits

- **Sane bidders.** Under `bid-only-enough`, `risk-budget` and `marginal-30` there are 28 choices. Double-dummy, the ruff and the best other tile both set in 24; the ruff alone sets in 4, the other tile alone in none. By margin the ruff wins 21, ties 4 and loses 3. The 71 to 4 is mostly the optimists: 66 to 4.
- **The playout favors the ruff.** In the declining arm the setter goes on playing within `draw-trump`, which keeps the trump off every non-trump lead while he has another tile. So the 34.8 points compare ruffing now with hardly ever ruffing, not with ruffing a later trick. The double-dummy columns do allow a later ruff, and their best other tile is picked with all hands in view, which favors declining.
- **The book player changes.** `arena/book_play.py` reads this file, so a setter in that seat now ruffs with a lone trump. Results recorded before 2026-12-27 used the old clause. The new player has not been replayed against Zeb.

The evaluator is `~/code/shared/d2a6ce50401e19766d95a33f/lone_trump_eval.rs`. Run it as an example of the `silas` crate with `--features clairvoyant`, from a `silas/` whose `trump-set.silas` still has the clause, giving it the path of the new file. The review reran it.

## Why

Once `trump-set-alone` holds, the bidder has stopped drawing trump and led a non-trump double—otherwise a sure trick for the bidder (and on big doubles or `trump-in-on-count`, carrying or calling for count). Holding back a lone trump risks having it drawn or never finding a better target, while ruffing immediately steals the bidder's double winner and takes the lead.

## Change made

Dropped `(own-legal other) (trump-tile other)` from `trump-a-big-double`, `trump-a-double`, and `trump-in-on-count` in `silas/examples/book/trump-set.silas`, added `lone_trump_ruffs_in_a_trump_set` in `silas/tests/book_rules.rs`, and updated `silas/tests/data/core-pins.txt` and `silas/tests/cli.rs`.

## Links

[[silas]] · [[strategy-fusion-fence]] · [[repaired-book]] · [[book-study-2026-10-12]] · #141
