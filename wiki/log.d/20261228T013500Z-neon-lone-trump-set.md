## [2026-12-27 | neon | Lone trump in the trump-set rules]

**Touched pages:** [[experiments/lone-trump-set-2026-12-27]], [[index-experiments]]
**Found:** Tested dropping `(own-legal other) (trump-tile other)` from the three ruff rules of `silas/examples/book/trump-set.silas` across six 3,000-deal populations (`random-unbid`, `bid-only-enough`, `risk-budget`, `marginal-30`, `optimist-2`, `optimist-3`). It adds 2, 25, 22, 19, 100, and 240 ruff frames (285 non-forced choice positions). Across those 285 positions, ruffing with a lone trump uniquely sets 71 vs 4 double-dummy (96 vs 1 against low non-count) and raises `draw-trump` paired-playout set rate from 25.2% to 60.1% (+34.8 pp, 176/100/9 by position), positive in every population and every ruff rule. Removed the second-trump clause from `trump-set.silas` and updated `core-pins.txt`, `book_rules.rs`, and `cli.rs`.
**Open:** Fresh-context review and full `scripts/check` before merging to `main`.
