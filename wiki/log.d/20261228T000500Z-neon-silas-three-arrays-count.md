## [2026-12-27 | neon | Silas counts hidden worlds from three small arrays]

**Touched pages:** [[silas]]
**Found:** Tested our reading of Jason's 2026-10-13 parked idea ("3 uint[3]s") in `silas/src/physics.rs` beside `Allocation::count_only`. With Vandermonde's identity collapsing the third pair-sum into one binomial lookup, `count_three_arrays` matches `count_only` on all 66,969 exhaustive 0–4-tile cases, 20,000 random full-size pools with voids, impossible allocations (0), and the full hand (399,072,960). Release timings (1M iters): opening 6.1 ns vs 1,522.9 ns (250.6×), mid-hand with voids 15.6 ns vs 321.3 ns (20.5×), worst shape 31.1 ns vs 1,337.6 ns (42.9×). `count_worlds` now uses it; `count_only` is the test oracle; `PreparedFiber` is unchanged.
**Open:** Fresh-context review and full `scripts/check` before merging to `main`.
