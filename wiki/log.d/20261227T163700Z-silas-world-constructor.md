## [2026-12-27 | silas-construct | Silas constructs query-conditioned worlds and opening families]

**Touched pages:** [[silas]] [[silas-world-constructor-2026-10-14]].
**Added:** Native count/unrank/sample (`WorldSpace`, `OpeningSpace`, `Physics::prepare_worlds`), checked opening fragment, replayable `silas construct` CLI records, `silas/examples/construction/four-fives.silas`, and lesson/record regression checks.
**Review:** the shared count table came out 1.7 times slower than main's (every `Frame::new` counts); refilled row by row, it is level with main, with the same counts and world order on 4,000 random kernels.
