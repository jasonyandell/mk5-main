## [2026-12-27 | Silas: mixed seat models in the exact player (#251)]

**Updated:** In `silas/src/player`, use `TableType::new` or `with_seat` to mix compiled policies, custom rational kernels and built-in laws. Read the effective model with `seat_model`. Each policy sees its own dealt hand and the public prefix, including during posterior replay. The endgame solver and recount support these models.
