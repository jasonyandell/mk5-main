## [2026-12-26 | 72678b9d | the two tilts line up on the deals that decide the move]

**Added:** [[two-tilts-2026-12-26]] (six sealed predictions); `scenario/two_tilts.py` and its tests.
**Flag:** `Walt.reading_likelihood` caches without the declaration; the `ess` diagnostics in `reads_plays` and `reads_soft` reuse one reader and were not rechecked.
