## [2026-12-25 | players | cpu-slot: a capped job reports 124 again]

**Touched pages:** none
**Fixed:** on macOS `killpg` answers EPERM when only zombies remain in the group, so cpu-slot died with a
traceback and exit 1 after a timeout: 13 of 18 capped jobs behind a wrapper, 0 of 18 after. The wait after SIGKILL is bounded.
**Changed:** three cpu-slot tests assert that jobs overlap or start, not how fast Python starts.
