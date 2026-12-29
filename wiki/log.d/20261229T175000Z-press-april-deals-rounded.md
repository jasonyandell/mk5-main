## [2026-12-29 | press | April's invalid worlds came mostly from MPS rounding]

**Found:** the legacy sampler's int64 `gather` rounds its 28-bit mask on MPS. Replayed on one file, that reproduces the stored
invalid rate at every ply (18.55% against 18.52%); the CPU gives 0.30%.
**Touched pages:** [[world-sampler-mrv-audit]]
