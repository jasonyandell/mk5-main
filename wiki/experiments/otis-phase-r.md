---
title: Otis Phase R — the clean deck (corpus regen on Vast)
kind: experiment
first_seen: 2026-07-15
last_updated: 2026-12-26
status: complete
---

## Questions

Executing [[otis]] Phase R per the bridge ticket
([issue #55](https://github.com/jasonyandell/mk5-main/issues/55)), which
executes [issue #52](https://github.com/jasonyandell/mk5-main/issues/52)
(27–67% malformed stored worlds in the April eq corpus) gated by
[issue #51](https://github.com/jasonyandell/mk5-main/issues/51) (decl 8
purge — decided 2026-07-15: 9 declarations). Overnight 2026-07-15→16,
worktree branch `worktree-otis-night2`. In question form:

1. Can the joint-world corpus be regenerated on the repaired sampler
   ([[stage-0-closure]]) such that **zero** malformed worlds survive an
   independent read-side referee — with validity asserted at write time so
   this class of rot cannot fossilize silently again? (R1, R3)
2. Where does the inherited belief Bayes ceiling
   ([[belief-bayes-ceiling]], 39.184% measured on contaminated tensors) land
   when re-derived on the clean deck? (R2)
3. Can per-world posterior weights — the never-done next step from
   [[w42-phase2-hidden-domino-threat-attribution]] — be recorded at write
   time for every decision? (R4)
4. Does the regenerated corpus carry exactly 9 declarations, with decl 8
   (doubles-suit, unrepresentable in [[engine]] base rules) purged from
   enumeration? (R5)

## Predictions — registered before the regen runs

Bands written 2026-07-15 before any Vast instance was provisioned. Grading
fills the last column. The R2 prior was formed by a declared proxy
instrument (below), not by the graded run.

| # | claim | band (pass) | falsifier (genuine negative) | graded |
|---|---|---|---|---|
| R1 | Writer-side validity assertions hold | 100.000% of stored worlds in every regenerated chunk pass the independent read-side 28-domino-deal referee (exact cover of the unseen set + per-seat cardinality) | any invalid stored world = stop-the-line; the write-time assertion missed a rot class | **PASS — 0 invalid / 1,044,208,000 worlds** across all 112 files (10,940 games) |
| R2 | Bayes ceiling rises on the clean deck | `gus/eval/belief_ceiling.py` verbatim on regenerated `corpus_eval_20.pt` lands in **[39.3%, 41.5%]** top-1 (inherited: 39.184% contaminated; proxy prior: 39.949%) | < 39.0% (contamination was inflating the ceiling — reopens the sampler-distribution question) or > 43% (the proxy misunderstands the repaired posterior) | **PASS — 40.119%** (5,880 slots, avg 2,686 worlds/decision); prior missed by 0.17pp |
| R3 | Contamination is zero by the old referee | re-measuring the #52 probe on regenerated counterparts (`corpus_v2_train_20-29` d0, `corpus_train_chunk_0-99` d0) yields 0.000% invalid (was 66.9% / 57.5%) | any nonzero rate | **PASS — 0 invalid in both counterparts** (referee scans at generation time, verdicts CLEAN) |
| R4 | Posterior weights recorded | every decision in the weight-recording files (the v2 train chunks — the only fixed-sampling files in the corpus) carries per-world posterior weights, sum = 1 ± 1e-5; ESS distribution reported descriptively (no band — first measurement). *Amended pre-run, before any regen started:* the adaptive-path files (v1 train/eval AND v2 eval, which provenance metadata shows was generated adaptively) do not record weights — past-step tokenization at adaptive world counts is a VRAM hazard and their consumers do not read weights; adaptive-path recording is filed as follow-up work | weights missing or unnormalized on any decision in a weight-recording file | **PASS — 2,520/2,520 weighted decisions on every one of the 10 v2 train files** (weights_bad = 0, referee-checked sum/nonnegativity) |
| R5 | Decl mix is clean | 0 decl-8 games in any regenerated file; exactly 9 declarations represented where the recipe enumerates declarations | any decl-8 game | **PASS — decl8_games = 0 in all 112 files** (referee-enforced: a decl-8 game grades DIRTY and blocks upload) |

Ops are descriptive, not graded: 4090 games/s, $ spent, chunk manifest +
sha coverage, HF push latency.

### The R2 prior instrument (declared)

The 39.184% inherited number reproduced **exactly** on
`corpus_eval_20.pt` via an independent vectorized re-implementation of the
ceiling (5,880 slots — referee agreement with `gus/eval/belief_ceiling.py`).
Filtering each decision's stored worlds to strict validity (the
[[otis]] `valid_world_indices` semantics) before the argmax yields
**39.949%** — the proxy for the clean posterior. Largest gains sit exactly
where contamination is worst: d0 +3.6pp (54.2% of stored worlds valid),
d1 +3.0pp (53.3% valid). Caveats the band must absorb: the regenerated
corpus draws fresh worlds (sampling noise), the repaired sampler is uniform
over consistent completions (the filtered legacy sampler only approximates
it), adaptive E[Q]-driven action selection may shift trajectories, and the
decl-8 purge changes the game mix (~10% of games).

## Method

Regen runs on Vast.ai (cheapest reliable 4090) per the [[zeb-fleet-ops]]
pattern: keychain `vastai-api-key`, **rsync the worktree — never
clone-forge** (the [[stage-0-closure]] CUDA arm's rule), one GPU job per
machine, heartbeat logs ≥ 1/60s, `yes | vastai destroy` on completion.
Generator: `forge.eq.generate` with (new this session) write-time validity
assertions on every stored world, per-world posterior weights, and
chunk manifests with shas — chunked and resumable (skip-if-exists). Chunks
push as they land to a **new** HF dataset repo
(`jasonyandell/texas-42-joint-world-corpus-v2`, sibling of the
contaminated original; token per `docs/SECRETS.md`); the old repo stays up,
READMEs cross-link both directions with the #52 note. Interim
defense-in-depth regardless of regen:
`gus/model/dataset_seq_world.py` gains read-time validity filtering (the
`valid_world_indices` lift), so any training between now and full corpus
adoption auto-filters. Grading referee: a standalone read-side validity
scan (not the writer's own assertion) over every pushed chunk.

## Receipts

### Eval corpora regenerated + R2 graded (2026-07-15)

Vast 4090 (instance at $0.269/hr), `forge.eq.regen_corpus_v2` run:
`corpus_eval_20.pt` (20 games, 53 s, 1,504,000 worlds) and
[`corpus_v2_eval.pt`](https://huggingface.co/datasets/jasonyandell/texas-42-joint-world-corpus-v2) (20 games, 195 s, 1,584,000 worlds) both graded
**CLEAN** by the independent referee (`scripts/referee_worlds.py`): 0
invalid worlds, 0 decl-8 games; uploaded to the v2 HF repo with shas in
`MANIFEST.json`. The same referee grades the April `corpus_eval_20.pt`
**DIRTY**: 18.34% pooled invalid worlds, 2 decl-8 games — the #52
contamination and the #51 mix defect, one instrument, both directions.

**R2 graded: PASS.** `gus/eval/belief_ceiling.py` verbatim on the clean
eval corpus: **40.119%** top-1 (was 39.184% contaminated) — inside the
registered band, direction confirmed, biggest per-d_idx gains early-mid
hand. The proxy prior (39.949%) was calibrated to within 0.17pp. The old
number was the line measured through a corrupted posterior. Neither is an
information ceiling: both are what the rules alone say, and a reader of the
plays passes the line by 3.6 points ([[gus-clean-deck-2026-12-26]]).

### The referee crash that wasn't a verdict (2026-07-15)

The first regen attempt aborted with the referee reporting DIRTY on both
eval files — actually a `ModuleNotFoundError` crash (repo root missing
from `sys.path` when run as a script), conflated with a verdict by the
runner. Fixed both: the referee bootstraps its path; the runner
distinguishes referee crash (instrument bug) from DIRTY (corpus verdict).
Also fixed en route: an import-shadowing `UnboundLocalError` in the
generate CLI (caught by the first live launch, now covered by a CLI-level
end-to-end test) and a CUDA/CPU device mismatch in the write-time validity
check on the adaptive path (caught by the second launch, now covered by an
adaptive CLI smoke test).

### The fleet, the finish, and the manifest race (2026-07-15)

The full regen (112 files: 2 evals, 10 v2 train with weights, 100 v1
chunks, seeds 0–9999) completed in one evening on a **10-box 4090 fleet**
(1 long-running box + 9 provisioned by a teammate session on disjoint seed
ranges, $0.27–0.38/hr each, ≈ $3.5/hr fleet-wide, ~3.9 GPU-hours of
generation; total fleet spend ≈ $5). Payload delivery adapted to the local
5 Mbit/s uplink: one 135 MB tarball pushed once to a private HF dataset
(`mk5-fleet-payload`), pulled by each box over its own fast downlink —
rsync-per-box would have taken ~an hour and kept breaking on flaky hosts.
Five dud instances (docker create failures, dead SSH) were destroyed and
replaced during provisioning; all 10 working instances were destroyed
within minutes of the last upload.

**Grading**: R1/R3/R4/R5 graded from the repo's `MANIFEST.json`
(`scratch/otis-night2/grade_phase_r.py` on branch; output committed in the
#52 close): ALL PASS — 1,044,208,000 stored worlds, 0 invalid, 0 decl-8
games, 25,200 weighted decisions, referee shas on every file.

**One real incident**: with 10 concurrent writers, the per-chunk
read-modify-write of the shared `MANIFEST.json` lost 35 of 112 entries to
last-wins races (all 112 `.pt` files were on the repo; only the index
lied). Detected by a stall alert on the manifest count; repaired by
harvesting the authoritative on-box referee JSONs before teardown and
pushing one rebuilt manifest — referee shas matched all 77 surviving
entries exactly, so the repair is cross-validated. The runner now commits
race-free per-chunk sidecars (`manifest/<name>.json`) plus a final
`--assemble-manifest` fold; the lesson is filed on [[zeb-fleet-ops]]'s
pattern: **fleet writers must never share a mutable file on the repo.**

## Links

[[otis]] · [[otis-v0]] · [[count-fate-ledger]] · [[world-sampler-mrv-audit]] ·
[[belief-bayes-ceiling]] · [[stage-0-closure]] · [[zeb-fleet-ops]] ·
[[joint-world-tensor]] · [[run-artifacts-policy]] · [[huggingface-assets]] ·
[[w42-phase2-hidden-domino-threat-attribution]]
