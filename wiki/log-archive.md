# Log — archive

Rolled-out entries from `log.md`, oldest first, appended by `scripts/wiki_log_rotate.py` (the count lives in [[log]]'s digest). Same format, still greppable: `grep "^## \[" log-archive.md`. Newest entries live in [[log]].

---


## [2026-04-09 | a8bccfa | narration generator, rules primer, first Gemma contact]

First meaningful commit in `lem/`. Establishes the project's intent, scaffolding, and first evidence that a phone-class model can say anything coherent about Texas 42.

**Touched pages:** [[entities/lem]] [[entities/gemma-4-e2b]] [[entities/texas-42]] [[entities/forge]] [[topics/star]] [[topics/backwards-curriculum]] [[topics/rules-adapter]] [[topics/narration]] [[topics/k1-grading]] [[topics/r1-rationalization]] [[topics/expected-q-value]] [[topics/lora-unsloth]] [[experiments/first-gemma-contact]] [[sources/a8bccfa]]

**Added:** 14 pages — 4 entities, 8 topics, 1 experiment, 1 source digest.

**Frontier established:**
- LEM's north star is E[Q] delta vs. the bot it replaced, rising over training iterations.
- Two-stage plan: Stage 0 rules adapter → Stage 1 STaR on trick-6 decisions, with a backwards curriculum extending to earlier tricks.
- Base model: Gemma 4 E2B, Apache 2.0, 2.3B effective params, native thinking channel.
- First-contact result: identified trump, led suit, void status, and score math correctly; confused initial hand with remaining hand; misclassified 6-4 as trump under fives-trump. The errors motivate Stage 0 precisely.
- Rules primer commits to 55 testable facts — self-verifying ground truth for the Stage 0 Q&A corpus.

**Questions opened:**
- Does the rules primer stay in the system prompt forever or get distilled into weights?
- Are R1 rationalizations enough, or will later stages need DPO-style preference learning?
- What are the right LoRA hyperparameters for Gemma 4 E2B?
- What are the variance filter thresholds (`δ`, `σ_max`) for Stage 1 filtering?

---

## [2026-04-10 | 24ae55a | Stage 0 built, trained, and the v1 lessons captured (6bb8a40..24ae55a)]

Four commits completing Stage 0: infra, PEFT fix, training run, second contact, and OVERVIEW update.

**Touched pages:** [[entities/lem]] [[entities/gemma-4-e2b]] [[entities/modal]] [[entities/stage-0-adapter]] [[topics/rules-adapter]] [[topics/lora-unsloth]] [[topics/learned-by-playing]] [[experiments/stage-0-v1-training]] [[experiments/second-gemma-contact]] [[sources/6bb8a40]] [[sources/9571a7b]] [[sources/df73c8d]] [[sources/24ae55a]]

**Added:** 9 pages — 2 entities, 1 topic, 2 experiments, 4 source digests.

**Updated:**
- [[entities/lem]] — Progress section added, Stage 1 plan recorded.
- [[entities/gemma-4-e2b]] — Gemma4ClippableLinear PEFT incompatibility documented; bf16 requirement and L4 VRAM budget noted.
- [[topics/rules-adapter]] — Q&A corpus made concrete (3500 ex × 7 cats); primer 55/55 verified; "what transferred / what didn't" section added.
- [[topics/lora-unsloth]] — Full reproducible Stage 0 recipe added.

**Frontier shift:**
- Stage 0 v1 is complete end-to-end on Modal L4; adapter published to HuggingFace as `jasonyandell/gemma-4-e2b-texas42-stage0`.
- Hand-tracking transfers from Q&A to narration; trump membership does not — [[topics/learned-by-playing]] coined to name this gap.
- Training recipe now considered solved: ClippableLinear → nn.Linear patch + bf16 + gradient checkpointing + eval disabled + 1 epoch.

**Questions opened:** none.

---

## [2026-05-04 | local | burl-lab LM Studio SDK agent lane]

[[burl-lab]] gained a first integration slice for LM Studio's Python SDK
agent loop. The lab owns the replayable session journal, callbacks, and
tool execution; LM Studio provides local inference through `lmstudio-python`.

**Touched pages:** [[burl-lab]] [[index]] [[log]]

**Updated:**
- [[burl-lab]] now documents the LM Studio SDK lane: composed rendered system
  prompt plus seeded `board_snapshot()` user prompt into `model.act(...)`.
- The Move table records `LmStudioChatRequest`, `LmStudioChatResponse`, and
  `LmStudioChatError` as journaled wrapper events around SDK `.act()` runs,
  including prediction fragments and tool-call summaries.
- [[index]] now routes readers to burl-lab's LM Studio SDK agent lane
  alongside event-sourced sessions, rendered ToolSpec prompts, and HATEOAS
  tool advertisement.

**Frontier shift:** LM Studio integration starts as a server-side SDK agent
surface, not an MCP façade and not a raw REST stateful-chat wrapper. That
preserves the clean responsibility split: LM Studio supplies inference, while
burl-lab owns the experiment recipe, Python tool functions, callbacks, and
journaled tool-call lineage in `events.jsonl`.

**Questions opened:** none.

**Questions partially resolved:**
- LoRA hyperparameters for Stage 0: 1 epoch sufficient, bf16 required, rank/LR from Unsloth recipe. Stage 1 hyperparameters still open.

---

## [2026-04-10 | b99c64d | batch narration generator + A100 training + eval seeds]

Single commit. Small ingest: 5 page touches, first decision page added.

**Touched pages:** [[entities/lem]] [[entities/modal]] [[topics/narration]] [[decisions/eval-seed-holdout]] [[sources/b99c64d]]

**Added:** 2 pages — 1 decision, 1 source digest.

**Updated:**
- [[entities/lem]] — Stage 1 infrastructure subsection: batch generator stats, eval seed holdout, A100 switch.
- [[entities/modal]] — GPU selection section: L4 vs A100 rationale added.
- [[topics/narration]] — Batch mode section (200 seeds → 3148 examples in 8.5 min); Datasets produced section.

**Frontier shift:**
- Batch narration pipeline is operational; first concrete training-dataset scale numbers exist (3148 examples / 200 seeds).
- Eval seed holdout (900000–909999) is now a permanent rule — first formal decision page in the wiki.
- Stage 1 training moves from L4 to A100.

**Questions opened:** none.

## [2026-04-10 | 6e71df9 | STaR harness built; first smoke test passes; base-model K1 baseline measured (7538016..6e71df9)]

Four commits. STaR moves from plan to implementation; first K1 numbers land.

**Touched pages:** [[entities/lem]] [[entities/gemma-4-e2b]] [[entities/star-harness]] [[topics/star]] [[topics/k1-grading]] [[topics/r1-rationalization]] [[experiments/star-harness-5ex-smoke]] [[experiments/base-model-k1-baseline]] [[sources/7538016]] [[sources/f578bfa]] [[sources/8c5fbca]] [[sources/6e71df9]]

**Added:** 7 pages — 1 entity, 2 experiments, 4 source digests.

**Updated:**
- [[entities/lem]] — Stage 1 kickoff recorded; baseline finding noted.
- [[entities/gemma-4-e2b]] — K1 baseline (60% on 10 trick-6 decisions) added.
- [[topics/star]] — Implementation section added: 6-step flow, three runners, first measurements.
- [[topics/k1-grading]] — Equivalence clarified; first pass-rate measurements added.
- [[topics/r1-rationalization]] — Implementation note: R1 invoked on fail or illegal; vLLM batch mode.

**Frontier shift:**
- STaR is now implementation, not plan. Three runners: Modal harness, local llama.cpp debug runner, single-GPU vLLM loop (~4 min/iter on B200, ~8 min on H100).
- Base Gemma (no adapter) passes K1 at 60% on 10 trick-6 decisions. K1 ≡ argmax-tied action; many trick-6 decisions have obvious answers, so improvement headroom is smaller than Q&A gaps suggested.
- Smoke test (5 examples): 1 pass, 2 rationalized, 2 illegal-rationalized. 40% illegal rate matches hand-tracking errors from second-gemma-contact.

**Questions opened:**
- What is the actual K1 ceiling for trick-6 decisions? If many are near-unanimous-argmax, the ceiling may be well below 100%.

**Questions resolved:** none.

---

## [2026-04-10 | fb47ab3 | discard illegal traces instead of rationalizing them]

Single commit. Policy shift: R1 scope narrowed, illegal_rate promoted to first-class metric.

**Touched pages:** [[entities/star-harness]] [[topics/r1-rationalization]] [[topics/star]] [[decisions/discard-illegal-traces]] [[sources/fb47ab3]]

**Added:** 2 pages — 1 decision, 1 source digest.

**Updated:**
- [[entities/star-harness]] — inlined grading fns (Modal mount fix); three-branch grading table; illegal_rate wandb metric added.
- [[topics/r1-rationalization]] — scope narrowed to legal-fails only; supersedes ingest 4 claim that R1 runs on illegals.
- [[topics/star]] — 7-step flow (was 6); explicit discard step added between grade and rationalize.

**Frontier shift:**
- R1 no longer runs on illegal or parse-fail traces. Those are discarded: "reasoning about impossible states is poison."
- Illegality rate is now a first-class wandb metric and a free diagnostic for rules comprehension (high = more rules work needed; low = strategy focus appropriate).
- Insight credited to ClaudeAI in the source commit.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-10 | 576b694 | vLLM abandoned for HF batch generate; Stage 1 iteration 0 runs end-to-end (68a0416..576b694)]

Four commits. vLLM removed; first complete STaR iteration finishes on H100.

**Touched pages:** [[entities/lem]] [[entities/star-harness]] [[topics/star]] [[experiments/star-iter-0]] [[sources/68a0416]] [[sources/8724e93]] [[sources/d913932]] [[sources/576b694]]

**Added:** 5 pages — 1 experiment, 4 source digests.

**Updated:**
- [[entities/lem]] — Stage 1 iter-0 subsection; compute setup; vLLM abandonment lesson recorded.
- [[entities/star-harness]] — star_loop.py rewritten: vLLM out, HF generate in; ClippableLinear patch made unconditional.
- [[topics/star]] — Stage 1 iteration 0 section added; vLLM-out note in Implementation.

**Frontier shift:**
- vLLM abandoned in favour of HF `model.generate()` batch inference due to Gemma 4 transformers incompatibility. May reverse on future hardware.
- First full STaR iteration complete end-to-end: 30% K1 pass, 40% illegal, 15 min on H100, ~$1.
- Compute recipe solidified: H100 for full loop, A100 for training, CPU+llama.cpp for debug.

**Questions opened:**
- Will vLLM return once Gemma 4's transformers incompatibility is resolved, or is HF `model.generate()` the permanent simpler choice?

**Questions resolved:** none.

---

## [2026-04-10 | 26f5ddf | vLLM round 2 on B200 abandoned; SDPA + torch.compile + batching is the winning recipe (2c2b851..26f5ddf)]

Two commits. Second vLLM attempt, second revert. Performance recipe now settled.

**Touched pages:** [[entities/modal]] [[entities/gemma-4-e2b]] [[entities/star-harness]] [[topics/star]] [[sources/2c2b851]] [[sources/26f5ddf]]

**Added:** 2 pages — 2 source digests.

**Updated:**
- [[entities/modal]] — B200 added to GPU selection table.
- [[entities/gemma-4-e2b]] — vLLM 0.19.0 LoRA incompatibility with Gemma4ForConditionalGeneration's multimodal weight layout documented.
- [[entities/star-harness]] — Performance recipe section; second vLLM attempt and revert recorded.
- [[topics/star]] — Performance recipe note; second vLLM abandonment noted in Implementation.

**Frontier shift:**
- vLLM abandoned a second time. Root cause pinned: Gemma4ForConditionalGeneration's multimodal weight layout is incompatible with vLLM 0.19.0's LoRA path. Not a transient issue.
- Settled performance recipe: HF generate + SDPA + torch.compile(reduce-overhead) + left-padded batching → 120 tok/s on B200, 151s per 5-example iteration.
- Model loaded once per loop iteration, reused for both inference and R1 rationalization, stopped only for LoRA training.

**Questions opened:** none.

**Questions resolved:**
- "Will vLLM return once Gemma 4's transformers incompatibility is resolved?" — Resolved `26f5ddf`. The incompatibility is structural (multimodal weight layout); HF generate + SDPA is the committed stable path.

---

## [2026-04-11 | 5946c94 | scratchpad validation introduced; hit 64.5% invalid on iter-0; reverted to simple K1 (380f3fa..5946c94)]

Six commits in 14 minutes. First `retired` page in the wiki.

**Touched pages:** [[topics/scratchpad-validation]] [[topics/star]] [[topics/k1-grading]] [[entities/star-harness]] [[experiments/scratchpad-v2-iter0]] [[sources/380f3fa]] [[sources/c88582c]] [[sources/34775ca]] [[sources/b12fcec]] [[sources/78ba940]] [[sources/5946c94]]

**Added:** 8 pages — 1 topic (retired), 1 experiment (retired), 6 source digests.

**Updated:**
- [[topics/star]] — scratchpad attempt section added; revert note; random-subset sampling retained.
- [[topics/k1-grading]] — stricter grading attempted and shelved section added.
- [[entities/star-harness]] — scratchpad code retained but inactive; subset sampling retained.

**Frontier shift:**
- Scratchpad validation tried and reverted in 14 minutes. 64.5% invalid traces on 5-example run.
- Lesson: format-bootstrapping must precede fact-validation. A model cannot be asked to produce new structured output AND satisfy factual constraints on it in a single training step.
- Retained from the attempt: random-subset sampling per iteration for trace diversity.
- Simple K1 remains the active grading path; scratchpad code parked behind flags for later.

**Questions opened:**
- When will the model have learned the scratchpad format well enough to enable fact-validation? What mechanism will teach the format first?

**Questions resolved:** none.

---

## [2026-04-11 | efad16e | combined 7409-example dataset + 10 STaR iterations complete (30% → 36-42% plateau) (ff0d0d2..efad16e)]

Two commits. Stage 1 first-phase milestone reached.

**Touched pages:** [[entities/lem]] [[entities/gemma-4-e2b]] [[entities/star-harness]] [[topics/star]] [[topics/k1-grading]] [[topics/learned-by-playing]] [[experiments/star-10-iterations]] [[sources/ff0d0d2]] [[sources/efad16e]]

**Added:** 3 pages — 1 experiment, 2 source digests.

**Updated:**
- [[entities/lem]] — Stage 1 10-iter subsection; 10 adapters on HF; ~$15 total compute cost.
- [[entities/gemma-4-e2b]] — KV-sharing architecture quirk documented: layers 15-34 have no k/v projections; resolves "missing keys" LoRA warning.
- [[entities/star-harness]] — chained Modal runs documented; B200 cost breakdown (~$0.26/iter).
- [[topics/star]] — 10-iter results table; plateau characterization (36-42%); chaining note.
- [[topics/k1-grading]] — pass-rate progression across 10 iterations added.
- [[topics/learned-by-playing]] — "First evidence" section: 12-pt improvement over baseline, plateau established.

**Frontier shift:**
- 10 STaR iterations complete: K1 pass rate 30% → 42% peak, settling in 36-42% band. Stage 1 first phase plateaued.
- Dataset grew from 3148 → 7409 examples at iter 5, correlated with first 42% reading.
- B200 settled as compute platform: ~$0.26/iter, ~$15 for all 10.
- KV-sharing architecture: Gemma 4 E2B layers 15-34 have no k/v projections; the "LoRA missing keys" warning is expected and benign.
- Candidate next steps logged in OVERVIEW: more data diversity, scratchpad-validation once format is bootstrapped, or larger base model.

**Questions opened:**
- How much of the 30→42% gain is strategy vs rules internalization? (illegal_rate per-iter not tracked in this run.)
- Can the plateau be broken by (a) more data diversity, (b) scratchpad-validation once format is bootstrapped, or (c) a larger base model?

**Questions resolved:**
- "LoRA adapter missing keys for layers 15-34" — Resolved `efad16e`. KV-sharing architecture of Gemma 4 E2B: those layers have no k/v projections by design. Adapter is complete.

---

## [2026-04-11 | 908773a | 15 iterations complete, plateau at 38-42%, 11k narrations generated]

Single commit. Stage 1 first-phase plateau confirmed and named.

**Touched pages:** [[entities/lem]] [[topics/star]] [[topics/k1-grading]] [[topics/learned-by-playing]] [[experiments/star-10-iterations]] [[sources/908773a]]

**Added:** 1 page — 1 source digest.

**Updated:**
- [[entities/lem]] — Stage 1 extended to 15 iters; total cost $25; 15 adapters on HF; pool 11,672; plateau-ceiling hypothesis stated.
- [[topics/star]] — results section extended through iter 14; plateau confirmed; ceiling-hypothesis paragraph added.
- [[topics/k1-grading]] — Ceiling hypothesis section: ~40% is likely the K1-without-fact-verification ceiling.
- [[topics/learned-by-playing]] — Refined claim: learning-by-playing saturates without a fact-verification signal.
- [[experiments/star-10-iterations]] — Title updated to "STaR Stage 1: 15 Iterations"; 5 new table rows; plateau-confirmed section; open directions updated.

**Frontier shift:**
- Plateau at 38-41% confirmed across 15 iterations. No upward trend in the final 5.
- Ceiling hypothesis named: K1 grading without fact-verification is the limiting factor. The model may learn wrong game-facts that coincidentally produce correct argmax plays, making further K1 gains impossible without structural change.
- 15 adapters on HuggingFace; narration pool at 11,672 examples; total cost ~$25.

**Questions opened:** none (existing "plateau-breaking" question from ingest 9 is refined by this data).
**Questions resolved:** none.

---

## [2026-04-11 | 7f1994e | public state block after every trick — played dominoes, count status, hand]

Single commit. Narration gains v3 format; a design philosophy is codified as a decision.

**Touched pages:** [[entities/lem]] [[topics/narration]] [[decisions/public-state-block]] [[sources/7f1994e]]

**Added:** 2 pages — 1 decision, 1 source digest.

**Updated:**
- [[entities/lem]] — Narration v3 subsection added under Progress.
- [[topics/narration]] — Post-trick public state block section: dominoes played, count status, remaining hand; ~60 tok/trick, ~300 extra per prompt.

**Frontier shift:**
- Narration v3: a structured public-state block is appended after each trick. State visible at the real table belongs to the narrator, not the model.
- Design philosophy codified: model capacity is reserved for strategy, not bookkeeping. This is the 3rd decision page in the wiki.

**Questions opened:** none.

**Questions resolved:**
- "How much trick-state to restate each trick?" — Resolved `7f1994e` (implicit question from a8bccfa open-voice notes; never formally logged). Answer: full public-state block after every trick (~60 tok), covering dominoes played, count, and remaining hand.

---

## [2026-04-11 | 43009a4 | Stage 0 v2 Kerry curriculum + adapter eval (f8cdbe7..43009a4)]

Two commits. Stage 0 gets a v2; third-contact eval shows meaningful progress.

**Touched pages:** [[entities/lem]] [[entities/gemma-4-e2b]] [[entities/kerry-adapter]] [[topics/rules-adapter]] [[topics/kerry-curriculum]] [[experiments/third-gemma-contact]] [[sources/f8cdbe7]] [[sources/43009a4]]

**Added:** 5 pages — 2 entities, 1 topic, 1 experiment, 2 source digests.

**Updated:**
- [[entities/lem]] — Stage 0 v2 Kerry subsection added under Progress.
- [[entities/gemma-4-e2b]] — third-contact bullet added.
- [[topics/rules-adapter]] — Stage 0 v2 Kerry section; eval progression table added.

**Frontier shift:**
- Stage 0 v2 uses Kerry Newberry's Learner's Guide curriculum (15k examples, A/B/C/D categories). Trained in 150 steps on B200.
- Third-contact eval vs second: trump non-membership NOW CORRECT for 6-2/6-1. Trump membership error narrowed to single stubborn case (6-4 under fives). Strategic reasoning dramatically deeper.
- Kerry adapter is the active Stage 0 base; original stage-0-adapter is now a legacy checkpoint.

**Questions opened:**
- Why does 6-4 stay stubbornly misidentified as trump under fives? Hypothesis: model conflates 6-4's count-domino status (10 points, contains a 4) with trump membership.

**Questions resolved:** none.

---

## [2026-04-11 | 8c1bb14 | Stage 0 progression Kerry → v3: plateau was curriculum-bound, v3 STaR peaks 48% (a2498e4..8c1bb14)]

Three commits, ~90 min. Plateau reframed; new ceiling record set.

**Touched pages:** [[entities/lem]] [[entities/kerry-adapter]] [[entities/gemma-4-e2b]] [[entities/v3-adapter]] [[topics/rules-adapter]] [[topics/star]] [[topics/trump-drilling]] [[topics/learned-by-playing]] [[experiments/stage-0-progression-star]] [[sources/a2498e4]] [[sources/601f622]] [[sources/8c1bb14]]

**Added:** 6 pages — 1 entity, 1 topic, 1 experiment, 3 source digests.

**Updated:**
- [[entities/lem]] — Kerry + v3 progression; plateau reframed as curriculum-bound.
- [[entities/kerry-adapter]] — superseded-by-v3 note added.
- [[entities/gemma-4-e2b]] — v3-adapter note under third-contact.
- [[topics/rules-adapter]] — v3 section + progression table (v1/Kerry/v3).
- [[topics/star]] — Kerry STaR + v3 STaR section; revised ceiling framing.
- [[topics/learned-by-playing]] — Revised claim: drilling raises the floor; playing improves above it.

**Frontier shift:**
- Stage 0 progression confirmed: v1 avg/peak/illegal = 37/42/33; Kerry = 43/46/12; v3 = 44/48/13. Each curriculum round raises the floor.
- Ingest-10 K1-ceiling hypothesis weakened: Stage-0-quality is the dominant constraint, not K1 grading itself.
- Best adapter: v3 star-iter2 at 48% K1 pass rate.
- kerry-adapter superseded by v3-adapter as active Stage 0 base.

**Questions opened:** none.

**Questions resolved:**
- "Can the Stage 1 plateau be broken by more data diversity, scratchpad-validation, or a larger base model?" — PARTIALLY RESOLVED @ `8c1bb14`. The "better Stage 0 curriculum" path (not on the original list) breaks the plateau: v3 peaks at 48% vs v1's 42%. Options (a) and (c) from the original question remain untested.

---

## [2026-04-13 | 2f11f32 | Stage 0 v4 game-context Q&A — model knows Texas 42 (67% overall, is_trump 100%) (4729dad..2f11f32)]

Four commits. Major eval milestone; two eval bugs fixed; new decision page.

**Touched pages:** [[entities/lem]] [[entities/gemma-4-e2b]] [[entities/v4-adapter]] [[topics/rules-adapter]] [[topics/game-context-qa]] [[decisions/flexible-grader]] [[experiments/stage-0-v4-comprehension-eval]] [[sources/4729dad]] [[sources/1d3e1b7]] [[sources/3c33e86]] [[sources/2f11f32]]

**Added:** 6 pages — 1 entity, 1 topic, 1 experiment, 1 decision, 4 source digests.

**Updated:**
- [[entities/lem]] — Stage 0 v4 subsection added.
- [[entities/gemma-4-e2b]] — v4 eval note; "no longer hallucinates Bridge" recorded.
- [[topics/rules-adapter]] — v4 section + progression note.

**Frontier shift:**
- Stage 0 v4 pivots from flashcard Q&A to game-context Q&A (5 types from real game records, ~170 tok prompts). Thinking mode DISABLED — eliminates "this is Bridge" hallucination.
- Two eval bugs found and fixed: Gemma 4 uses `<turn|>` (token 106) for EOS; left-pad slicing must use `input_ids.shape[1]`.
- Flexible grader decision: extract facts from free-form responses rather than rigid pattern match. Moved legal_moves eval 0% → 70% on the same model responses.
- Held-out eval (100 examples): 67% overall, is_trump 100%, where_is 90%, legal_moves 70%, count_status 60%, what_beats 15%.
- v3-adapter superseded; v4-adapter is the active Stage 0 base.

**Questions opened:**
- Is what_beats (15%) under-trained, or is ranking fundamentally harder than membership for this model?

**Questions resolved:**
- "Why does 6-4 stay stubbornly misidentified as trump under fives?" — Resolved `3c33e86`. v4 eval shows is_trump at 100% on held-out set; the 6-4 error is gone.

---

## [2026-04-16 | 3465e29 | Stage 0 v5 — pivot base to Qwen 3 1.7B (100% vs Gemma 60%)]

Single commit. Major pivot: base model changes for the first time.

**Touched pages:** [[entities/lem]] [[entities/gemma-4-e2b]] [[entities/qwen3-1.7b]] [[entities/v5-adapter]] [[topics/rules-adapter]] [[topics/game-context-qa]] [[decisions/base-model-pivot-qwen]] [[sources/3465e29]]

**Added:** 4 pages — 2 entities, 1 decision, 1 source digest.

**Updated:**
- [[entities/lem]] — Stage 0 v5 Qwen pivot subsection added.
- [[entities/gemma-4-e2b]] — status flipped to `retired-as-base`; architectural reasons for retirement noted.
- [[topics/rules-adapter]] — v5 Qwen section + 5-version progression table.
- [[topics/game-context-qa]] — corpus portability note: game-context Q&A transfers to Qwen without modification.

**Frontier shift:**
- Base model pivots from Gemma 4 E2B → Qwen 3 1.7B. Comprehension: 100% vs Gemma's 60% on same eval_v5.
- Throughput: 36K tok/s on B200, ~19 min/training run.
- t42-hv08 (B200 underutilization) resolved: was a model-architecture problem, not a GPU tuning problem.
- Gemma pipeline retained as legacy; all new work targets Qwen.
- Full adapter superseded chain: stage-0-adapter → kerry-adapter → v3-adapter → v4-adapter → v5-adapter (active).

**Questions opened:** none.

**Questions resolved:**
- "Is fact-verification the only way forward past the plateau?" (implicit question from ingest 10 ceiling hypothesis) — Resolved `3465e29`. Better base model + better curriculum lifts the ceiling without fact-verification. Scratchpad validation remains an option but is not proven necessary.

---

## [2026-04-17 | be7efc4 | LEM finale — v9 (14 categories + verifier), v10 (joint rationalization), 14B capacity, SFT mask fix (b857299..be7efc4)]

Three commits. **Last LEM ingest.** Replay moves to Burl after this entry.

**Touched pages:** [[entities/lem]] [[entities/v5-adapter]] [[entities/v9-adapter]] [[entities/v10-adapter]] [[entities/qwen3-1.7b]] [[entities/qwen3-14b]] [[topics/rules-adapter]] [[topics/game-context-qa]] [[topics/r1-rationalization]] [[topics/rationalization-verifier]] [[topics/single-fact-enumeration]] [[experiments/stage-0-v9-14categories]] [[experiments/qwen-14b-capacity]] [[experiments/v10-maskfix-breakthrough]] [[decisions/sft-completion-only-loss]] [[sources/b857299]] [[sources/0c7392f]] [[sources/be7efc4]]

**Added:** 11 pages — 3 entities, 2 topics, 3 experiments, 1 decision, 3 source digests.

**Updated:**
- [[entities/lem]] — v7-v10 + 14B + maskfix subsection; LEM end-state recorded.
- [[entities/v5-adapter]] — superseded-by-v9 note.
- [[entities/qwen3-1.7b]] — full adapter lineage recorded.
- [[topics/rules-adapter]] — v7-v10 + maskfix section; complete 10-version progression table.
- [[topics/game-context-qa]] — expanded to 14 categories in v9.
- [[topics/r1-rationalization]] — rationalization-SFT bootstrap via v10 joint training.

**Frontier shift (LEM end-state):**
- v9: 14 Q&A categories + rationalization verifier (6 engine checks).
- v10: joint-trained comprehension + upweighted rationalizations → 55/100 bot-match, 96/100 legal.
- 14B capacity experiment: 97/100 rationalization; visibility_audit 0% on both 1.7B and 14B — structural gap, not capacity.
- Mask fix: TRL default SFTConfig diluted answer gradient ~9× with memorized prompt tokens; prompt/completion format auto-enables completion-only loss. Bot-match unchanged at 55/100 → not a gradient problem.
- Best adapter: v10-maskfix at 86% comprehension (= 14B v9 quality at 1/3 cost).
- Next lever is capacity or STaR iteration, not more SFT.

**Questions opened:**
- Does 14B's 97/100 rationalization survive the mask fix?
- What breaks the 55/100 bot-match ceiling? (Capacity? Actual STaR iteration?)

**Questions resolved:**
- "When will the model have learned the scratchpad format well enough to enable fact-validation?" — Resolved `0c7392f`. The rationalization format was bootstrapped via v10 joint training — a different mechanism than scratchpad validation, but the same underlying principle (format-bootstrap before fact-checking). Scratchpad per se remains shelved; the principle succeeded.

---
*LEM replay complete. 16 ingests, 2026-04-09 → 2026-04-17.*

---

## [2026-04-18 | 8d26e0d | Burl introduction — sibling project to LEM, vocabulary cleanup]

Single commit. **First Burl ingest.** Wiki gains a second project and its first trail page.

**Touched pages:** [[entities/forge]] [[entities/gemma-4-e2b]] [[entities/burl]] [[entities/zeb]] [[entities/engine]] [[topics/tool-orchestration]] [[trails/lem-to-burl-handoff]] [[sources/8d26e0d]]

**Added:** 6 pages — 3 entities, 1 topic, 1 trail, 1 source digest.

**Updated:**
- [[entities/forge]] — three-way vocabulary split codified: solver / E[Q] framework / E[Q] bot.
- [[entities/gemma-4-e2b]] — active-in-burl note added: retired as LEM base but active in Burl for agentic reasons.

**Frontier shift:**
- Burl is a sibling project to LEM: tool-using Texas 42 agent with a different base, training shape, eval, and product slot.
- Tool orchestration is Burl's philosophical core: engine has authority on rules, Zeb on beliefs, Burl reasons between and commits.
- Zeb (3.3M-param belief model) is now a first-class wiki entity.
- Engine (TS src/core/) is now a first-class wiki entity — authoritative on rules/legality/state.
- Gemma 4 E2B is simultaneously retired-as-lem-base and active-in-burl: same model, two different use cases.
- Forge vocabulary is now precise: solver ≠ E[Q] framework ≠ E[Q] bot.
- First trail page: [[trails/lem-to-burl-handoff]] makes the project transition navigable.

**Questions opened:**
- Will tool-use let a 2B-class model play competently without the comprehension curriculum LEM required?
- Is retry-on-illegal cheap enough in practice to be Burl's error-correction strategy?
- Does the model know WHEN to call which tool?

**Questions resolved:** none.

---

## [2026-04-19 | 3781dce | Burl Moves 1-4 — harness, Zeb parked, Move 3 base 70% K1, Move 4 R3 spike 88.9% (d9baf3b..3781dce)]

Three commits. Burl premise survives first contact; native format unlocks full tool surface.

**Touched pages:** [[entities/burl]] [[entities/zeb]] [[entities/gemma-4-e2b]] [[topics/tool-orchestration]] [[experiments/zeb-calibration-eval]] [[experiments/burl-move3-base]] [[experiments/burl-move4-native-spike]] [[decisions/zeb-parked-eq-primitive]] [[decisions/native-tool-use-format]] [[sources/d9baf3b]] [[sources/4b3ba3d]] [[sources/3781dce]]

**Added:** 8 pages — 3 experiments, 2 decisions, 3 source digests.

**Updated:**
- [[entities/burl]] — Moves 1-4 shipped section.
- [[entities/zeb]] — Parked-for-Burl section; advertised 72% top-1 was inflated (hidden-only 39%).
- [[entities/gemma-4-e2b]] — Burl-side findings: Move 3 failure modes, Move 4 results.
- [[topics/tool-orchestration]] — First results section; full tool surface table with parked markings.

**Frontier shift:**
- Burl premise confirmed at first contact: base 2B Gemma plays legally at 70% K1 zero-shot via tool-use (Move 3).
- Native tool-use format unlocks 88.9% K1 + 88.9% bot-match on same 10-decision eval (Move 4). Tool breadth real: eq_outcome_distribution called 15×, trump_declared 9×.
- Zeb parked: advertised 72% top-1 was whole-game; hidden-only accuracy is 39%. E[Q] N=10 PDF replaces Zeb as Burl belief primitive.
- Harness bends to model grammar: native format is Gemma's post-trained tool-use style. XML-only → is_legal; native → full surface.
- Lesson: always audit what denominator an ML headline uses.

**Questions opened:** none.

**Questions resolved:**
- "Will tool-use let a 2B-class model play competently without the comprehension curriculum?" — PARTIALLY RESOLVED `3781dce`. Yes at 70% K1 base / 88.9% native on 10-decision eval. Needs larger eval.
- "Is retry-on-illegal cheap enough in practice?" — RESOLVED `4b3ba3d`. Move 3 had 0 retries. Yes.
- "Does the model know WHEN to call which tool?" — RESOLVED (split) `3781dce`. No for XML (only calls is_legal); yes for native (uses full surface).

---

## [2026-04-19 | 789e14d | Burl Phase 1-4 iter-0 pipeline — regressed 10pp, learned something (b8116b5..789e14d)]

Four commits. First full Burl STaR iteration end-to-end. Regression diagnosed; B4 fix identified.

**Touched pages:** [[entities/burl]] [[entities/gemma-4-e2b]] [[entities/burl-iter0-adapter]] [[topics/tool-orchestration]] [[topics/star]] [[experiments/burl-phase1-primer]] [[experiments/burl-phase2-starcorpus]] [[experiments/burl-iter0-eval]] [[decisions/primer-tradeoff]] [[sources/b8116b5]] [[sources/fd6032b]] [[sources/0168210]] [[sources/789e14d]]

**Added:** 9 pages — 1 entity, 3 experiments, 1 decision, 4 source digests.

**Updated:**
- [[entities/burl]] — Moves 1-4 shipped; Phases 1-4 + iter-0 added.
- [[entities/gemma-4-e2b]] — Phase 1-4 findings on Burl side.
- [[topics/tool-orchestration]] — Updated with iter-0 results and regression context.
- [[topics/star]] — Burl STaR pipeline added alongside LEM section.

**Frontier shift:**
- First Burl STaR iteration complete end-to-end. Result: 60% bot-match — regressed 10pp from Layer-1's 70% and 29pp from the native spike's 88.9%.
- Diagnosis: iter-0 adapter baked the eq-shy pathology from Layer-1 corpus into weights. The primer taught rules but also trained the model to over-rely on E[Q] rather than commit.
- vLLM-LoRA blocker resolved via hf_overrides (Gemma4ForCausalLM). Pipeline unblocked.
- Primer trade-off codified: full primer → rules knowledge + eq-shy; trimmed primer → B4's planned fix.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-19 | 09b841e | iter-1 — trimmed primer + SFT, mixed result]

Single commit. Trimmed primer partially fixes eq-shy but exposes a new failure mode.

**Touched pages:** [[entities/burl]] [[entities/burl-iter1-adapter]] [[experiments/burl-iter1-mixed]] [[decisions/commit-discipline]] [[sources/09b841e]]

**Added:** 4 pages — 1 entity, 1 experiment, 1 decision, 1 source digest.

**Updated:**
- [[entities/burl]] — iter-1 subsection added.

**Frontier shift:**
- Trimmed primer (500 words vs 1549): reduces eq-shy, amplifies reasoning depth — but drops commit discipline. 5/10 decisions retry-exhausted (model loops rather than plays).
- On the 5 completed decisions: 80% bot-match, -0.76 eq_delta — spike-v2 quality level.
- Key lesson: commit discipline is load-bearing in the primer. Dropping the primer entirely removes it. The path forward is tuning the primer to preserve commit discipline while shedding eq-shy.
- Session cost: $1.37 iter-1 / $3.22 total.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-19 | b5d05de | iter-2 prep cluster — four parallel workstreams staged (f164796..b5d05de)]

Eight commits. Infrastructure sprint; no adapter trained. Four workstreams scaffolded for iter-2/iter-3.

**Touched pages:** [[entities/burl]] [[entities/haiku-4-5]] [[topics/eq-gate-star]] [[topics/ls-mixture]] [[topics/rules-as-tools]] [[topics/reference-trace-distillation]] [[sources/f164796]] [[sources/3414507]] [[sources/b3a27e2]] [[sources/1f13f92]] [[sources/761587c]] [[sources/80704f0]] [[sources/eebcae5]] [[sources/b5d05de]]

**Added:** 13 pages — 1 entity, 4 topics, 8 source digests.

**Updated:**
- [[entities/burl]] — iter-2 prep subsection; four staged workstreams noted.

**Frontier shift:**
- Four parallel workstreams staged for iter-2/iter-3, none yet run end-to-end:
  1. [[topics/eq-gate-star]] — gate STaR keep on E[Q] delta, not just K1 match
  2. [[topics/ls-mixture]] — mix legal-but-suboptimal traces into SFT to train commit discipline
  3. [[topics/rules-as-tools]] — expose rules engine as callable tools rather than baking into primer
  4. [[topics/reference-trace-distillation]] — distill Haiku 4.5 reference traces into Gemma via SFT
- [[entities/haiku-4-5]] introduced as reference-trace teacher. N=30 run: 72.4% bot-match. Zero usage of conditional_outcome — interesting constraint for distillation corpus design.
- No adapter trained this cluster.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-20 | c2aa3a7 | iter-3 prep — enable_primer three-mode flag, rules_tools threaded, async concurrency (c698091..c2aa3a7)]

Five commits. Second consecutive infrastructure sprint; no adapter trained.

**Touched pages:** [[entities/burl]] [[sources/c698091]] [[sources/abb1b3d]] [[sources/65c749c]] [[sources/faefca7]] [[sources/c2aa3a7]]

**Added:** 5 pages — 5 source digests.

**Updated:**
- [[entities/burl]] — iter-3 prep subsection added.

**Frontier shift:**
- `enable_primer` three-mode flag: off / trim / full. Enables iter-3 to run controlled experiments across all three primer conditions in a single harness.
- `enable_rules_tools` threaded end-to-end. Rules-as-tools workstream wired and ready.
- Async STaR rollout concurrency prepped. Iter-3 run itself comes in B7.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-19 | dbadb5f | iter-3 winner + selfplay arena + iter-4 null + Opus lock (35c75ff..dbadb5f)]

Five commits, ~90 min. Major milestone: iter-3-rules is the winning Burl adapter.

**Touched pages:** [[entities/burl]] [[entities/gemma-4-e2b]] [[entities/iter3-rules-adapter]] [[entities/selfplay-arena]] [[topics/rules-as-tools]] [[topics/preserve-thoughts]] [[topics/conditional-outcome-structural-nonuse]] [[experiments/iter3-comparison]] [[experiments/iter4-null-preserve-thoughts]] [[experiments/opus-vs-haiku-arena]] [[sources/35c75ff]] [[sources/2830be0]] [[sources/20f4fa2]] [[sources/39aafaf]] [[sources/dbadb5f]]

**Added:** 12 pages — 2 entities, 2 topics, 3 experiments, 5 source digests.

**Updated:**
- [[entities/burl]] — iter-3 winner + iter-4 null + arena + Opus lock subsections.
- [[entities/gemma-4-e2b]] — iter-3-rules bullet on Burl side.
- [[topics/rules-as-tools]] — Validated section: 90% bot-match confirms tools-replace-memorization.

**Frontier shift:**
- **iter-3-rules is the winning Burl adapter: 90% bot-match, 0 retry-exhausted, 100% first-legal.** Rules-as-tools + no primer. trick_winner_if usage UP after SFT — validates the tools-replace-memorization hypothesis.
- iter-4 preserve_thoughts: null result. Byte-identical A/B output. Hypothesis: LoRA rank 16 is capacity-saturated; preserve_thoughts signal has nowhere to go.
- Selfplay arena ships. First match: Opus 7 / Haiku 0 on seed 900010. Opus uses 1× trump_declared vs Haiku 24× — dramatic tool-economy delta.
- conditional_outcome structurally unused: 145+ decisions across 4 models, 0 calls. Design signal that the tool may not be needed.
- Cumulative cost: $20.50 / $40 budget.

**Questions opened:** none.

**Questions resolved:**
- "Does the primer tradeoff resolve?" — YES: rules-as-tools + no primer → 90% bot-match. Full primer → 70%. The tradeoff resolves firmly toward removing the primer when tools cover rules.
- "Will native tool-use + rules-as-tools hit target?" — YES on 10-decision eval at 90%.

---

## [2026-04-19 | edf86e9 | MLX-LM local path + SFTConfig max_seq_length=4096 fix (6fea6ab..edf86e9)]

Two commits. Local inference path added; iter-4 null diagnosis corrected.

**Touched pages:** [[entities/burl]] [[entities/mlx-lm]] [[topics/preserve-thoughts]] [[experiments/iter4-null-preserve-thoughts]] [[decisions/sft-max-seq-length]] [[sources/6fea6ab]] [[sources/edf86e9]]

**Added:** 3 pages — 1 entity, 1 decision, 2 source digests.

**Updated:**
- [[entities/burl]] — MLX-LM local path + SFT truncation reframe subsections.
- [[topics/preserve-thoughts]] — reframed: null was truncation artifact, not LoRA capacity limit.
- [[experiments/iter4-null-preserve-thoughts]] — status retired/reframed; LoRA capacity hypothesis superseded.

**Frontier shift:**
- Burl pipeline can now run locally on Apple Silicon via mlx-lm: 1.86× wall vs Modal, ~10 GB at rank 4.
- iter-4 preserve_thoughts null reframed: TRL default max_seq_length=1024 clipped thought-bearing rows (median 2054, max 4210). The A/B was byte-identical because both branches had zero thought content in training. Parallel to LEM's sft-completion-only-loss trap — TRL defaults are a recurring gradient sink.
- LoRA rank-16 capacity-saturated hypothesis from B7 is no longer privileged. Iter-5 will test cleanly with max_seq_length=4096.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-20 | 0545342 | candlewax/iter-5 cluster — reasoning-coherence bottleneck named, MLX batch 16× (1efb9c5..0545342)]

Eight commits. Three parallel threads: iter-5 evals, MLX perf, candlewax spike.

**Touched pages:** [[entities/burl]] [[entities/mlx-lm]] [[entities/candlewax-spike]] [[topics/tool-orchestration]] [[topics/candlewax]] [[topics/reasoning-coherence-verification]] [[experiments/iter5-e1-rank-sweep]] [[experiments/iter5-e2-candlewax-null]] [[experiments/batch-throughput-bench]] [[experiments/candlewax-spike-e2e]] [[sources/1efb9c5]] [[sources/ceca203]] [[sources/7321952]] [[sources/ed3cfc3]] [[sources/b0952a2]] [[sources/6a97d55]] [[sources/aeafe22]] [[sources/0545342]]

**Added:** 14 pages — 2 entities, 2 topics, 4 experiments, 8 source digests.

**Updated:**
- [[entities/burl]] — iter-5 E1/E2 + candlewax subsections; reasoning-coherence bottleneck.
- [[entities/mlx-lm]] — batch ceiling updated: 43 → 1334 tok/s (16×) after batching fix.
- [[topics/tool-orchestration]] — reasoning-coherence verification as next architectural lever.

**Frontier shift:**
- iter-5 E1 (rank-16, preserve_thoughts, truncation fix): 70% bot-match, -2.83 eq_delta. First clean preserve_thoughts adapter; still below iter-3-rules 90%.
- iter-5 E2 (candlewax-aware null): bimodality at tool surface doesn't change behavior. Candlewax not yet integrated into training loop.
- **Reasoning-coherence verification identified as the bottleneck.** Model produces syntactically valid traces that are semantically incoherent; K1 grading cannot filter these.
- MLX batch ceiling: 43 → 1334 tok/s (16×). Local iteration now competitive with Modal for small runs.
- **Candlewax spike E2E**: Qwen 3.6-35B-A3B via mlx-vlm reasoning-coherence verifier works end-to-end. Pivots away from LLM-as-reasoner approach.
- PRACTICALITIES.md split; 8 practicalities captured.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-23 | 1bf1885 | Burl finale — chat-template fix, wax_museum, belief_trajectory, Gus first appearance (54f7776..1bf1885)]

Three commits (2026-04-20 → 2026-04-23). **Last Burl ingest.** Replay moves to Gus after this entry.

**Touched pages:** [[entities/burl]] [[entities/zeb]] [[entities/gus]] [[entities/wax-museum]] [[entities/belief-trajectory]] [[topics/conditional-outcome-structural-nonuse]] [[decisions/gemma-tool-response-shape]] [[experiments/chat-template-fix-validation]] [[sources/54f7776]] [[sources/d858781]] [[sources/1bf1885]]

**Added:** 7 pages — 3 entities, 1 decision, 1 experiment, 3 source digests.

**Updated:**
- [[entities/burl]] — chat-template confound + wax_museum + belief_trajectory + Gus first appearance subsections.
- [[entities/zeb]] — Gus supersedes Zeb as Burl's belief source.
- [[topics/conditional-outcome-structural-nonuse]] — reframed: 0/145 calls was environment confound (tool responses invisible); question now is whether model uses conditional_outcome when actually visible.

**Frontier shift (Burl end-state):**
- **Chat-template confound discovered and fixed**: Gemma 4's Jinja template silently dropped `role="tool"` messages. Every pre-fix Burl rollout (conditional_outcome=0/145, three A/B runs, all adapter bot-match scores) had invisible tool responses. Post-fix base Gemma: 5/5 bot-match on N=5 held-out with faithful numeric quoting.
- This reframes the entire Burl replay: all bot-match numbers below 100% may reflect environment failures, not model failures.
- **Three TRL/template traps now documented**: sft-completion-only-loss (LEM), sft-max-seq-length (Burl iter-4), gemma-tool-response-shape (Burl B10).
- wax_museum harness ships: hard-gated HATEOAS with three extension hooks (system_prompt_transform, preload_tool_calls, menu_override).
- belief_trajectory tool wires Gus's calibrated belief head into Burl. Gus supersedes Zeb.
- Gus (stub) first appears in the wiki — handoff to Gus replay session.

**Questions opened:**
- Does the model use conditional_outcome when tool responses are actually visible (post chat-template fix)?

**Questions resolved:** none.

---
*Burl replay complete. 10 ingests (B1–B10), 2026-04-18 → 2026-04-23.*

---

## [2026-04-23 | 31e10ef | Gus kickoff — joint-world tensor + BUILD_PLAN, 5-head LAMIR-ready (42a7535..31e10ef)]

Two commits. **First Gus ingest.** Third sibling project introduced.

**Touched pages:** [[entities/gus]] [[entities/joint-world-tensor]] [[topics/student-distillation]] [[topics/lamir1]] [[experiments/gus-joint-world-tire-kick]] [[sources/42a7535]] [[sources/31e10ef]]

**Added:** 6 pages — 1 entity, 2 topics, 1 experiment, 2 source digests.

**Updated:**
- [[entities/gus]] — expanded from Burl-era stub; full project description, 5-head architecture, BUILD_PLAN staging.

**Frontier shift:**
- Gus is the third sibling project alongside LEM and Burl. Skips the reasoning channel entirely; distills [[forge]]'s E[Q] oracle via supervised multi-head transformer.
- 5-head output targets: belief / V / π_me / Q / π_opp (π_opp deferred). All targets are LAMIR-ready.
- [[entities/joint-world-tensor]] enables look-ahead without oracle calls — packed game-state representation.
- BUILD_PLAN commits to v0 → v1 → v2 training staging.
- Entities index now has three project sections: LEM / Burl / Gus.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-20/21 | 3c02d10 | Gus student scaffolding — v0 MLP → v1 transformer → 4-head → 1000g v2 (c04bda3..3c02d10)]

Five commits (2026-04-20/21). Gus v0 through v2 student training fully exercised.

**Touched pages:** [[entities/gus]] [[topics/dense-q-supervision]] [[experiments/gus-v0-v1-belief]] [[experiments/gus-4head-baseline]] [[experiments/gus-v2-voids-1000g]] [[sources/c04bda3]] [[sources/8dbf7f3]] [[sources/da21f52]] [[sources/2e4f586]] [[sources/3c02d10]]

**Added:** 9 pages — 1 topic, 3 experiments, 5 source digests.

**Updated:**
- [[entities/gus]] — v0→v1→v2 Progress subsection added with full metric tables.

**Frontier shift:**
- **v0 MLP (c04bda3)**: 183-dim flat features, ~200K params, 100g corpus. Peak eval 34.6% (chance 33.3%), train 100% — severe overfit. Architecture confirmed; data is the bottleneck.
- **v1 transformer (8dbf7f3)**: replaces bag-of-masks with attention over tokenized play sequences (33 tokens, 5 channels). Enables void inference. 100g: eval 37.5%, train 74%. Late-game belief hits 75% at decision 26 — the aggregated 37.5% is dragged down by the mandatory chance floor at decision 0. Ceiling is data, not architecture.
- **4-head student (da21f52)**: adds V + π_me + world-conditioned Q heads. Dense Q supervision (~3400× gradient signal per decision vs belief alone) regularizes the shared encoder. 100g: π_me 57.9% with no overfit (train and eval track within 1-2 pts). Architecture proven.
- **v2 + 1000g (2e4f586, 3c02d10)**: glob-expand fix enables chunked corpus loading. VoidsEncoder adds [24]-dim void indicator. 1000g result: π_me 66.1% → 65.2% (flat), belief 37.2% → 38.6% (+1.4pp). Transformer already inferred voids attentionally — explicit features are marginal. Real next lever: more data + bigger model.
- [[topics/dense-q-supervision]] established: Q supervision is simultaneously a training-time regularizer and an inference-time LAMIR primitive.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-21 | fdcd654 | Gus eval harness + LAMIR primitive + 2000g scaling ceiling (5a4c9b9..fdcd654)]

Six commits (2026-04-21). Eval infrastructure, inference-mode comparison, data scaling to 2000g, and ceiling confirmation.

**Touched pages:** [[entities/gus]] [[topics/pimc]] [[topics/regret-eval]] [[experiments/gus-lamir-primitive-eval]] [[experiments/gus-scaling-ladder]] [[sources/5a4c9b9]] [[sources/2a09050]]

**Added:** 7 pages — 2 topics, 2 experiments, 2 source digests, 1 entity update. (Note: sources 0472125, a50c9ef, 5cdec8a, fdcd654 not yet written by scribe at time of indexing.)

**Updated:**
- [[entities/gus]] — scaling ladder + eval metrics subsection; inference-mode comparison; regret metric; decision-hardness analyzer; open directions.
- [[topics/dense-q-supervision]] — regret-eval note appended.

**Frontier shift:**
- **LAMIR primitive eval (5a4c9b9)**: direct π_me (65.4%) beats PIMC-Q K=1 (62.1%) and PIMC-belief K=50 (61.8%). π_me is already the marginalized policy — single-step look-ahead adds variance, not information. PIMC occasionally wins on specific decisions (dec 14: 45/55/65) — hints of complementary signal for ensembles.
- **LAMIR reframing**: single-step PIMC is not the path. LAMIR's value requires multi-step look-ahead with mid-tree belief updates, which needs the π_opp head. Deferred.
- **Regret metric introduced (2a09050)**: `regret = oracle_best_eq − student_chosen_eq`. 35% bot-mismatches are overwhelmingly near-tie alternatives (≤0.5 Q-pt). Mean regret 2.16 Q-pts on ±42 scale = ~2.5% of Q-range lost per decision.
- **2000g scaling ladder (0472125, 5cdec8a, fdcd654)**: best adapter `v2_voids_big_2000g` (3.4M params, d=256, 6L, 60 epochs): 67.3% bot-match, **1.60 Q-pt regret**. 120-epoch re-run confirms ceiling (1.64 — tied). Data dominates capacity: 3.4M→7.4M on same 2000g data is flat.
- **Decision-hardness finding (a50c9ef)**: high-regret decisions correlate with high oracle E[Q] spread. Decision 0: spread 13.2 Q-pts, student regret 4.0 — well below random baseline of 6.6.
- **Architecture/data ceiling confirmed at 2000g × 3-7M params.** Next levers: 5000g–10000g scaling, π_opp head, multi-step LAMIR.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-21 | b007cf3 | Gus 3000g new best + arena pilot + GEN_FLEET + v3 consistency (286eb23..b007cf3)]

Five commits (2026-04-21). Data scaling continues, game-level eval surfaces V/π decoupling, v3 remedy designed.

**Touched pages:** [[entities/gus]] [[entities/gen-fleet]] [[topics/regret-eval]] [[topics/v-pi-decoupling]] [[topics/consistency-regularizer]] [[experiments/gus-scaling-ladder]] [[experiments/gus-arena-pilot]] [[sources/286eb23]] [[sources/f0139a3]] [[sources/a8bc35a]] [[sources/1a2f67f]] [[sources/b007cf3]]

**Added:** 8 pages — 1 entity, 2 topics, 1 experiment, 5 source digests.

**Updated:**
- [[entities/gus]] — 3000g row, arena results, V/π decoupling, consistency regularizer, GEN_FLEET plan subsections.
- [[topics/regret-eval]] — bimodal distribution finding added: 73% perfect / 6% blunder tail.
- [[experiments/gus-scaling-ladder]] — 3000g row added; best updated to v2_voids_3000g_big at 1.39 Q-pt regret.

**Frontier shift:**
- **3000g NEW BEST (286eb23)**: v2_voids_3000g_big at 1.39 Q-pt mean regret (−13% vs 2000g's 1.60). Data scaling curve continues; not yet plateaued. Note: 7.4M XL at 3000g gave highest composite score but worse regret (1.54) — composite and regret can disagree.
- **PRACTICALITIES receipts (f0139a3)**: 10 receipts including receipt #5 — regret is bimodal: 73% of decisions have 0 regret, 6% blunder tail drives all of mean regret. Mean regret scalar is misleading; the action is in closing the blunder tail.
- **GEN_FLEET plan (a8bc35a)**: Vast.ai distributed corpus generation across 8 workers, ~$15/10k games. Prerequisite: `--n-decl-per-seed` flag (oracle uses 10 decls/seed; Gus uses 1 → 100× fewer distinct states). Phased plan, not yet launched.
- **Arena pilot (1a2f67f)**: first game-level eval. `v2_voids_3000g_big` at seat 0 vs E[Q] bot: 10/20 contracts made (50%) vs all-bot baseline 16/20 (80%), −8.4 bidder points/hand. 1.39 Q-pt regret compounds to ~30pp game-level gap. Blunder forensics surfaced V/π head decoupling: V_head outputs +26 on a decision where π_me picks a −0.4 play.
- **V/π decoupling identified (1a2f67f)**: V and π heads converge independently via shared encoder but without direct coupling loss. V "knows" the position is good while π acts badly.
- **v3 consistency regularizer (b007cf3)**: `L_consistency = (V_head.detach() − Σ softmax(π_me)·Q)²`. Gradient flows only into π_me; warmup 10 epochs. Smoke-tested; full 3000g run not yet complete at this frontier.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-21 | a09ef43 | Gus blunder detector + detect-and-route PoC (f90682c..a09ef43)]

Eight commits (2026-04-21). Parallel-agent session: blunder analysis, ensemble ceiling, deployable detector, router end-to-end validation.

**Touched pages:** [[entities/gus]] [[topics/blunder-detector]] [[topics/detect-and-route]] [[topics/router-reality-check]] [[experiments/gus-blunder-detector]] [[experiments/gus-router-pilot]] [[experiments/gus-scaling-ladder]] [[sources/f90682c]] [[sources/5373223]] [[sources/109f9e1]] [[sources/eba5103]] [[sources/a09ef43]]

**Added:** 8 pages — 3 topics, 2 experiments, 5 source digests. (Note: scribe used eba5103 and 109f9e1 as additional commits beyond the 6 in team-lead manifest; all on disk.)

**Updated:**
- [[entities/gus]] — blunder detector + detect-and-route subsections added.
- [[experiments/gus-scaling-ladder]] — updated (referenced from new pages; content unchanged).

**Frontier shift:**
- **Ensemble analysis (f90682c)**: naive ensembling (majority vote, softmax avg, V-weighted) boosts bot-match to 71.3% but hurts regret (1.43-1.55 vs 1.39 best). Oracle-per-decision ceiling: 0.36 regret (74% reduction) — 58% of decisions have adapter disagreement. The correct architecture is a router, not an averaging ensemble.
- **Oracle-feature blunder detector (f90682c)**: GBM on oracle E[Q] features, AUC 0.926. Dominant features: oracle_spread + oracle_eq_std (77% importance). At 25% flag rate: 99% recall. Business case: 1.23 → 0.46 regret at 20% flag with oracle replacement.
- **Student-feature blunder detector (5373223)**: deployable version using 28 student-only features. AUC 0.839 / PR-AUC 0.15. Top feature: `pi_peak` (0.19) — "when π is uncertain, call for help." Business case at 20% flag: 1.13 → 0.49 regret (57% reduction). Key limit: Q_head spread is a weak blunder proxy (trained on 1 world per forward pass).
- **PRACTICALITIES receipts 11-13 (109f9e1)**: arena 1.39 Q-pt → 18pp win-rate gap (receipt 11); ensemble hurts (receipt 12); detect-and-route at AUC 0.839 / 0.49 regret (receipt 13). "Detect → route → fallback" named as deployable Gus v1.0 shape.
- **Detect-and-route end-to-end (eba5103)**: student-feature GBM + three fallback policies on 560 held-out decisions. Oracle argmax: 1.39 → 0.56/0.49 regret at 20/25% flag — works as projected. PIMC-Q-K50: 1.39 → 1.47 (WORSE) — fixes 7 blunders, introduces 6 new ones; Q_head too noisy. Next-best-adapter: 1.39 → 1.55 (WORSE) — weaker adapters fail on the same hard decisions.
- **Receipt 14 / router reality-check (a09ef43)**: oracle-fallback path is deployable now. No-oracle path requires Q_head multi-world variance regularization (during training) or K=50+ worlds at inference. Router benefit concentrates on mid-game (decisions 0-12, especially 4, 8, 10); end-game (24-27) never flagged.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-21 | f138069 | Gus shine analysis + belief calibration gap + lazy dataset (695f2ef..f138069)]

Six commits (2026-04-21). Continued parallel-agent session: explanation sketcher, shine forensics, belief calibration ablation, lazy streaming loader. (Note: source digests b4040c5, 41fdb3c, 31f0ec3, 245918d and experiments/gus-v3-consistency not yet written by scribe; will be captured next ingest. topics/consistency-regularizer full-run update also pending.)

**Touched pages:** [[topics/shine-analysis]] [[topics/belief-propagation-gap]] [[topics/lazy-iterable-dataset]] [[experiments/gus-shine-analysis]] [[experiments/gus-belief-calibration-diagnostic]] [[entities/gus]] [[sources/695f2ef]] [[sources/7a9c720]] [[sources/137a8e7]] [[sources/f138069]]

**Added:** 9 pages — 3 topics, 2 experiments, 4 source digests.

**Updated:**
- [[entities/gus]] — shine analysis, belief propagation gap, lazy IterableDataset, explanation sketcher subsections added.

**Frontier shift:**
- **Explanation sketcher (695f2ef)**: template-based NL rationalization over existing head outputs — no new ML. Surfaces V/π disagreement, policy uncertainty, forced-move patterns in human-readable blockquotes in the visualizer. Correctly mechanical on dead-ties. ML rationale head identified as the storyteller upgrade path.
- **Shine analysis (7a9c720)**: mirror of blunder forensics. 410/560 decisions are perfect (regret < 0.1). Composition: 59% dead-ties, 15.6% moderate, **25.4% sharp-and-perfect** (104 decisions with spread ≥ 5 where student chose correctly — real inference, not luck). Zero-inference routing heuristic: trust student when `legal_count ≤ 2 OR decision_idx ≥ 22` — covers 80% of decisions at ≤ 2% blunder rate, 4× reduction in detector workload.
- **Belief calibration diagnostic (137a8e7)**: frozen-trunk fine-tune of belief head with distribution target. KL to world-marginal improves 21% (0.078 → 0.062). But downstream: PIMC-belief K=50 regresses 1pp, blunder detector PR-AUC regresses. Takeaway: calibration-only fine-tune on frozen ecosystem creates distribution shift Q_head was not prepared for. Co-training {belief, world_encoder, Q_head} together is the prerequisite. Not promoted; kept in scratch/.
- **Lazy IterableDataset (f138069)**: `JointWorldFullIterable` streams chunks through shuffle buffer; memory bounded at ~3.4 GB regardless of corpus size. Unlocks 10k+ game training. `train_v3_consistency` OOM'd on eager load of full 10k corpus; this fixes it.

**Questions opened:** none.
**Questions resolved:** none.

**G6-supplement (all landed):** Source digests b4040c5, 41fdb3c, a14200f, 31f0ec3, 245918d all confirmed on disk and indexed.

Updated pages from G6-supplement:
- [[topics/consistency-regularizer]] — v3 10k full-run results appended (31f0ec3): **v3_consistency_10000g at 0.551 regret** (first Gus adapter under 1.0). v2_voids_10000g at 0.818; v3 is −33% vs v2 at same 10k scale. Consistency loss scales better than plain distillation — gap widens from ~tied at 3k to decisive at 10k. Decision: consistency loss rides forward into LAMIR-1 training.
- [[entities/gen-fleet]] — pre-launch fix list added (a14200f): 5 fixes required before diverse-seed fleet runs. Lazy dataset: done (f138069). Oracle bid=30 bias, schema v2 (adds bid_value + per-seat oracle softmax for π_opp targets), length-cache sidecar, resume-safe HF upload: not yet shipped.
- [[experiments/gus-scaling-ladder]] — last_updated bumped to 31f0ec3; 10k rows live in topics/consistency-regularizer.

---

## [2026-04-21 | 245918d | Gus v3-10k full results + GEN_FLEET pre-launch fixes + interpretability probes (a14200f..245918d)]

Five commits (2026-04-21 evening). v3 confirmed best; fleet prerequisites captured; model internalization verified.

**Touched pages:** [[entities/gus]] [[entities/gen-fleet]] [[topics/consistency-regularizer]] [[topics/probe-analysis]] [[topics/qmae-plateau]] [[experiments/gus-v3-consistency-full-run]] [[experiments/gus-probe]] [[experiments/gus-scaling-ladder]] [[sources/b4040c5]] [[sources/41fdb3c]] [[sources/a14200f]] [[sources/31f0ec3]] [[sources/245918d]]

**Added:** 7 pages — 2 topics, 2 experiments, 5 source digests. (Note: source digests for these commits were delivered with G6 pages; folded into this entry.)

**Updated:**
- [[entities/gus]] — v3-10k results, qMAE plateau, probe findings, GEN_FLEET pre-launch fix list subsections.
- [[entities/gen-fleet]] — pre-launch fix list (5 fixes; 1 done, 4 pending).
- [[topics/consistency-regularizer]] — v3 10k full-run results: 0.551 regret, new best.
- [[experiments/gus-scaling-ladder]] — last_updated bumped.

**Frontier shift:**
- **v3-10k full result (b4040c5, 31f0ec3)**: v3_consistency_10000g at **0.551 regret**, 76.07% bot-match. v2_voids_10000g at 0.818 / 73.21%. Consistency loss beats plain distillation by −33% at 10k. Total regret reduction v2-3k → v3-10k: −60% (data scaling −41%, consistency loss additional −33%). **First Gus adapter under 1.0 Q-pt regret.**
- **PRACTICALITIES §§16-17 (b4040c5)**: §16 — lazy IterableDataset fixed OOM. §17 — oracle utility is p_make (cliff-shaped), not E[Q]; `U = E[Q] + C·p_make` was wrong (picks guaranteed-loss over sliver-of-hope). Correct: pure p_make argmax. bid=30 bias and schema v2 tracked in GEN_FLEET.
- **qMAE plateau §18 (41fdb3c)**: qMAE improved only 7% from 3k→10k while regret dropped 59% and V-MAE 20%. Structural cause: Q_head trains on one world per forward pass, no cross-world consistency reward. Fix paths: multi-world variance regularization or joint co-training. LAMIR-1 not dependent on Q_head → not blocking.
- **GEN_FLEET pre-launch fixes (a14200f)**: 5 fixes before diverse-seed fleet launch. Lazy dataset: done. Oracle bid=30 bias, schema v2 (bid_value + per-seat softmax for π_opp), length-cache sidecar, resume-safe upload: all pending.
- **Interpretability probes §19 (245918d)**: six-probe receipt on v3-10k against nightmare hand (seed 900000, blanks, 5/7 trumps held by opponents). Key results: (1) embedding structure — doubles/counts/high-pip cluster distinctly; (2) attention — DECL → MINE → action commit across layers; (3) counterfactual V deltas match oracle within **0.5 Q-pts**; (4) 6-6 impact is trumpness-gated (+17-22 trump, ~0 fours, −28 displacing boss); (5) 0-0 location worth 26 Q-pt swing. Correction: initial "strategy-fusion" diagnosis retracted — bilateral-swap asymmetry. **Conclusion: Gus has internalized real game structure, not argmax lookup.** Counterfactual tool promotable to gus/eval/.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-22 | fb03970 | LAMIR-1 rollout scaffolding — 4 modes + 2 bug fixes (581bf1f..fb03970)]

Six commits (2026-04-22). LAMIR-1 harness built, first runs show look-ahead hurts, root cause isolated to V_head distribution shift.

**Touched pages:** [[entities/gus]] [[topics/lamir1]] [[experiments/gus-lamir1-pilot]] [[experiments/gus-lamir1-mode-comparison]] [[sources/581bf1f]] [[sources/7d2af99]] [[sources/e4e6862]] [[sources/566bc4d]] [[sources/8544fbe]] [[sources/fb03970]]

**Added:** 8 pages — 2 experiments, 6 source digests.

**Updated:**
- [[entities/gus]] — LAMIR-1 rollout subsection with mode comparison table and bug notes.
- [[topics/lamir1]] — rollout modes section appended; Bug 5 and Fix 2 documented with invariants.

**Frontier shift:**
- **LAMIR-1 first rollout (581bf1f)**: `lamir1.py` scaffolded (536 lines). 1-ply look-ahead using rotation-equivariant π_me as π_opp + V_head leaf. Result: **regret 2.384 vs 0.551 direct** — 4.3× worse. Damage at trick_pos 0-2; trick_pos 3 (direct fallback) unchanged. Argmax π_me as π_opp creates adversarial leaf states V_head correctly scores as worse, causing action ordering to diverge from E[Q].
- **v-bootstrap mode + per-trick-pos table (7d2af99)**: adds depth-1 V_head with no opponent simulation. Result: regret 2.777 / bot-match 59.46%. trick_pos 0 (leads): 7.41 regret / 22% match; trick_pos 3 (= direct): 0.43 / 82%. **Key finding: v-bootstrap is as broken as full rollout at trick_pos 0 — opponent simulation is not the cause.** V_head itself has distribution shift at the immediately-post-play state.
- **Bug 5 fix (e4e6862)**: opp token building was using real deal hands for slot→domino lookup while π_me selected against world hands — incoherent `(tokens, world_assign)` pairs. Fixed by precomputing per-world 4-player `_world_game_hands` throughout `lamir1_decision`. Silent bug (no crash, plausible-looking output).
- **Fix 2 (566bc4d)**: V_head is in the leaf current_player's team frame; when leaf player is on opponent team, value must be negated before argmax. One-line fix; significant correctness impact. Silent bug.
- **q-bootstrap mode (8544fbe)**: depth-1 Q_head (world-conditioned) instead of V_head; no opponent simulation. Tests whether world-aware Q_head closes the distribution-shift gap vs world-blind V_head.
- **lamir1-qleaf mode (fb03970)**: full opp simulation + Q_head at trick-winner leaf. Completes the four-mode harness (direct / v-bootstrap / q-bootstrap / lamir1-qleaf). Empirical results for q-bootstrap and lamir1-qleaf in next ingest.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-22 | b42669a | LAMIR-1 ceiling — π_opp trained, all 8 modes lose to direct (93859a0..b42669a)]

Seven commits (2026-04-22). π_opp head trained; full 8-mode LAMIR-1 ladder completed; ceiling confirmed; pivot options documented.

**Touched pages:** [[entities/gus]] [[topics/lamir1]] [[topics/pi-opp-head]] [[topics/lamir1-ceiling]] [[experiments/gus-pi-opp-training]] [[experiments/gus-lamir1-piopp]] [[experiments/gus-lamir1-mode-comparison]] [[sources/93859a0]] [[sources/dcd9365]] [[sources/1a1a324]] [[sources/b4e8ecd]] [[sources/2c380a6]] [[sources/8106f01]] [[sources/b42669a]]

**Added:** 9 pages — 2 topics, 2 experiments, 7 source digests.

**Updated:**
- [[entities/gus]] — π_opp head, full 8-mode ladder verdict, Bug 6, root cause, pivot options.
- [[topics/lamir1]] — lamir1-piopp mode + Bug 6 documented with training invariant.
- [[experiments/gus-lamir1-mode-comparison]] — updated with q-bootstrap and lamir1-qleaf results.

**Frontier shift:**
- **Schema v2 dataset loader (dcd9365)**: exposes `oracle_softmax_per_seat [4,7]`, `legal_mask_per_seat [4,7]`, `voids_per_seat [4,24]`. Backwards-compatible with v1 corpora.
- **π_opp training (93859a0, b4e8ecd)**: `PiOppHead` (1,879 params) on frozen v3 trunk. Legal-masked CE against oracle softmax per seat. NaN bug: `0 × (−∞) = NaN` per IEEE 754 when illegal slot log_probs multiplied by zero target — fixed by zeroing illegal log_probs before dot-product. Result: **68.6% oracle top-1** vs ~55% for rotated π_me proxy.
- **lamir1-piopp mode (1a1a324)**: uses trained PiOppHead for opp steps instead of rotated π_me; Q_head at trick-winner leaf. Result: regret 2.268 / bot-match 62.10% — worse than lamir1-qleaf (2.006). Better opp simulation makes rollout slightly worse, confirming opp quality is not the bottleneck.
- **Bug 6 + Fix 6 (2c380a6)**: post-rollout world_assign was stale — dominoes played during rollout still marked present. Fix: record and zero depleted domino rows in `world_assign_leaf`. The fix made every mode slightly worse, revealing the training invariant: `dataset_seq_world` preserves the original deal layout throughout; Q_head expects full initial-deal assignment, not depleted.
- **LAMIR-1 ceiling (8106f01, b42669a)**: full 8-mode ladder on 560 held-out decisions. Direct π_me (0.551) beats all look-ahead variants. Best look-ahead: q-bootstrap at 0.679 (+23%). Full rollout modes 2.006–2.777. Root cause: Q_head trained on initial-deal world assignments is OOD at depleted post-rollout leaf states. Deeper cause: Kubíček & Lisý require T×T multi-valued-states value function; scalar V/Q distillation noise overwhelms any leaf signal across rollout steps.
- **Four §20 pivot options**: (1) accept depth-1 ceiling — ship q-bootstrap as secondary mode; (2) train look-ahead-compatible V-head on opp-sampled targets; (3) implement LAMIR faithfully (T×T, months); (4) Bridge-AI/PPO self-play using π_opp + Q_head as raw materials.

**Questions opened:** none.
**Questions resolved:** none.

---

## [2026-04-22 | 94d8646 | Gus FINAL — aug Q_head path closed, belief Bayes ceiling, co-train falsified, §22 future direction (a9fa0c6..94d8646)]

Five commits (2026-04-22). Final Gus ingest. Three investigations closed; one open direction recorded.

**Touched pages:** [[entities/gus]] [[topics/q-head-augmentation]] [[topics/belief-bayes-ceiling]] [[topics/belief-co-train]] [[topics/past-belief-future-direction]] [[topics/lamir1-ceiling]] [[experiments/gus-q-head-augmentation]] [[experiments/gus-belief-co-train]] [[sources/a9fa0c6]] [[sources/5f390fb]] [[sources/548d32a]] [[sources/cf8ff79]] [[sources/94d8646]]

**Added:** 9 pages — 4 topics, 2 experiments, 5 source digests.

**Updated:**
- [[entities/gus]] — aug Q_head postmortem, belief ceiling, co-train falsified, q-bootstrap-belief 0.655, §22 future direction.
- [[topics/lamir1-ceiling]] — updated with q-bootstrap-belief 0.655 as new best look-ahead result.

**Frontier shift:**
- **Path (a) closed — aug Q_head postmortem (a9fa0c6, 5f390fb)**: fine-tune Q_head with random-depletion augmentation (freeze trunk; train q_head + world_encoder). Best eval qMAE: 8.169. lamir1-qleaf + aug Q_head: **2.216 regret** — worse than pre-aug rollouts. Root cause: random zeroing ≠ structured causal depletion. Training data must contain actual rollout-generated depleted states, not randomly zeroed rows. Path (a) confirmed closed; path (b) or end-to-end joint training is the only viable fix.
- **Belief at Bayes ceiling (548d32a)**: `belief_ceiling.py` computes Bayes-optimal top-1 from the oracle's own sampled worlds. **39.184%** on corpus_eval_20.pt. Gus v3 matches within noise (~38-39%). Per-decision: d_idx 0-5 = ~33% (pure prior — hidden info not revealed yet); d_idx 18-25 = ~50-75% (void + exclusion inference sharpens). Top-1 accuracy is a dead lever. **Zeb's 39% "plateau" was always the information ceiling of the game state, not an architecture limit.**
- **Belief co-train falsified (cf8ff79)**: joint co-train belief + world_encoder + Q_head with distribution target. Belief KL: 0.084 → 0.067 (−20%). q-bootstrap regret: 0.685 → 0.718 (+5% worse). Q_head was at a sweet spot for the original belief's output distribution; retraining upsets that equilibrium. "Calibration propagates" hypothesis falsified on this pipeline.
- **q-bootstrap-belief: unexpected best look-ahead (cf8ff79)**: inference mode where worlds are sampled from the belief head rather than read from oracle corpus. On the original adapter: **regret 0.655** vs 0.679 corpus worlds — the **closest any look-ahead variant has reached to the 0.551 direct baseline (gap: 19%)**. Mechanism: oracle adaptive sampling over-concentrates on near-consensus worlds; belief-head softmax sampling is smoother and better aligned with Q_head's training distribution. `sample_worlds.py` (written off-plan, now in use) is the artifact.
- **§22 — past belief (94d8646)**: with belief at the Bayes ceiling, remaining 42-craft is acting well under unresolvable uncertainty. Three analytics computable from q_per_world with no new training: outcome-variance, action-choice fragility, belief-limited high-impact decisions. Research question: π_me commits to one meta-strategy ("mode of the marginal"); humans use mode/signal/hedge/gamble. A richer student could output a meta-strategy distribution. Training data already exists in the oracle's per-world tensor. No code — noted as future direction.

**Questions opened:** none.
**Questions resolved:** none.

---
*Gus replay complete. 10 ingests (G1–G10), 2026-04-20 → 2026-04-22. 50 commits across student scaffolding, scaling, eval infrastructure, LAMIR-1 rollout, and interpretability. Final state: v3_consistency_10000g at 0.551 Q-pt regret; q-bootstrap-belief 0.655 best look-ahead; belief at Bayes ceiling 39.2%; direct π_me is the deployable player.*

---

## [2026-04-25 | 063fcac | Burl 2000-decision harvest — Phase A guards land, v1 truncation bug caught, v2 ships clean]

One landed commit (`063fcac` Phase A guards) plus an in-session research milestone: the 2000-decision Burl batched-MLX harvest that the project has been working toward through the Burl iter-0 → iter-5 → wax_museum chain. Two corpus runs (v1 contaminated, v2 clean), one decision page locked in, one engineering pattern documented.

**Touched pages:** [[entities/burl]] [[entities/wax-museum]] [[topics/star]] [[topics/batched-harvest-resilience]] [[decisions/max-tokens-2048-floor]] [[experiments/burl-2000-harvest]] [[sources/063fcac]]

**Added:** 4 pages — 1 source digest (063fcac), 1 experiment, 1 topic, 1 decision.

**Updated:**
- [[entities/burl]] — Phase A guards section + 2000-decision harvest section + new open question on McNemar parity test.
- [[entities/wax-museum]] — Phase A guards section + 2000-decision harvest section.
- [[topics/star]] — Burl 2000-decision corpus ready section + recipe lessons from prior collapses.

**Frontier shift:**

- **Phase A guards land (063fcac).** Two safety nets on [[wax-museum]]'s `run_decision_waxed`: (1) turn-budget extension on engine reject (max +6 turns, capped at 3 extensions); (2) forced-commit fallback on turn-cap (highest-E[Q] from probed plays → oracle scan → first legal). `max_turns_extensions` and `forced_commit*` fields added to the trace. Pre-Phase-A blunder rerun: 3/29 decisions committed illegally. Post-Phase-A on the v2 2000-decision harvest: **zero illegal commits**, 219 / 2000 forced-commits, 733 budget extensions across the run (max 3 per decision — guards fire routinely, stay bounded).
- **v1 contamination — turn-1 truncation bug.** First batched 2000-decision attempt (`harvest_batched_20260425_031033`, `max_tokens=1024`) SIGKILLed at 1398/2000. Bucket parity vs sequential 560 looked plausible at distribution level (within ±5pp everywhere). Three parallel investigation agents reproduced the actual data: **11.4% of v1 decisions had `belief_called_turns` not starting at turn 1** because the model had exhausted its 1024-token budget mid-thinking on turn 1 and never reached [[belief-trajectory]]. Per-decision audit on the sequential overlap: **43% of decisions had moved between buckets**. Aggregate parity was a false pass — distribution-level errors cancelled. **Methodological lesson: distribution-level parity gates can hide systematic per-decision regressions when the regression has multiple compensating directions.** The lesson generalizes to any future "matches in aggregate" claim about model behavior.
- **max_tokens=2048 locked as the floor (decision).** Sequential's p99 turn was 1770 chars (~600 tok); max 2639 chars (~900 tok). 1024 was below the natural distribution. 2048 covers it with comfortable margin and sequential's max with 9× headroom. 4096+ unnecessary; KV-cache cost not justified by the data. See [[decisions/max-tokens-2048-floor]].
- **v2 clean run (2026-04-25 13:15)**: 5h 46m wall, batch=6, `max_tokens=2048`, `D_required_first` variant, fresh seeds from `gus/data/corpus_train_chunk_0-99.pt`. **Zero quarantine fires** across 333 batches. **0% truncation-at-cap** vs v1's 1.2%. **0/2000 belief-not-starting-turn-1** vs v1's 11.4%. Bucket distribution within ±2pp of sequential 560 everywhere. The −2.4pp `BURL_BREAKS_CONSENSUS` decline (17.3% → 14.9%) is directionally correct (truncation was inflating that bucket); residual delta is a candidate for a paired McNemar test on the 560 overlap.
- **Corpus ready for STaR run-3.** Strict pool: 1062 rows (52.5% of corpus, 3.6× the sequential 294). Non-trivial gold: 202 rows (excluding `ALL_AGREE_CORRECT`), 3.9× the prior 52. Sharpest [[r1-rationalization]] target: 299 rows of `BURL_BREAKS_CONSENSUS` (3.1× the prior 97). See [[experiments/burl-2000-harvest]].
- **Engineering pattern: per-wave OOM resilience layer** ([[topics/batched-harvest-resilience]]). OOM classifier (`metal::malloc`, `Resource limit`, `Resource exhausted`, `broadcast_shapes`, `out of memory`, `MemoryError`) → quarantine.jsonl ledger; SIGKILL recovery via `wave_in_progress.txt` sentinel cleared after each wave; `--rerun-quarantined` retry pass. Smoke-tested with `--inject-oom-at-wave N` (4 decisions resolved on retry). Dead code on the v2 success path — its existence is the entire point. Turns multi-hour batched harvest from "one failure or restart" into "one failure or retry six decisions."

**Questions opened:**

- Does v2's residual −2.4pp gap on `BURL_BREAKS_CONSENSUS` (vs sequential 560) reflect real batched-mode policy drift or sampling noise? A paired McNemar test on the 560 overlap (paired by aligned `(seed, declaration, narrator_seat, legal_plays)` tuples) would settle it; not yet run.

**Questions resolved:** none.

**Side artifact:** `scratch/belief_trajectory_rollout/HARVEST_REVIEW.html` (engineer audience) and `HARVEST_REVIEW_FAMILY.html` (intelligent-but-not-ML-engineer audience), bundled to https://burl-42-review.pages.dev as a one-off Cloudflare Pages publish for the 42-playing family. Both pages are static, regenerable from `corpus_index.jsonl` + `trace_summary.json` files via `build_review.py` / `build_review_family.py`.

**Near-miss (2026-04-25):** Run-3 scout caught a pre-built min-300 corpus that had been silently sourced from `harvest_20260424_133611` (the held-out eval set), not the 2000-decision harvest. Quarantined as `..._FROM_HELD_OUT_EVAL_DO_NOT_TRAIN`; replacement built from `harvest_batched_20260425_072910` (manifest-verified). Rule "trust the manifest, not the prose" added to [[star]] (recipe lesson #4) and [[burl-2000-harvest]] (Footgun caught section). [[AGENTS]] lint sweep now also flags pre-existing-artifact claims for verification.

---

## [2026-04-25 | 06bf5bf | Burl STaR run-3 attempt — three launch failures, val curve captured, no adapter]

Filter-only STaR on the 2000-harvest strict pool launched on 2026-04-25 afternoon. Three attempts, three failures, no adapter on disk. The third attempt's val curve (2.354 → 0.302 over 9 evals before crash at iter 487/1343) is the result that was filed.

**Touched pages:** [[topics/star]] [[experiments/burl-star-run3]] [[index]]

**Added:** none (skeleton already at `02d9096`).

**Updated:**
- [[experiments/burl-star-run3]] — Training, Eval, Verdict, What's next, Pointers all filled. Three failure-mode subsections describe what died and why. Last attempt's quarantined log path called out for forensic re-read.
- [[topics/star]] — recipe lessons extended to **#5 (trust the argparse, not the prose)** generalizing the manifest-vs-prose rule to source-vs-doc, and **#6 (detach the trainer; resumable checkpoints; catch-all snapshot save)** capturing the three orthogonal blockers run-3b must clear.
- `burl/STAR_RUN3_PLAN.md` — §Step 2 launch command rewritten with the three flag-name fixes, the multiplicative `1.02` early-stop fix, the `.venv/bin/python` invocation, and the `nohup setsid` detachment. New §Postmortem section names the three blockers.
- [[index]] — burl-star-run3 line updated with the OOM verdict.

**Frontier shift:**
- The recipe was working when the environment killed it. Val loss dropped 7× (2.354 → 0.302) over 9 evals, no collapse signal, no early-stop trip, no divergence — but no adapter ever materialized because (a) the trainer's exception handler only catches a local `EarlyStopRequested`, (b) `mlx_lm.Trainer`'s `steps_per_save` is set to `10**9` (effectively off), and (c) the in-memory best-checkpoint snapshot is only serialized at end-of-run.
- **Three blockers are now named and gating run-3b**: resumable checkpoints (priority — see project memory `project_resumable_training_priority.md`), generic-exception catch-and-save in `train_mlx`, and reduced peak-memory headroom (try `--max-seq-length 4096 → 2048` first; corpus's p99 is ~600 tok per [[max-tokens-2048-floor]]).
- **Two new recipe-lesson generalizations land on [[star]]**: "trust the argparse, not the prose" extends the manifest-vs-prose rule to source-code-vs-documentation; the new lesson #6 packages detachment + resumability + catch-all-save as a single discipline for any future Burl/forge training.

**Questions opened:**
- Is the MLX OOM at iter 487 reproducible (suggesting a memory leak in the cosine LR scheduler at version 0.31.2), or one-shot (suggesting a peak-memory misalignment with the 4096 max-seq-length default)? Re-launching with the same recipe at `--max-seq-length 2048` answers both.
- Is the val curve's trajectory (0.302 at iter 450, concave-down) on track for a useful adapter at convergence (~iter 1343), or is the apparent improvement a curve-fitting artifact of the small corpus? Only a complete run answers this.

**Questions resolved:** none.

**Quarantined adapter dirs (gitignored under `scratch/`):**
- `run3_20260425_144858_DIED_AT_BASELINE_VAL_PARENT_SHELL_KILLED/`
- `run3_20260425_145914_DIED_BARE_PYTHON_NO_MLX/`
- `run3_20260425_150538_FAILED_MLX_OOM_AT_ITER_487/` (last one's `train.log` has the full val-loss curve and the MLX traceback)

---

## [2026-04-25 | 47f2d85 | Burl STaR run-3b + 3c — preserve-thoughts is load-bearing; recovers thought-block emission 0% → 95%]

Two trained adapters and an in-progress eval. Run-3b (default = preserve-thoughts OFF) and run-3c (preserve-thoughts ON, only delta) form the cleanest A/B in the project to date on whether retaining thought tokens at SFT actually changes inference behavior. Run-3b's adapter learned to skip reasoning entirely; run-3c's adapter emits thoughts on ~95% of decisions and improves on bot-match and |Δ|. The recipe-lesson is filed; the experiment page now reflects the success.

**Touched pages:** [[experiments/burl-star-run3]] [[topics/star]] [[topics/preserve-thoughts]] [[index]]

**Added:** none.

**Updated:**
- [[experiments/burl-star-run3]] — fully rewritten as the run-3 → run-3b → run-3c story. Three failed launch attempts kept as the run-3 history; run-3b and run-3c training tables and adapter pointers added; partial-eval results filed for both; verdict reframed around the 0% → 95% thought-block-emission swing; prediction-vs-reality table appended.
- [[topics/star]] — recipe lesson #7 added: `--preserve-thoughts` is load-bearing, not a tuning knob; defaults flips whether the model thinks at all.
- [[topics/preserve-thoughts]] — `status: re-opened` → `confirmed`; new "Result: confirmed (run-3c, 2026-04-25)" section with run-3b vs run-3c table and within-run-3c thinking-vs-no-thought split.
- [[index]] — burl-star-run3 hook updated; preserve-thoughts hook updated to reflect the confirmation.

**Frontier shift:**
- **Preserve-thoughts is a phase change, not a knob.** Run-3b: 0% thought presence at inference, 60.2% bot-match, |Δ| 2.89 (n=113 partial eval). Run-3c: **95.9% thought presence, 66.6% bot-match, |Δ| 2.11, mean signed Δ −1.98 (n=560 full eval)**. Same corpus, same recipe, same early-stop, same eval. The Gemma 4 chat template runs `strip_thinking()` before tokenization unless the trainer opts out via `--preserve-thoughts`; without that opt-out, the LoRA learns to skip the reasoning channel.
- **A 0.27% LoRA can flip whether the model thinks at all.** Run-3c emits thoughts on 95.9% of decisions vs run-3b's 0%. The within-3c thought-vs-no-thought split tightened as the eval grew (from ~8pp at n=304 to ~1.5pp at n=560 on bot-match) — the early signal that "thinking helps" was real but smaller than first-look. The signal generalizes the [[iter5-e1-rank-sweep]] +3.3pp result at N=26 to a 95-pp swing on thought-block presence at N=560.
- **Eval-as-designed answers "does it think" but not "does it play well."** Bot-match alone undersells the picture: run-3c's 66.6% is mostly the 373 ties; among the 187 disagreements with the bot, the adapter splits **22 wins / 165 losses (7.5:1 lossy)** with mean signed Δ = −1.98. This is the [[regret-eval]] reframe applied to Burl evaluation. Three eval upgrades now gate the next-iteration decision: (a) same-harness same-seeds base-model eval, (b) report mean signed Δ alongside |Δ|, (c) oracle-relative regret. Until those land, "did STaR-iter-3c improve play quality" cannot be answered cleanly.
- **The val-loss penalty for preserve-thoughts is small.** Run-3c best val 0.268 vs run-3b's 0.238 (~13% higher) and 13 more wall-clock minutes — the predicted 0.5–0.9 range was too pessimistic. Predicting thought tokens is harder than predicting tool-call patterns, but not nearly as much harder as expected.
- **Run-3 (the OOM crash) joins the recipe-lesson canon as historical context only.** Resumable checkpointing and generic-exception catch-all save are still unaddressed; run-3b/3c happened to survive without them.

**Questions opened:**
- Why does run-3c skip thinking on ~5% of decisions? Likely candidates: forced-commit fallback rows, multi-turn corrections, or a corpus-side minority pattern where Burl committed without thought blocks.
- Would loss-weighting on thought tokens (up-weight thoughts vs tool-call tail) further improve coverage and match rate, or saturate?

**Questions resolved:**
- "Does preserve-thoughts actually change adapter behavior once truncation is fixed?" — yes, dramatically and at scale (run-3c). The iter-4 byte-identical-weights result remains attributed to the SFTConfig truncation confound.

**Pre-launch prediction artifact (kept for the loop):** `scratch/belief_trajectory_rollout/star/run3c_prediction.md` — the project under-estimated preserve-thoughts in two consistent directions: the val-loss gap was smaller than expected, and the thought-block coverage was much higher than expected. See [[burl-star-run3]] §"Prediction vs reality".

**Live snapshot used by archivist:** `scratch/belief_trajectory_rollout/star/RUN3BC_LIVE_SNAPSHOT.md`. Run-3c eval completed at n=560 (4.1h wall) after the snapshot; final numbers folded in by team-lead before this commit.

---

## [2026-04-26 | fbe798f | Burl STaR run-3b/3c — STaR-shaped post-hoc rescore lands]

Closes the eval-side gap the prior entry flagged: the run-3c eval was good on bot-match and thought-block presence but couldn't answer "does the adapter actually play better Texas 42 than naked-Burl?" The new rescorer (`scratch/belief_trajectory_rollout/star/star_eval_report.py`) joins the existing per-decision eval files to the harvest's `corpus_index_k200.jsonl` and the diagnostic `per_decision_eval_k200.jsonl` to compute STaR-shaped metrics — `k1_pass`, `signed_delta`, `oracle_regret`, re-bucketed adapter-vs-base classification, and per-base-bucket flip matrix — without rerunning inference.

**Touched pages:** [[experiments/burl-star-run3]]

**Frontier shift:**
- **Run-3c is the first preserve-thoughts adapter to beat naked-Burl on oracle regret on the held-out 560.** Mean oracle regret 2.295 (base) → 2.165 (run-3c), a 5.7% relative reduction. The seven Burl-loss buckets shrink 213 → 144 in count (32% relative). On the harness-independent regret axis, the adapter is on the right side of the line.
- **K=1 pass rate (Δ ≥ 0) for run-3c is 70.5% vs run-3b's 61.5%.** Run-3c yields ~395 surviving decisions for harvest-2 carry-forward; run-3b yields ~80. Run-3c is the carry-forward adapter; run-3b is dominated on every STaR-shaped metric (regret 3.02 vs 2.17, signedΔ −2.92 vs −1.98).
- **The cost of run-3c's regret win is forced-commit inflation: 12.3% (base) → 34.1% (adapter).** 122 additional decisions where the harness has to pick for the model after the adapter fails to terminate cleanly. Most of this comes out of `ALL_AGREE_CORRECT` (68 of 242 base AAC decisions go to FORCED_COMMIT under the adapter). The forced-commit pick is usually the highest-E[Q] probed play, so match_oracle stays high — but the decision shape is degraded vs a clean Burl commit.
- **Bucket flip matrix is reproducible.** Saved per-eval as `star_rescore.json` alongside each eval dir, with `match_by_base_bucket`, `bucket_flip_matrix`, and full per-row JSONL. Future runs can drop into the same rescorer without changing the eval harness.
- **FORCED_COMMIT inflation is NOT a `--preserve-thoughts` artifact.** Follow-up diagnosis (`scratch/belief_trajectory_rollout/star/FORCED_COMMIT_DIAGNOSIS_2026-04-26.md`): run-3b (no thoughts) and run-3c (with thoughts) force at the same ~33% rate. The cause is the LoRA fine-tune itself — both adapters lose the "now is the time to commit" discrimination signal because the strict-pool training corpus contained, by construction, only successful Burl commits. 134 of 158 newly-forced decisions hit exactly n_turns=8 (the default cap); 0 bailed; 0 degenerate. The adapter is doing real strategic exploration but never narrowing.

**Questions resolved (this entry):**
- "Did run-3c actually improve play quality, separate from reasoning emission?" — yes, modestly (5.7% relative regret reduction on the same held-out 560). The bucket-shape evidence is consistent: every Burl-loss bucket shrinks under the adapter, and the only bucket that *grows* is FORCED_COMMIT (a known harness-side fallback, not a training-side regression).
- "What's driving the 122 new forced commits?" — turn-cap exhaustion combined with lost commit-discipline signal. Recommendation for harvest-2: bump rollout turn cap from 8 → 12 and smoke 50 decisions; if force rate doesn't drop to ≤20%, augment training corpus with negative-commit-discipline rows before launching the full harvest.

**Questions still open:**
- Are the BURL_BREAKS_CONSENSUS reductions (95 → 66, with 20 flipping all the way to ALL_AGREE_CORRECT) generalizing to held-out, or are they a function of training corpus overlap with this specific 560? Confirming requires a fresh-seeds harvest; that's harvest-2 and run-4.

**Reads-only rescore. No GPU. No retraining. Adapter weights unchanged.**

**Artifacts:**
- New: `scratch/belief_trajectory_rollout/star/star_eval_report.py`
- New: `scratch/belief_trajectory_rollout/star/STAR_EVAL_REPORT_2026-04-26.md`
- New: `scratch/belief_trajectory_rollout/star/eval/run3b_eval_seq560_20260425_164239/star_rescore.json` + `star_rescore_rows.jsonl`
- New: `scratch/belief_trajectory_rollout/star/eval/run3c_eval_seq560_20260425_181016/star_rescore.json` + `star_rescore_rows.jsonl`
- New: `scratch/belief_trajectory_rollout/star/FORCED_COMMIT_DIAGNOSIS_2026-04-26.md` (Q1/Q2/Q3 forensic walk + spot-check transcripts + harvest-2 recommendation)
- Updated: `wiki/experiments/burl-star-run3.md` ("What's next" section replaced; per-bucket regret movement added; FORCED_COMMIT diagnosis subsection added; pointers list extended).
- New: `wiki/topics/commit-discipline-collapse.md` — names the failure mode for the canon. Backlinks to [[burl-star-run3]], [[k1-grading]], [[ls-mixture]], [[commit-discipline]], [[primer-tradeoff]], [[preserve-thoughts]].
- Updated: `wiki/topics/regret-eval.md` — new "Ported to Burl evaluation" section + index hook updated. The gus-side regret framework (oracle_best_eq − student_chosen_eq) now scores Burl adapters as well as gus students. Cross-links to [[commit-discipline-collapse]] (the FORCED_COMMIT decision-shape-not-quality refinement was discovered by the regret reframe).

## [2026-04-25 | add6a2a | Resumable checkpointing + crash-snapshot save lands on `star_mlx.py`]

Closes the priority blocker named in [[burl-star-run3]] §"What's next" #4 + #5 and in [[star]] recipe-lessons §6. The run-3 OOM lost a healthy adapter (val 0.302 @ iter 487) because `train_mlx` only caught `_EarlyStopSignal`. Three changes land:

- `--steps-per-checkpoint N` (default 100): every Nth iter, the best-val snapshot (or current weights if no eval has fired) is atomic-written to `{adapter-out}/checkpoint_iter{N}/adapters.safetensors` and mirrored at `{adapter-out}/adapters.safetensors`, with `checkpoint_state.json` recording iter + best-val tracker.
- `--resume`: reads `checkpoint_state.json`, calls `model.load_weights(...)` after `linear_to_lora_layers` is applied, restores the best-val tracker, sets `iter_offset` so trajectory step axes stay continuous, and trims `total_iters` by the resumed count. LR schedule restarts from zero on the trimmed budget — crash-recovery, not bit-perfect continuation.
- Generic-exception catch in `train_mlx`: any non-`_EarlyStopSignal` exception triggers `_save_crash_snapshot` to `{adapter-out}/best_on_crash/adapters.safetensors` + `crash_info.json` (including `iter_when_crashed`, `exc_type`, `exc_msg`, traceback) before re-raising.

**Touched pages:** [[decisions/resumable-checkpointing]] [[experiments/burl-star-run3]] [[topics/star]] [[index]]

**Added:** [[decisions/resumable-checkpointing]]

**Updated:**
- [[topics/star]] §"Burl 2000-decision corpus ready" recipe-lesson #6 marked resolved with forward link to [[decisions/resumable-checkpointing]].
- [[experiments/burl-star-run3]] §"Training-side follow-ups" #4 (resumable) and #5 (generic-exception) marked resolved.
- [[index]] decisions section gained the new page.

**Tested:** 12 new unit tests in `burl/train/test_star_mlx.py` (33/33 pass). End-to-end: 50-row corpus, killed at iter 30, relaunched with `--resume`; verified prior checkpoints land at iters 10/20/30, `checkpoint_state.json` records `best_val_loss=1.10 @ iter 24` from the killed run, resume picks up with `iter_offset=30` and trims remaining iters. Smoke artifacts under `scratch/resume_smoke/`.

**Frontier shift:** Future Burl/STaR runs (the cluster of pending tasks numbered #5/#6/#7 on the team's task list — harvest-2, run-4 train, run-4 eval) inherit crash-recovery for free. The run-3 attempt-3 metal-OOM at iter 487/1343 would now leave a recoverable adapter on disk in three places (latest periodic checkpoint, `adapters.safetensors` mirror, `best_on_crash/adapters.safetensors`). The cost is ~one disk write per N iters and a tiny CPU spike on the checkpoint hook.

---

## [2026-04-26 | 86334b8 | batched eval port + resumability hardening on eval_adapter_smoke.py]

Eval-side companion to the same-day [[decisions/resumable-checkpointing|trainer resumability]] work. Held-out adapter eval was 4h sequential (run-3c attempt 1, `run3c_eval_seq560_20260425_181016/`); ported to batched lockstep via `GemmaLocalNativeBatched` (proven by [[burl-2000-harvest|harvest-batched]]) with full crash-recovery.

**Touched pages:** [[experiments/burl-star-run3]] [[topics/batched-eval-resilience]] [[index]]

**Added:** [[topics/batched-eval-resilience]]

**Updated:**
- [[experiments/burl-star-run3]] §"Recipe" eval line (now documents `--batch-size 6 --max-tokens 8192 --resume-dir`) and §"Pointers" eval-harness line (full flag list).
- [[index]] topics catalog gained the new page.

**Tested:** Smoke (n=6 batch=6 vs run-3c sequential reference): wall=137.6s, match=2/6 vs reference 3/6 (drift = 1, within spec). Resume sanity (n=12 batch=6, kill@6-of-12): `resume: 6 already done, 6 TODO` — exactly correct, final summary.json has all 12 in gi order. Live n=180 base eval running on hardened code (rescoped from n=560 to fit overnight chain).

**Frontier shift:** Eval cycle goes from "all-or-nothing 4h" to "lose ≤3 min on any failure" — same cadence improvement the [[batched-harvest-resilience]] layer delivered for the harvest pipeline. Combined with [[decisions/resumable-checkpointing]], the train→eval→retag iteration loop is now bracket-resilient end-to-end. The 5h n=560 ETA wouldn't have fit before the user's wake; the resilience layer made the team-lead's mid-flight rescope to n=180 cost-free (kept the 18 already-done decisions via `--resume-dir`).

## [2026-04-26 | fc8f2dd | Resumable trainer hardened: standalone-loadable checkpoints, --resume-from PATH, OOM injection test]

Lifts the resumable trainer to the ULTRA-CRITICAL bar after team-lead flagged
data-loss survivability as the team's top priority and noted the prior add6a2a
commit had a correctness gap.

**The bug add6a2a left:** every periodic checkpoint dir contained
`adapters.safetensors` but no `adapter_config.json`. mlx-lm's
`load_adapters` requires the config (it reads `num_layers` +
`lora_parameters` for the LoRA layer reconstruction), so a crash mid-run
would have left dirs that `mlx_lm.load(adapter_path=...)` couldn't open
without manual config-copy. Found by re-reading the team-lead's
"checkpoints must be REAL — every N steps a complete adapter write that
can be loaded standalone" instruction.

**Touched pages:** [[decisions/resumable-checkpointing]]

**Updated:** policy page rewrites mechanism + tradeoffs + tested
sections to reflect hardening; how-to-use section adds `--resume-from
PATH` recipe for the dir-fork case.

**Concretely:**
- Each periodic write now produces `{adapters.safetensors,
  adapter_config.json}` in BOTH the snapshot dir and the top-level
  mirror, via a shared `_build_adapter_config` skeleton +
  `_enrich_adapter_config` per-write layering.
- `_save_crash_snapshot` does the same for `best_on_crash/` (so the
  crash dir loads standalone too).
- `--resume-from PATH` lands as the explicit "fork from another dir"
  form alongside `--resume`.
- New `test_train_mlx_metal_oom_re_raises_after_persisting`
  monkey-patches `mlx_lm.tuner.trainer.train` to raise the EXACT
  signature from run-3 attempt 3 (`RuntimeError("[metal::malloc]
  Resource limit (...) exceeded")`) and asserts `train_mlx` re-raises
  while leaving `best_on_crash/` loadable via
  `mlx_lm.load(adapter_path=...)`.

**Tested:** 43/43 unit tests pass (was 21, now includes 22 new — +13
for this hardening pass). End-to-end `kill -9` + `--resume` validated
on 50-row corpus: pre-kill best (val 1.163 @ iter 24) preserved across
SIGKILL, resumed iter-1 val (1.163) matches, new best lands at val
0.7955 @ iter 49 mid-resume, final adapter loads standalone.
`--resume-from` dir-fork validated separately. Wall overhead measured
at <0% (within run-to-run noise) for `--steps-per-checkpoint 5` over
30 iters; default of 100 is comfortably under the 5% bar.

**Frontier shift:** Run-4 (#6) and any subsequent training run inherits
crash-survivability that the team-lead emphasized was "a huge part of
the OOM puzzle." The run-3 attempt-3 metal-OOM at iter 487/1343 would
now leave a recoverable adapter on disk in five places: latest
periodic checkpoint dir, prior periodic checkpoint dir, top-level
mirror, `best_on_crash/`, and any explicit `--resume-from` fork.

**Receipts:** `scratch/resume_smoke/TRANSCRIPT.md` documents the full
SIGKILL+resume transcript with the standalone-loadability checks and
overhead measurements.

---

## [2026-04-26 | fbe798f | In-distribution paired n=180 base eval lands — run-3c regret −39% vs naked-Burl]

The eval-side gap that was open all morning closes here: eval-speeder's batched n=180 base-model eval lands cleanly through the same harness as run-3c. Rescorer immediately folds the paired comparison into the report.

**Touched pages:** [[experiments/burl-star-run3]] [[topics/regret-eval]] [[topics/preserve-thoughts]] [[index]]

**Frontier shift:**
- **Run-3c beats naked-Burl on oracle regret by 39% on the cleanest comparison available.** Paired n=180 (gi 0..179, same batched harness): regret 1.92 vs 3.13 (−1.22 absolute, −39% relative). The cross-harness 5.7% number from earlier in the day understated the win by 7×.
- **Per-bucket: the adapter wins on every major bucket including AAC.** AAC −0.36 (cross-harness "AAC tax" was a harness artifact, not the adapter), BIW −6.21, BOTH_FIX −5.73, FORCED_COMMIT −3.15, AAW −1.67, BBC −0.48. Minor losses on small buckets (BPQ +0.73, BAF +0.20, QAF +1.10, BDP +7.08) are on n ≤ 3 each and noise-dominated.
- **`BURL_BREAKS_CONSENSUS` shrinks 45 → 23 (51% reduction)** in the paired n=180; `BURL_INDEPENDENT_WRONG` shrinks 17 → 4 (76% reduction). Adapter shifts these into FORCED_COMMIT (+41) but the FORCED regret is 0.19 vs the original BBC/BIW regrets of 5.24/7.46 — play quality improves dramatically even though decision shape shifts. Consistent with [[commit-discipline-collapse]]'s "decision-shape cost not play-quality cost" framing.
- **The user's "did first STaR improve reasoning?" question now has a clean answer: yes, by 39% on the regret metric.** Load-bearing result for the carry-forward decision; validates the run-3c → harvest-2 → run-4 pipeline plan.

**Questions resolved:**
- "Is the adapter actually a better Texas 42 player than naked-Burl, controlling for harness?" — yes, decisively. The 39% in-distribution paired-regret reduction is much larger than the cross-harness 5.7%; the harness-difference confound was the source of the conservative initial estimate.
- "Does the cross-harness 'AAC tax' (+0.66 regret on already-correct decisions) survive in-distribution?" — no, it reverses to a slight win (−0.36). The tax was a harness artifact, not adapter-induced.

**Artifacts:**
- New: `scratch/belief_trajectory_rollout/star/eval/base_eval_batched_n560_20260426_005754/star_rescore.json` + rows.jsonl (in-distribution n=180 base rescore)
- New: `scratch/belief_trajectory_rollout/star/base_vs_run3c_paired_n180.md` (one-shot paired comparison fragment from `fold_base_into_report.py`)
- Updated: `scratch/belief_trajectory_rollout/star/STAR_EVAL_REPORT_2026-04-26.md` (final paired n=180 triangle replaces the early-signal table; per-bucket regret-delta + bucket distribution shift sections added)
- Updated: `wiki/experiments/burl-star-run3.md` (paired n=180 result inserted in §"STaR-shaped rescore", supersedes the cross-harness pending note)
- Updated: `wiki/topics/regret-eval.md` ("Burl-side reading" section now leads with the paired n=180 result)
- Updated: `wiki/index.md` (burl-star-run3 + regret-eval hooks updated)

## [2026-04-26 | fbe798f | Promote Burl STaR eval/rescore + corpus ops out of scratch]

The load-bearing pure-Python parts of the run-3/run-4 loop now have tracked
homes while the cap-12 harvest continues undisturbed on its original scratch
runner.

**Touched pages:** [[experiments/burl-star-run3]] [[topics/regret-eval]] [[topics/batched-eval-resilience]]

**Frontier shift:**
- `burl/eval/star_metrics.py` promotes the STaR-shaped metric contract and
  oracle-regret rescore path: signed delta, K1 pass, oracle regret, near-tie
  rate, bucket flips, forced-commit counts, and real thought-block rate.
- `burl/eval/star_eval_report.py` is the tracked CLI wrapper. A run-3c smoke
  reproduced the existing regret/bucket metrics and corrected thought-block
  accounting to actual `thinking` events (`537/560 = 95.9%`) rather than
  `belief_trajectory` calls.
- `burl/train/star_corpus.py` promotes the filter-only corpus builder and
  per-turn row conversion; `burl/train/build_star_corpus.py` is the tracked
  CLI wrapper. A smoke rebuild from the 2026-04-25 harvest reproduced the
  known strict-min300 row shape: 2686 train rows + 665 val rows.
- The active harvest runner (`scratch/belief_trajectory_rollout/harvest_batched.py`)
  was not edited. The live cap-12 harvest can still resume against the exact
  scratch script surface it launched with.

**Tested:** `python -m pytest burl/eval/test_star_metrics.py burl/train/test_star_corpus.py -q`
passes (6 tests).

---

## [2026-04-26 | 74464e9 | perf-on-the-table — name the speedup landscape]

Forward-looking topic page after the user's calibration that Gemma 4 E2B is mobile-class (1334 tok/s benched) but our harness sits at ~70 tok/s effective — two orders of magnitude of pure software cost, not model capacity.

**Touched pages:** [[topics/perf-on-the-table]] [[index]]

**Added:** [[topics/perf-on-the-table]]

**Updated:**
- [[index]] topics catalog gained the new page.

**Frontier shift:** Names the six engineering levers (prefix sharing, continuous batching, turn-aware token budgets, speculative decoding, parallel tool calls, quantization) and ranks by ROI. Compounded top-three is ~7–10× on M5 Max alone with no model changes — would land harvest-2 in 30–45 min instead of the 5h overnight slot it took. Not research, just engineering: each lever is a 2–5 day sprint. The page is reference; the work itself is for next sessions. The 12h-iter regime selects against breadth experiments ([[backwards-curriculum]] scout, rank ablations, prompt sweeps) — the 1.5h-iter regime opens that door.

**Why now:** the live n=180 base eval had a 50-min wave dominated by two long-tail decisions (the sync-wave straggler tax) that the user noticed and used as the calibration moment. Capturing the landscape before the iteration cycles forget what slow felt like.

---

## [2026-04-26 | 74464e9 | iter-without-regression — name the milestone]

The user surfaced the framing during the overnight cycle: harvest-2 + run-4 is the **first Burl iteration that landed without a new bug, pathology, or regression**. Iter-0 baked in eq-shy, iter-1 collapsed commit discipline, iter-5 had the rank-128 cliff, the 71-row run loss-collapsed, run-3 burned three launches before run-3b adapter wrote. Run-4 cleared all of these — harvest survived 5h+, trainer survived a probability-of-resume crash, eval ran end-to-end, adapter loaded standalone.

**Touched pages:** [[topics/iter-without-regression]] [[index]]

**Added:** [[topics/iter-without-regression]]

**Updated:**
- [[index]] topics catalog gained the new page (under [[commit-discipline-collapse]]).

**Frontier shift:** Names a milestone that's easy to underclaim ("nothing broke") but is actually the foundation everything else needs. Lists the six infra prerequisites that quietly enabled it ([[batched-harvest-resilience]], [[batched-eval-resilience]], [[resumable-checkpointing]], [[preserve-thoughts]] defaulted ON, [[regret-eval]] ported to Burl, [[commit-discipline-collapse]] named and explained). Forward-implications: r1-rationalization on the 299 base-harvest BBC bucket, FORCED_COMMIT-as-negative corpus enrichment, backwards-curriculum ratchet to trick 5, capacity scaling experiments — all of these become *cleanly testable* against a stable iter-2 base. Calibration paragraph at the end: 4000 decisions vs Zeb's hundreds-of-thousands is two ratchets in on a workstream that needs many more; "no regression" ≠ "no plateau"; the milestone is **stability**, full stop.

**Why now:** the user explicitly flagged the framing during recharge mode ("this is the first Burl iteration that didn't introduce a bug or regression"). Capturing the celebratory-but-bounded read while the prior-iteration regressions are still concrete enough to enumerate.

---

## [2026-04-26 | 74464e9 | burl-harvest-2 + run-4 — first STaR self-sharpening test, plateau confirmed]

The overnight ingest of harvest-2 (run-3c-as-rollout) → run-4 train (filter-only, same recipe as run-3c) → run-4 eval (paired n=180, cap=12, three-way fold against base + run-3c). The first end-to-end iter-1 → iter-2 test for filter-only STaR on Burl.

**Touched pages:** [[experiments/burl-harvest-2]] [[index]]

**Added:** [[experiments/burl-harvest-2]] — harvest+train+eval ingest as one coherent page.

**Updated:**
- [[index]] experiments catalog gained the new page.
- `scratch/belief_trajectory_rollout/star/STAR_EVAL_REPORT_2026-04-26.md` extended with §"Run-4 fold — three-way paired n=180".

**Frontier shift:** Names the **iter-2 plateau** clearly. Filter-only STaR on a same-shape corpus from a sharper rollout policy (run-3c) does not compound — run-4 lands at regret 2.97 vs base's 3.13 (within noise) and regresses ~1.05 vs run-3c (1.92). What it does deliver: clean commit discipline (FC 9.4% vs run-3c's 33.9%), back to base-comparable. The two-axis Pareto run-3c surfaced is real: run-3c trades commit discipline for play quality; run-4 reverses the trade. Neither is strictly dominant. Bucket distribution at the harvest level was essentially identical (strict pool 1062→1075, +13 dec) — the structural shape of which decisions land in which bucket is fixed by the seed pool, not by the rollout policy. The initial ILLEGAL=28.6% harvest-yield regression read was later corrected: both harvests were `--limit 2000` runs against 2800-row chunks, and `tag_corpus.py` filled the unattempted `global_idx=2000..2799` rows as placeholder ILLEGAL. On attempted `global_idx < 2000`, harvest-2 has 2000 trace summaries and 0 ILLEGAL rows. Forward-implication: filter-only iter-N is a flat slope at this scale; the next move is **changing the loss target** ([[r1-rationalization]] on BBC, FORCED_COMMIT-as-negative), not iterating on the same shape.

**Why now:** run-4 eval landed in the closing window of the overnight session (PID 51999, 45.6 min wall, 180/180 batched). The closer directive was explicit: fold three-way, write harvest-2 with corrected framing (not the early "iter-2 wins" overclaim), capture the play-quality plateau honestly. The iter-without-regression milestone holds at the *behavioral* level, but does not hold at the *play-quality* level — naming both publicly closes the loop on the overnight cycle.

---

## [2026-04-27 | fbe798f | perf-sprint playbook promoted to wiki]

Codifies the sprint-1 lessons (the burl-perf overnight session, [[burl-perf-phase0]] → [[burl-perf-phase3]]) into a reusable playbook so future sprints start armed. The first sprint failed at the wrap step because the loop message didn't restate the goal and "wrap and write the digest" felt like discipline rather than rationalization. The playbook closes that off-ramp.

**Touched pages:** [[perf-sprint]] [[perf-sprint-loop]] [[perf-sprint-goal]] [[perf-sprint-levers]] [[perf-sprint-traps]] [[perf-sprint-history]] [[index]] [[AGENTS]]

**Added:**
- [[perf-sprint]] — entry point. Kickoff line, team shape, three explicit wrap conditions, mandatory rules.
- [[perf-sprint-loop]] — the /loop message verbatim. Restates goal every fire; names idle as a bug.
- [[perf-sprint-goal]] — `scratch/PERF_GOAL.md` template. Quality bar + paired protocol + wrap-conditions reference, re-readable in 30s.
- [[perf-sprint-levers]] — 8-lever ROI-ordered ladder. Closed-lever pre-conditions. PLE quant landmine (broken set + safe set).
- [[perf-sprint-traps]] — recipes for the two Phase 4 crashes (`dynamic_roll` broadcast, `assert play is not None`), cross-scribe contention detection, comparison-anchor footguns, the wrap-rationalization warning.
- [[perf-sprint-history]] — append-only post-mortems. Sprint 1 entry as canonical form.

**Updated:**
- [[AGENTS]] — `playbooks/` directory recognized; `playbook` added to the kind enum.
- [[index]] — new "Playbooks" section catalogs the six pages.

**Retired:** none.

**Questions opened:** none. The relevant open questions live in `questions/open.md` already; the playbook references them.

**Frontier shift:** the wiki now has a how-to layer alongside the what/why layers. Playbooks are the first kind that's neither historical (sources/, experiments/) nor reference (entities/, topics/, decisions/) but procedural — read this and execute. The expectation is that sprint 2 starts by reading [[perf-sprint]] and ends by appending to [[perf-sprint-history]].

**Why now:** the user, post-sprint-1 wake-up, explicitly asked for promotion to wiki ("in-wiki is more first-class than project root"). The lessons were freshest now. Codifying late would have lost the texture of the failure modes (wrap rationalization, contention detection signals, the bench's hardcoded misleading log line).

## [2026-04-27 | unstaged | perf-sprint playbook simplified]

**Touched pages:** [[perf-sprint]] [[perf-sprint-loop]] [[perf-sprint-goal]] [[perf-sprint-levers]] [[perf-sprint-traps]] [[perf-sprint-history]] [[perf-on-the-table]] [[index]]

**Why:** the original promotion (fbe798f) over-specified the playbook with sprint-1 trauma laced through every page — wrap-condition predicates, mandatory rules, scribe team shape, "user is recharging" framing in the goal template, the 3.4× noise-floor claim repeated as doctrine, dead backlinks to phase pages that were never written. An implementer reading it at minute zero would hit conflicting instructions ("3.4× is the floor" vs "1.5× variance = contention"), unsatisfiable kickoff steps (read the doc and every doc it links to, half of which don't exist), and mood framing that bakes a single session's circumstances into universal procedure.

**Updated:**
- [[perf-sprint]] — collapsed to the contract: make it faster, verify equivalence with wall/K1/regret, don't give up. Removed team shape, scribe roles, kickoff procedure, wrap-conditions list, mandatory rules. Added scope (Burl-style mlx-lm on Apple Silicon).
- [[perf-sprint-goal]] — stripped recharge framing. EQUIVALENCE BAR replaces QUALITY BAR. "Don't give up" lives here and in the loop, nowhere else.
- [[perf-sprint-loop]] — kept goal-restating + idle-is-a-bug + "don't give up" as the loop's job. Dropped the wrap-conditions recital and the deliberate-features commentary.
- [[perf-sprint-levers]] — replaced dead backlinks (`burl-perf-phase{1,2,3}`, `harvest-cohort-abstraction`) with inline facts. Trimmed the per-lever budget paragraph.
- [[perf-sprint-traps]] — kept mechanical recipes (broadcast_shapes, AssertionError, hardcoded bf16 log line, comparison anchor). Removed the wrap-rationalization mood section. Folded clean-GPU contention floor (±4%, ~170 decode tok/s) into the contention detection signal.
- [[perf-sprint-history]] — sprint-1 trauma absorbed here as one entry: noise-floor misdiagnosis, wrap-rationalization, in-session retractions, what changed in the playbook.
- [[perf-on-the-table]] — entry-point description updated to match the new shape.
- [[index]] — playbook hooks rewritten.

**Frontier shift:** the playbook is now "clear goal + clear guidelines + trust the team" rather than predicate-and-procedure. Failures of past sprints are recorded as history, not as scaffolding on every page. "Don't give up" stays — it's the load-bearing instruction — but it lives in two places, in one voice.

## [2026-04-27 | unstaged | perf-sprint reshaped around Karpathy's autoresearch primitives]

**Touched pages:** [[perf-sprint]] [[perf-sprint-loop]] [[perf-sprint-goal]] [[perf-sprint-levers]] [[perf-sprint-traps]] [[perf-sprint-history]] [[index]]

**Why:** Karpathy's autoresearch (March 2026) collapses ML research to three primitives — one editable asset, one scalar metric, one time-boxed cycle with keep/discard — and gets clarity from aligning the solution to the problem. Same move applies here. The earlier simplification removed mood and dead backlinks but kept "wrap conditions" and "ledger row per lever" as procedural scaffolding. Replacing them with one metric (`wall_s_per_decision` on perf_subset_5, paired) plus a binary equivalence gate plus a TSV ledger structurally closes the wrap-checkbox loophole and makes every iteration's keep/discard decision unambiguous.

**Updated:**
- [[perf-sprint]] — leads with the contract paragraph (metric + gate). Adds editable-surface list (likely candidates: bench harnesses, eval harness, wax_museum, mlx-lm pin, batch flags) — non-strict, "go wild" with git as the safety net. Pins the TSV format (commit, wall_s, k1_match, regret_delta, peak_gb, status, description). The TSV is the digest.
- [[perf-sprint-loop]] — replaced loop message with a LOOP FOREVER block. Metric, gate, keep/discard rule stated together. "Don't give up" lives only here now (was in two places).
- [[perf-sprint-goal]] — collapsed to one paragraph: target, contract metric, equivalence gate values, ledger location.
- [[perf-sprint-levers]] — reframed intro: suggestions, not procedure. Hypothesis fuel for the loop.
- [[perf-sprint-traps]] — reframed intro: when the loop hits one of these, here's the smallest fix.
- [[perf-sprint-history]] — added one line: results.tsv is the truth, prose is texture.

**Design choices:**
- End-to-end metric — `wall_s` includes token generation, tool calls, harness overhead. Optimizing tool dispatch and prefix sharing both count.
- `aggregate_tok_s` deliberately left out of the TSV. Stick to one metric; learn the lay of the land; improvise if needed.
- Editable surface is a list of likely candidates, not strict. Trust the model + git.

**Frontier shift:** wrap conditions disappear structurally — the loop has two exits (metric hits target OR user typed stop). Paired protocol stops being a separate rule (it's step 3 of the loop). The sprint is interruptible — the user wakes up, reads the TSV, picks winners.

## [2026-04-27 | unstaged | perf-sprint context discipline + iteration-agent delegation]

**Touched pages:** [[perf-sprint]] [[perf-sprint-loop]] [[index]]

**Why:** sprint-1's team-of-scribes architecture wasn't actually about parallelism — it was about context isolation. Each scribe had its own fresh context to dump bench output, source reads, and tracebacks; the orchestrator stayed lean because it never saw the noise. The simplified single-threaded playbook lost that benefit and the orchestrator hits context-degradation thresholds 800k+ tokens deep into a long sprint. The fix isn't to bring back the team — it's to delegate each iteration (not each parallel scribe) to a fresh Agent. Single-threaded loop, isolated per-iteration contexts.

**Updated:**
- [[perf-sprint]] — added "Context discipline" section: orchestrator never reads bench output, source dumps, or tracebacks; each iteration delegates to a fresh Agent. Iteration agent contract: one coherent variant per spawn (co-required changes + obvious blocker fixes ship together); no side quests; wiki updates are the one sanctioned side effect; rigid return shape (one TSV row + 2 sentences). Includes a verbatim Agent spawn template.
- [[perf-sprint-loop]] — thinned orchestrator loop. Steps are now pick-variant, spawn-iteration, append-row, slack-update. The modify/run/parse/decide work moved into the iteration agent's context. "You do not read bench output, source dumps, or tracebacks" stated explicitly.

**Design choices:**
- "Coherent variant" not "atomic change." A stack of co-required knobs (e.g. lift batch ceiling + sweep batch + add prefill_batch_size=2) ships as one variant. Karpathy's program.md backs this implicitly — no atomicity rule.
- Wiki updates by iteration agents are deliberately encouraged, not just permitted. The wiki is the cross-iteration learning channel that closes the "slower cadence loses cross-iteration learning" critique of the delegation pattern.
- Return shape rigid (one row + 2 sentences) by contract. Forces summarization during the iteration, not after.

**Frontier shift:** the orchestrator is now structurally bounded in context cost. Each iteration costs ~2k tokens to the orchestrator (TSV row + brief note) regardless of how heavy the iteration was. 100 iterations = ~200k orchestrator context. The bench output, source dumps, and tracebacks live in iteration-agent contexts that die on return.

## [2026-04-27 | unstaged | perf-sprint sanctions web search for fast-moving deps]

**Touched pages:** [[perf-sprint]] [[perf-sprint-levers]] [[perf-sprint-traps]]

**Why:** Gemma 4 E2B is weeks old; mlx-lm ships frequently; spec-decode and continuous-batching state-of-the-art moves weekly. The iteration agent's default reflex is to reason from priors, which are stale by default in this domain. Trap recipes and lever notes also age — a workaround may already be fixed upstream; an "untested" lever may already be the upstream default. The fix is to explicitly sanction web search and tell the agent to reach for upstream changelogs, GitHub issue trackers, model cards, and recent papers when "common knowledge" is weeks old.

**Updated:**
- [[perf-sprint]] — added "Web search is sanctioned and encouraged" bullet to the iteration-agent contract. Spawn template now reminds the agent to load `WebSearch` / `WebFetch` via `ToolSearch` (deferred tools) and names the cases where primary sources beat priors.
- [[perf-sprint-levers]] — one-line note that lever notes age; web-search upstream before assuming "untested" or "could be already-applied" is current.
- [[perf-sprint-traps]] — one-line note that trap recipes age; web-search upstream changelog before spending an iteration on a workaround.

**Frontier shift:** the playbook now treats upstream web sources as a peer of the wiki's own pages. Wiki = synthesized state of the project; web = synthesized state of the deps. Both are primary sources from the iteration agent's perspective.

## [2026-04-27 | unstaged | perf-sprint emphasizes the /loop heartbeat as load-bearing]

**Touched pages:** [[perf-sprint]]

**Why:** observed in the wild — an orchestrator read the playbook, spawned one iteration agent, and stopped. The `/loop 10m` registration was buried in step 3 of "How to work" without flagging it as load-bearing, so the orchestrator skipped it. Without `/loop`, the orchestrator gets one turn and the sprint dies after the first iteration. This is the heartbeat that makes the architecture work.

**Updated:**
- [[perf-sprint]] — added a "Heartbeat" line to the contract paragraph (`/loop 10m` from [[perf-sprint-loop]], registered before the first iteration; load-bearing). Added a follow-up sentence to the kickoff section warning that the orchestrator's first job is to register the heartbeat. Reworded "How to work" step 3 to lead with "**Register the heartbeat**" and explain what registering does and doesn't do.

**Frontier shift:** none — this is a defect fix, not an architecture change. The architecture already required `/loop`; the playbook just didn't say so loudly enough.

## [2026-04-28 | unstaged | perf-sprint adopts orchestrator + backgrounded team-worker shape]

**Touched pages:** [[perf-sprint]] [[perf-sprint-loop]] [[perf-sprint-traps]] [[index]]

**Why:** the previous shape had the orchestrator block synchronously on each `Agent` spawn. While blocked, `/loop` couldn't fire — `/loop` only fires between orchestrator turns. So if a worker hung (mlx-lm wedge, OOM stuck process, bench infinite loop), the orchestrator hung with it and the heartbeat never lit up. The supervision was structurally dead exactly when needed most.

The fix uses Claude Code's team primitives (`TeamCreate`, `SendMessage`, `TaskStop`) to spawn the worker in background. `/loop` fires regardless of worker state and pings via `SendMessage`; if a worker hangs, the orchestrator can `TaskStop` and respawn. This keeps the architecture single-threaded (one worker at a time) but makes supervision real.

The "team" is a harness convenience — the team has exactly one member at a time. It's the addressability scope for `SendMessage` and the lifecycle handle for `TaskStop`, not a real team-of-agents architecture.

**Updated:**
- [[perf-sprint]] — replaced the "Heartbeat" line in the contract with an "Architecture" line that names the team primitive. Reworked "How to work" into a "Kickoff sequence" (load deferred tools → write goal → init TSV → TeamCreate → register /loop → spawn first worker) plus a "Steady state" block (driven by worker returns, not by /loop). Renamed "Context discipline" to "Architecture" and updated the rationale to name `run_in_background` as the mechanism that keeps supervision live. Spawn template now includes `team_name`, `name`, `run_in_background: true`, plus a SendMessage status hook in the prompt body.
- [[perf-sprint-loop]] — loop message rewritten as supervisory. Each fire: SendMessage worker for one-line status, slack-update, re-anchor. If silent for 2+ fires: SendMessage once more, TaskStop on no response, respawn fresh worker with same variant. Same variant wedges twice → crash row, pick different variant.
- [[perf-sprint-traps]] — added a "Stuck worker" section with the SendMessage / TaskStop / respawn recipe.
- [[index]] — playbook hooks updated.

**Design choices:**
- Worker drives iteration cadence; orchestrator spawns the next worker immediately on return, not on `/loop` fire. `/loop` is purely supervisory. Otherwise the loop interval becomes the iteration interval (10 min/iteration) which throws away the throughput.
- Same-variant wedges twice → crash + skip. Don't grind on a wedge variant indefinitely.
- Worker contract gains a SendMessage status hook (one-line response, no output paste) but is otherwise unchanged. Iteration agent contract still single-coherent-variant, no side quests, rigid TSV-row + 2-sentence return.

**Frontier shift:** the architecture now has explicit asynchronous primitives. The worker is non-blocking; the orchestrator can intervene on hangs; the supervision heartbeat is structurally guaranteed to fire.

## [2026-04-28 | unstaged | perf-sprint adds explicit worker-cleanup rule]

**Touched pages:** [[perf-sprint]] [[perf-sprint-loop]]

**Why:** observed during sprint 2 — backgrounded workers don't auto-release on return. Sessions persist until explicitly stopped, so over a multi-hour sprint with dozens of iterations, completed worker sessions accumulate and leak. The user flagged this after seeing the first two workers run.

**Updated:**
- [[perf-sprint]] — added "TaskStop the returned worker by name" to the steady-state on-return bullet, with a parenthetical explaining the leak. Added an end-of-sprint cleanup bullet (`TaskStop` active worker + `TeamDelete` the team). Added `TeamDelete` to the deferred-tool load list at kickoff. Added an Architecture paragraph explaining that workers don't auto-release and the orchestrator owns cleanup.
- [[perf-sprint-loop]] — added a CLEANUP step to the loop body: if any prior worker is in returned/idle state, `TaskStop` by name. Catches the case where the orchestrator missed cleanup between iterations.

**Frontier shift:** none — defect fix. The architecture already required explicit cleanup; the playbook didn't say so.

## [2026-04-28 | unstaged | perf-sprint-levers gains four mlx-lm-side levers]

**Touched pages:** [[perf-sprint-levers]]

**Why:** sprint 2 closed levers #1-#7 on the model+quant+kernel side and surfaced a fresh win on #6 (cohort abstraction MVP, iter 20). The model-side ladder is exhausted on M5 Max with current MLX/Gemma 4 stack; the harness-side ladder hadn't been written down. Per [[perf-on-the-table]] the bench is operating ~20× under raw mlx-lm capability, so the next factor-2 likely lives in the harness↔mlx-lm coupling, not in the model. Adding four levers to make that surface explicit and pickable.

**Updated:**
- [[perf-sprint-levers]] — appended rows #8–#11 to the active ladder. #8 prefill prefix-sharing (re-opens sprint 1's LRU-prompt-cache closure under its stated pre-condition; ~3–5% wall, cheap, low gate-risk). #9 CPU/GPU pipeline overlap audit (research-only first iter to map sync points; iter 10's PhaseTimer was GPU-only). #10 mlx-lm parallel-tool-call coupling (design pass first; constrained by wax_museum gate's one-call-per-turn rhythm). #11 Burl-aware continuous-batching dispatcher (STRUCTURAL flag only — multi-week project that belongs as its own sprint).

**Design choices:**
- Appended cleanly. Existing rows untouched, so worker descriptions that reference levers by number stay valid.
- Each new lever named "PROPOSED" or "STRUCTURAL" + first-iter shape (research-only / design-pass / iter-shippable) so spawned workers can scope their iteration before pulling.
- #11 explicitly marked "flag only — not for spawn picks." The active-ladder header already says "Suggestions, not procedure," but the multi-week scope is worth flagging at the row level.

**Frontier shift:** the playbook now distinguishes model-side and harness-side perf surfaces. Sprint 2 closed the model side; sprint 3 (or an extension of sprint 2 if it keeps running) has a written ladder of harness-side surfaces to climb.

## [2026-04-28 | unstaged | perf-sprint-levers gains tool-dispatch surface (#12, #13)]

**Touched pages:** [[perf-sprint-levers]]

**Why:** iter 10's `PhaseTimer` finding "tool dispatch hypothesis is dead — apply_step is just 4.78%" was correct on the *old* 68.9s sync-wave baseline but **inverts on the new 13.28s/decision continuous-batching floor**. Apply_step is 549ms × 6 turns = ~3.3s/decision regardless of model-side wall (tool dispatch is per-turn, not per-wall-time). At iter 14's floor that's ~25% of wall — the single biggest known overhead in the harness. Memory says tool execution is "sub-millisecond per call (table-cached)" — a ~1000× gap between expectation and measurement that demands diagnosis.

**Updated:**
- [[perf-sprint-levers]] — appended rows #12 and #13 to the active ladder. **#12** is a research-only diagnostic (mirrors iter 10's PhaseTimer pattern): wrap `_apply_step` in `burl/wax_museum/harness.py` with a sub-phase timer splitting into `chat_template_render`, `tool_call_inner`, `state_update`, `serialize_result`, `gate_validation`. Pure instrumentation; gate auto-passes; produces a fingerprint table. **#13** is a conditional fix that branches by what #12 reveals: (a) incremental chat-template caching, (b) gus non-cached path optimization, (c) avoid round-trip serialization, (d) pre-compute frozen-subset gus calls (bench-only, with explicit caveat that this is measurement separation, not production-translatable perf).

**Design choices:**
- Diagnostic + conditional fix is the same pattern that worked for iter 10 → iter 11. Keep it.
- #13(d) is explicitly bench-only with a "do NOT treat as production-translatable win" caveat — distinguishes "make the bench faster" from "make Burl faster" so the orchestrator doesn't game the metric without realizing it.
- The lever rows themselves cite the math: 4.78% of OLD wall = 25% of NEW wall, because tool dispatch is per-turn not per-wall-time. This is the kind of insight that ages without context, so it's encoded in the row text rather than just the log.

**Frontier shift:** none — the architecture and contract are unchanged. This corrects a stale conclusion ("tool dispatch is fine") that was correct on the old baseline and isn't on the new one.

## [2026-04-28 | unstaged | perf-sprint-levers gains five model+harness levers shaped for production scale]

**Touched pages:** [[perf-sprint-levers]]

**Why:** the user articulated production-scale framing ("hundreds of thousands or even a million+ decisions"; "thousands of turns would be a rounding error"). At that scale, ROI ranking changes — single-digit-% harness wins are dwarfed by levers that re-open closed surfaces (gate-passing quant, vocab pruning) because the savings compound across millions of forward passes. The lever ladder needs surfaces that haven't been varied yet so the next wave of iters has hypothesis fuel beyond just "scale cohort #6 wider."

**Updated:**
- [[perf-sprint-levers]] — appended rows #14–#18.
  - **#14 Runtime comparison probe** (research-only, cheapest first): mlx-lm vs llama.cpp vs mlc-llm vs candle on Gemma 4 E2B bf16. Theoretical bandwidth ceiling ~100–200 tok/s/stream; current 133–150 is ~50–60% of that, suggesting 1.5–2× headroom. Single afternoon's work; reshapes the rest of the ladder by establishing the actual ceiling.
  - **#15 KV cache quantization (int8)**: doesn't touch model weights so gi=0 quant-fragility doesn't fire. Cuts KV memory in half (pushes jetsam ceiling), reduces KV-fetch bandwidth (~5–10% wall). Cheap, low gate-risk, untouched surface.
  - **#16 lm_head vocab pruning / Burl-derivative checkpoint**: Burl's emit space is probably <2K unique tokens vs Gemma 4's 262K-vocab. Pruning lm_head → ~15–20% wall reduction. **At 1M+ decision scale, plausibly the single highest-value lever in the playbook** — weeks of M5 Max compute saved per full corpus run. Risks (Burl-only checkpoint, UNK semantics) are explicitly *features* at production scale because Burl is what runs.
  - **#17 Speculative prefill parallelism**: gate state deterministically dictates next-turn tool surface; speculatively prefill turn N+1 while decode N runs. ~3–5% wall stacked with #8.
  - **#18 Mixed-precision quantization with gi=0 protection** (multi-iter investigation): the gi=0 brittleness probably lives in specific layers, not all of them. Per-layer activation analysis → selective quantization preserving the brittle layer(s) at bf16. Re-opens previously-closed Q4/Q8 surface. Higher-risk multi-iter project but at scale, ~30–40% wall reduction with the gate intact dwarfs every other lever.

**Design choices:**
- Sequenced the rows by cost-of-discovery: #14 first (cheapest, most informational), #15 next (cheap win), #16 (structural Burl-derivative; needs distribution analysis first), #17 (harness-side stack with #8), #18 (multi-iter; sequence after #14 confirms runtime ceiling).
- **Production-scale framing baked into row descriptions**, not just the log. At 1M+ decisions, "Burl-only derivative checkpoint" is a feature; "weeks of compute saved" is a real metric. The lever rows make those tradeoffs explicit so future workers see the right ROI calculus.

**Frontier shift:** the playbook now has explicit hypothesis fuel for "what would close the gap to the bf16 ceiling" — runtime swap, model surgery, mixed-precision quant, KV quant, harness speculation. The model-side ladder isn't actually exhausted; it was exhausted *with respect to the surfaces tried*. Five new untouched surfaces are now visible.

## [2026-04-28 | unstaged | back out synchronous wax_museum eager-cache attempt]

**Touched pages:** [[wax-museum]] [[perf-sprint-traps]]

**Why:** mk5-main-7v4 implemented a synchronous whole-lattice registry cache, but the user's intent was ANE/Core ML overlap while Gemma was busy. The implementation did not use ANE, did not overlap with prompt/decode, and precomputed too broadly.

**Updated:**
- [[wax-museum]] — removed the eager tool-cache option section so the active entity page no longer advertises the rejected implementation.
- [[perf-sprint-traps]] — added "Synchronous whole-lattice wax_museum precompute is not ANE overlap" with the clean stub A/B: lazy 3.6s wall vs eager 13.5s wall on `perf_subset_5`, same legal/final behavior, 79 scheduled responses, 10 hits, 69 wasted.

**Side artifact:** `scratch/mk5-main-ane-sidecar-bead-draft.md` captures the replacement bead text because active `bd create` is blocked by the current `.beads` reinitialization state.

**Frontier shift:** whole-lattice pre-turn precompute is rejected. The next attempt must start with an ANE/Core ML proof and a turn-scoped overlapping sidecar, not a blocking registry memoization layer.

## [2026-04-30 | local | Gus strategy tags probe promoted]

**Touched pages:** [[entities/gus]] [[experiments/gus-strategy-tags-probe]]

**Why:** Winning 42 strategy-book work suggested a concrete empirical question: do
human-legible strategy tags help a small Gus-like policy model learn from public state,
or are they just explanation garnish?

**Updated:**
- [[entities/gus]] — added the current-frontier strategy-tag probe result and promoted
  file locations.
- [[experiments/gus-strategy-tags-probe]] — new experiment page with setup, feature
  shape, 100-game, 10k early-decision, and 28k early-decision results.

**Result:** explicit strategy tags contain real signal but do not beat `E[Q] N=10`.
On the 28k early-decision probe, the tiny base model scores 2.012 regret, the same
model with 68 global + 7×32 action-local strategy features scores 1.181 regret, and
`E[Q] N=10` remains far ahead at 0.167 regret.

**Frontier shift:** strategy tags are now a durable Gus experiment, not scratch. The
next question is concept-bucketed: find where tags already help most, especially
count pressure, trump pressure, off-risk/protection, donation windows, pounce windows,
and walker/endgame states.

---

## [2026-04-30 | 4a747f6 | catalog forge/analysis workstream into the wiki (t42-ff42)]

Brings the forge/analysis/ workstream into the wiki as first-class. Synthesis ingest, not a single-commit ingest — the underlying work landed across many commits between 2026-01-06 (`5ffdf58`) and 2026-01-31 (`4a747f6`); the wiki gap was the issue, fixed now via bead `t42-ff42`.

**Touched pages:** [[entities/forge-analysis]] [[topics/oracle-vs-human-play]] [[topics/risk-return-inverse]] [[topics/q0-positional-bias]] [[entities/forge]] [[index]] [[log]]

**Added:** 4 pages — 1 entity (`forge-analysis`), 3 topics (`oracle-vs-human-play`, `risk-return-inverse`, `q0-positional-bias`).

**Updated:**
- [[entities/forge]] — appended a "Standalone analytics workstream" section with backlinks to forge-analysis, oracle-vs-human-play, risk-return-inverse, and q0-positional-bias.
- [[index]] — catalogued the new entity + 3 topics.

**Frontier established:**
- forge/analysis/ is a publication-shaped statistical analysis of the perfect-information oracle — distinct from LEM/Burl/Gus modeling work. ~21 numbered notebook themes, per-section report writeups, executive summary at `forge/analysis/report/00_executive_summary.md`.
- The load-bearing caveat ([[oracle-vs-human-play]]) is its own page so any downstream wiki claim that wants to extrapolate to human play has a one-link reminder of the gap.
- Headline finding extracted as its own topic: [[risk-return-inverse]] (r=−0.38, medium effect, survives FDR + CV).
- The slot-0 Q-bias investigation in `forge/analysis/bias/` (20 probes, proposed shuffle fix not yet validated) lands as [[q0-positional-bias]] — reference for any future model retraining work.

**Questions opened:**
- Does the proposed shuffle fix (`bias/20-proposed-fix-shuffle.md`) actually eliminate the bias when validated? Open until [[gus]] or another model retraining incorporates it.
- Does the inverse risk-return correlation hold in marginalized data and (eventually) human play? Marginalized data is a partial bridge but full validation is untested.

---

## [2026-04-30 | cba521d | burl-chat workbench + post-commit Q&A research direction]

Standalone interactive workbench under `burl/chat/` for talking with Burl about a finished decision. FastAPI + in-process [[mlx-lm]] (no vLLM — abandoned twice on this project, never reintroduced) + Svelte 5 + Vite frontend. Loads any `harvest_batched_*` decision as a typed-segment conversation prefix (system, user, thinking, tool_call, tool_result, assistant_text, commit), color-coded by [[burl-2000-harvest]] bucket. Three implementation gotchas worth their own wiki page: MLX default GPU stream is thread-affine (single-thread executor required), sse-starlette emits `\r\n\r\n` frame separators that browser TextDecoder doesn't strip (split must be CRLF-aware), and Svelte 5 reactivity loses in-place mutations to objects already in `$state` (parser must replace segments by index, not mutate).

First-session findings opened a new research direction: **post-commit Q&A**. Talking with Burl after a hand the way a teammate would. Roberson's *Winning 42* chapters 2-8 are the canonical voice anchor — structurally a worked-example dialogue corpus, owned by the project via the user's family heritage.

**Touched pages:** [[entities/burl-chat]] [[experiments/burl-chat-spike]] [[topics/post-commit-q-and-a]] [[topics/at-risk-points]] [[decisions/chat-mode-primer]] [[decisions/play-adapter-lock-in]] [[entities/burl]] [[index]] [[log]]

**Added:** 6 pages — 1 entity (`burl-chat`), 1 experiment (`burl-chat-spike`), 2 topics (`post-commit-q-and-a`, `at-risk-points`), 2 decisions (`chat-mode-primer`, `play-adapter-lock-in`).

**Updated:**
- [[entities/burl]] — appended a "burl-chat workbench + post-commit Q&A research direction" section linking the new entity, experiment, primer decision, and lock-in decision.
- [[index]] — catalogued 1 entity + 2 topics + 1 experiment + 2 decisions.

**Frontier established:**
- **Adapter lock-in is real.** Stacking Q&A on top of a STaR-distilled play adapter does not work. e1-rank16 + harvested prefix + chat-mode primer + explicit "do not output a tool call" + a non-tool question → model still emits `commit_play({"domino_id":14})` mid-response, re-committing a play already in the prefix. Same prefix without the adapter (base Gemma 4 E2B) → engages cleanly, produces structured prose Q&A. A/B clean. See [[play-adapter-lock-in]].
- **Chat-mode primer is load-bearing.** Synthetic "Yeah, I committed N. Ask me anything" assistant turn injected after `commit_play` flips base Gemma from play-decision mode to chat mode via in-context recency. Without it, even base Gemma falls back to "I am Burl, my next action is to call commit_play." See [[chat-mode-primer]].
- **First product feedback from Burl on its own tools.** Base Gemma + a 9-word prompt produced a structured three-section critique of the eq_outcome_distribution and probe tool surface, suggesting (a) structured summaries before raw histograms, (b) explicit strategic labels, (c) "why" framing matching the [[at-risk-points]] frame. Real backlog item.
- **Voice gap visible.** Model spontaneously used Gus/forge vocabulary (Q axis, mean shifts, catalyst dominoes), not Roberson vocabulary (offs, walkers, double ahead of your off). To get the family-game voice the north star requires, either the tools must surface Roberson framing or a Roberson primer rides the system prompt. Probably both.

**Methodological lesson logged:** SSE consumers must be tested with `repr()` of raw response bytes, not eyeballed terminal output. The CRLF framing bug was invisible to every prior `curl` test because terminals strip CR. Cost: one false success cycle and a rebuild of the streaming consumer.

**Questions opened:**
- Does [[iter3-rules-adapter]] (90% bot-match Burl winner) suffer the same lock-in as e1-rank16, or is it more steerable due to less aggressive distillation? Adapter is on HuggingFace at `jasonyandell/gemma-4-e2b-texas42-burl-iter3-rules` — pull and A/B in [[burl-chat]].
- Does a Roberson primer (Flemmons foreword + chapter 2 paragraphs in the system prompt) shift the model's vocabulary toward the family-game register without retraining?
- Does bucket category (agreement / disagreement / forced / illegal) map to qualitatively different self-critique shapes? Need ~3-4 samples per bucket.
- Would a stronger chat-mode system-prompt override on top of the primer help on adapters that are merely steered, not welded?

---

## [2026-05-01 | unstaged | improvised-tools loop and the meta-layer lock-in finding]

Second working session in [[burl-chat]]. Wired up a hot-register tool layer ([[improvised-tools]]) so Claude (in another window) can read the live chat state, design a wax_museum-shaped tool against Burl's request, register it with one MCP call, and the user advertises it on the next turn. Tools persist to `burl/chat/server/tools_library/` as `<name>.py` files (`DESCRIPTION` constant + `def tool(...)`); the registry rehydrates from disk on import.

Three tools landed in the library across two decisions, each addressing a real failure visible in Burl's own transcript that turn:
- `board_snapshot` — wraps the existing `render_full_board_snapshot` in `burl/wax_museum/snapshot.py`. Built when Burl asked for "Comprehensive Game State Visualizer" on decision #0.
- `legal_plays` — names led suit + lists legal/illegal plays. Built when Burl committed an illegal 27(6-6) on decision #7 (must-follow ones from lead 2(1-1)) and asked for a "Strategic Synthesis Engine that picks for me." The literal request was answered with a state-tool, not a strategy-tool, per the wax_museum doctrine *"state tools answer WHAT IS the state — they never tell you WHAT TO DO."*
- `state_brief` — Burl's own preferred `[GAME STATE]` / `[CONTEXT & GOAL]` / `[PROTOCOL]` labeled-bullet rendering of the same data. Built when Burl said decision #0's input was "slightly confusing" and sketched the format.

UI: per-tool checkbox popover in the workbench header with `all` / `none` / delete (×) controls. Two bug fixes during the build — the `advertise tools` button was inert (only mutated segments without re-streaming; needed `await send("")`); and the auto-select `$effect` clobbered manual unchecks (needed a separate `seenToolNames` set so tools auto-select only on first appearance).

**Touched pages:** [[entities/burl-chat]] [[entities/improvised-tools]] [[topics/burl-tool-wishlist]] [[experiments/burl-chat-spike]] [[decisions/play-adapter-lock-in]] [[index]] [[log]]

**Added:** 2 pages — 1 entity (`improvised-tools`), 1 topic (`burl-tool-wishlist`).

**Updated:**
- [[entities/burl-chat]] — Files table extended with the registry, MCP server, library directory, and `snapshot.py` helpers; added an "Improvised-tool registry" section.
- [[experiments/burl-chat-spike]] — appended a "Session 2 (2026-05-01)" subsection documenting the three meta-asks, the doctrine moment with `legal_plays`, and the two UI bug fixes.
- [[decisions/play-adapter-lock-in]] — appended a "Meta-layer corroboration" section: the lock-in is structural ("the next assistant turn is a tool-call plan"), not just contextual to play states. Even when explicitly invited to chat about itself, Burl produces tool-spec plans in prose.
- [[index]] — catalogued the new entity + topic.

**Frontier shift:**
- The lock-in is at the structural level of "what an assistant turn looks like," not at the contextual level of "what to do at a play state." The post-commit Q&A adapter must train against this structurally — not just bolt a chat primer onto a play distribution.
- The lock-in is also **productive** as long as it is read sideways. Burl can name what would help its reasoning, and what it names is correct; it just names it in tool-spec form. That makes [[burl-tool-wishlist]] a corpus-mining strategy: every (Burl-asks, Claude-implements, demonstrated-improvement) triple is a candidate row for the future post-commit-Q&A training set.
- The improvised-tool layer is the operational answer to "vibe coding buddy" — Claude as the in-the-loop tool author. The library is the on-ramp; promotion to `burl/wax_museum/tools.py` is the destination for tools that earn their keep across decisions.

**Questions opened:**
- Does providing the named tool actually shift Burl's play on the same kind of decision next time? The wishlist is the question; the experiment is the answer. Pending.
- Can the wishlist be harvested across many decisions to bootstrap a real post-commit-Q&A corpus, or does the same ask recur and saturate quickly?
- What's the right doctrine line when Burl asks for a strategy-picker? `legal_plays` was the worked example (build the state-tool that closes the same gap), but harder cases will arrive — e.g., "rank my candidate plays by expected count" is borderline.
- Does swapping in the [[iter3-rules-adapter]] change the *shape* of the wishlist, or does the lock-in produce the same meta-structure across adapters?

---

## [2026-05-01 | unstaged | rerun-fresh + play_brief + first measurable lift on decision-1]

Second wave of the [[improvised-tools]] loop, same calendar day as the [[burl-chat-spike]] session 2. Three follow-on changes.

**`play_brief` tool.** Burl asked for `explore_game` output reshaped with a HEADLINE (variance + p_make), modes sorted by mass with `[BIG WIN]`/`[WIN]`/`[NEAR-BREAKEVEN]`/`[LOSS]`/`[DISASTER]` labels + catalysts, and a risk-profile line. Built on top of `WaxContext.get_or_build()` so it shares the cache with `explore_game` — calling both costs one set of oracle samples, not two. Doctrine intact: labels describe outcomes, not picks.

**Rerun-fresh in the workbench.** New header button. Pick a decision, check the desired improvised-tool subset in the popover, click `rerun fresh`. The workbench replaces `segments` with `[harvested_system + appended_tool_declarations, harvested_first_user_message]` and re-streams from turn 1. Burl plays the decision again with the new tools available from the system prompt onward — no chat-mode primer, no harvested trace to anchor on. The existing tool dispatch (improvised-registry checked first) handles new tools transparently.

**First measurable lift.** Reran `harvest_batched_20260425_072910` decision #1 (`BURL_BREAKS_CONSENSUS`, defense, position 2/4 in trick 1, lead 14(4-4) → led suit 4s). Original harvest played 25(6-4) — burned a 10-point count domino on trick 1, regret 3.53. Rerun-fresh with state_brief / legal_plays / play_brief / board_snapshot all available: Burl called `state_brief` first, immediately enumerated the legal subset (`I have 4(2-1) and 19(5-4) and 25(6-4). I can follow suit.`), and committed `4(2-1)` — a 0-count blank, defensively correct. State-brief's upstream legality clarity is now confirmed across two seats and roles (defense seat-3 trick-2 + defense seat-1 trick-1). Working hypothesis: state-brief lifts mean regret on follow-suit decisions where original-Burl explored an illegal candidate before catching the constraint.

**Two new findings worth their own pages.**

The first: **adoption is not automatic.** `play_brief` was registered, advertised, and never called in the rerun-fresh of decision-1. Burl followed the system prompt's literal `explore_game(play=X)` reference. `state_brief` got picked up because its self-description ("first read on any decision") was strong enough to clear the protocol's check. Documented in [[improvised-tools]] under "Adoption asymmetry" and in [[burl-tool-wishlist]] under "Adoption is not automatic." Cheap lever: tool descriptions that mimic protocol language. More expensive: patching the protocol section of the system prompt at rerun time (not yet implemented).

The second: **[[count-vs-pip-sum-confusion]]**, a separable rules-grounding bug. In the rerun-fresh decision-1 trace Burl wrote *"4(2-1) is a low count domino (2 points). 19(5-4) is medium count (5 points). 25(6-4) is high count (10 points)"* — confusing pip-sum with the official Texas 42 count value. Actual count values: 0/0/10. The two coincide for the five count-carriers (5-5, 6-4, 5-0, 4-1, 3-2) and only those, so the bug is silent ~5/28 of the time and bites the rest. Likely origin: the rules primer learned a "high pips → expensive" continuous proxy instead of the categorical labels. Fix path: improvised `count_ledger` tool → system-prompt patch → adapter retraining.

**Touched pages:** [[entities/burl-chat]] [[entities/improvised-tools]] [[topics/burl-tool-wishlist]] [[topics/count-vs-pip-sum-confusion]] [[experiments/burl-chat-spike]] [[index]] [[log]]

**Added:** 1 page — 1 topic (`count-vs-pip-sum-confusion`).

**Updated:**
- [[entities/burl-chat]] — added a "Rerun-fresh" section describing the two modes (join-at-end vs replay-turn-1).
- [[entities/improvised-tools]] — added `play_brief` to the library table; added "Adoption asymmetry" subsection on why `state_brief` got picked up and `play_brief` did not.
- [[topics/burl-tool-wishlist]] — added the `play_brief` row to the wishlist table; added "Adoption is not automatic" section listing the three intervention layers (tool description, protocol-text patch, adapter co-training).
- [[experiments/burl-chat-spike]] — appended a "Second wave" subsection covering `play_brief`, rerun-fresh, the decision-1 comparison, and the two new findings.
- [[index]] — catalogued the new topic.

**Frontier shift:**
- The wishlist loop now has a measurable lift signal, not just an aesthetic one. State-brief plus rerun-fresh produces strictly better play on a follow-suit decision the original Burl mishandled — without any model retraining. That's the demo template. The next experiment milestone: 5–10 such comparisons across diverse buckets and seats, recorded as a paired-regret table in `experiments/`.
- Adoption asymmetry (`state_brief` used, `play_brief` ignored) reframes the question. The improvised-tools loop is now in two stages — *will Burl call this?* and only then *will it lift his play?*. The first stage is downstream of system-prompt protocol text, not just tool quality.

**Questions opened:**
- Across N=5+ rerun-fresh comparisons, what's the mean regret delta from making `state_brief` available? Is it concentrated in `BURL_BREAKS_CONSENSUS` and `ILLEGAL` buckets, or does it lift `BURL_INDEPENDENT_WRONG` too?
- Will Burl ask for a count-ledger tool on a future decision, or does the count-vs-pip-sum confusion remain invisible to him because his pip-sum heuristic happens to land on the right answer often enough?
- What's the minimum protocol-text patch that gets `play_brief` into rotation? "Call `play_brief(play=X)` to examine a candidate" as a one-line replacement for the existing `explore_game` reference would be the natural test.
- Is there a third workbench mode — *patch-and-rerun*, where the user can edit the system prompt's protocol section before the rerun streams — that closes the adoption gap without code changes? Worth prototyping if the protocol-text lever pans out on the play_brief case.

---

## [2026-05-01 | unstaged | autoFillFromHarvest silent-fallback bug + reflection-deafness]

Third wave on `burl-chat`. One real bug fixed, one structural finding documented.

**Bug fix: `autoFillFromHarvest` silent wrong-args fallback.** When Burl emitted `explore_game(play=X)` for any X that wasn't in the harvest's recorded tool calls, the workbench's stream-end handler pre-populated the manual-review draft with the *first* matching `tool_result` by tool name, regardless of args. For decision #0 the harvest only recorded `explore_game(play=14)`, so every rerun-fresh `explore_game(play=25)` or `(play=20)` got pre-filled with the play=14 prose. The user clicked "feed" without re-reading; Burl reasoned over fabricated outcome distributions thinking he had explored multiple candidates. Three different play arguments returned identical output in one shared trace. Symptom-equivalent to a hard wiring bug, mechanism is a UX-quality lapse: the auto-filled wrong-args response is structurally identical to a real response and only became visible when one trace happened to call `explore_game` with three different args in a row.

Fix in `burl/chat/web/src/App.svelte`:
- `autoFillFromHarvest` returns `null` on args mismatch (caller fetches live or the user supplies manually).
- `explore_game`, `probe_best_case`, `probe_worst_case` joined `AUTO_SERVE_BASE` so they live-dispatch instead of going through the harvest-fallback path. Trade-off: live samples are not byte-identical to what the harvest recorded (N=20 fresh resample), so join-at-end mode no longer reproduces the harvest's exact numbers — but it always returns correct numbers for the actual args. For exact reproduction the user reads the events panel directly; the chat path is now correct-by-args, not faithful-to-harvest.

**Topic added: [[burl-reflection-deafness]].** During the same trace the user injected (via harness free-text feedback routed back as a `commit_play` tool_result): *"that is not the best play. why?"* Burl's response: zero engagement. Re-ran `explore_game`, re-probed, re-committed `14`. Three identical commits in a row. The pedagogical opening was absorbed into "the user wants me to do my decision job again." This is [[play-adapter-lock-in]]'s third symptom (alongside the wishlist's tool-spec response shape and the post-commit primer's load-bearing role). Implication for [[post-commit-q-and-a]]: the eventual training corpus has to include reflection turns explicitly, since the current model cannot produce them organically.

**Touched pages:** [[experiments/burl-chat-spike]] [[topics/burl-reflection-deafness]] [[index]] [[log]]

**Added:** 1 page — 1 topic (`burl-reflection-deafness`).

**Updated:**
- [[experiments/burl-chat-spike]] — appended a "Third wave" subsection covering the autoFill bug, fix, and reflection-deafness observation.
- [[index]] — catalogued the new topic.

**Frontier shift:**
- Past `BURL_BREAKS_CONSENSUS` analyses that *appeared* to show Burl exploring multiple candidates and selecting the best one need re-examination if they came from join-at-end chat sessions where the harvest didn't record the explored args. The autoFill silently produced uniform output. Going forward, `play_brief`'s headline (which always names the actual play in its first line) is the cheap diagnostic — if every `play_brief` in a trace shows the same `PLAY: X(p-p)` regardless of input arg, the bug regression is back.
- Reflection-deafness reframes a chunk of the post-commit-Q&A corpus question. We can't bootstrap reflections from organic chat with the current model; either hand-write from Roberson chapters 2-8 (canonical voice) or distill from a stronger model.

**Questions opened:**
- Does the [[iter3-rules-adapter]] (which we still haven't pulled locally) suffer reflection-deafness too, or is its less-aggressive distillation enough to engage with "why?" prompts?
- Does a system-prompt patch — e.g., *"if the user asks you a question instead of giving you a state, answer the question; do not call tools"* in the protocol section — close the deafness, or does the trained pattern override even that explicit instruction (parallel to the [[chat-mode-primer]] vs adapter lock-in case)?
- Now that `explore_game` outputs are trustworthy in rerun-fresh, is there a measurable regret delta when Burl is rerun on `BURL_BREAKS_CONSENSUS` decisions with the corrected dispatch? Worth a small N=5 batch to confirm before scaling.

---

## [2026-05-01 | f746b93 | w42 rich-tag many-signal probe]

**Touched pages:** [[w42-rich-tag-many-signal-probe]] [[index]] [[log]]
**Added:** 1 experiment page — [[w42-rich-tag-many-signal-probe]].
**Updated:** [[index]] catalogued the new w42 experiment.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- [[w42]] now has a live-W&B rich-tag probe on the same small split as the raw and v0 baselines. The many-signal public feature surface narrowly beats v0 on one seed (1.970 vs 2.000 mean regret) and improves raw-final tail risk, but remains report-only and underpowered.
- The useful signal still concentrates in count/donation and pounce-like proxy windows. True claim movement still waits for multi-seed runs or claim-specific detector/oracle evidence.

---

## [2026-05-02 | local | w42 W&B series logging standard]

**Touched pages:** [[w42-lab-infrastructure]] [[w42-wandb-series-logging-standard]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-wandb-series-logging-standard]].
**Updated:** [[w42-lab-infrastructure]] now links the named-axis series standard; [[index]] catalogued the page.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- [[w42]] now treats W&B as a trajectory notebook. Any long run with epochs, variants, claims/specs, bootstrap checkpoints, chunks, seeds, or eval checkpoints should log multiple points with a meaningful numeric axis.
- The shared W&B helper has `log_series_point(...)`; ablations now log generic `variant/*` metrics on `variant/index`, and setter-defense claim validation logs generic `claim/*` metrics on `claim/index`.
- The live smoke run `xq7q9bar` logged six points across epoch and bootstrap axes at `https://wandb.ai/jasonyandell-forge42/w42/runs/xq7q9bar`.

---

## [2026-05-02 | local | w42 multi-seed larger-eval replication]

**Touched pages:** [[w42-multi-seed-larger-eval-replication]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-multi-seed-larger-eval-replication]].
**Updated:** [[index]] catalogued the replication page.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- [[w42]] now has a five-seed raw/v0/rich replication on 2,800 held-out decisions, with live per-epoch W&B series for all 15 model runs.
- Raw-to-v0 and raw-to-rich gains held on the larger slice; rich-over-v0 is a modest positive signal, not a promotion decision or claim-ledger verdict.
- `E[Q] N=10` remains far stronger on the same eval slice, so the result supports continued feature work rather than final conclusions.

---

## [2026-05-02 | local | w42 initial survey close-out]

**Touched pages:** [[w42]] [[winning42-strategy-measurement]] [[w42-hugging-face-artifact-publishing]] [[w42-final-empirical-strategy-report]] [[w42-next-model-decision]] [[w42-promote-or-retire]] [[index]] [[log]]
**Added:** 4 pages — 2 experiment pages ([[w42-hugging-face-artifact-publishing]], [[w42-final-empirical-strategy-report]]) and 2 decision pages ([[w42-next-model-decision]], [[w42-promote-or-retire]]).
**Updated:** [[w42]] now points future readers at the initial survey synthesis and keep-as-research decision; [[winning42-strategy-measurement]] records that strategy tags help models but tactical advice remains mostly underpowered/context-limited; [[index]] catalogued the new pages.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The initial w42 survey is closed as a research map, not as a book verdict. Strategy tags are useful model inputs; exact odds/rules/scoring claims have narrow support; tactical claims need direct detectors and paired tests.
- HF publishing is deferred because current artifacts are research reports/checkpoints, not stable public datasets or promoted models.
- w42 stays active as research. The next model step is a targeted v2 direct-detector probe for one tactical regime, preferably setter pounce if current public-state/contract context can support it.

---

## [2026-05-02 | local | promote w42 to top-level workstream]

**Touched pages:** [[w42]] [[w42-promote-or-retire]] [[w42-hugging-face-artifact-publishing]] [[index]] [[log]]
**Added:** top-level `w42/README.md` and package marker.
**Updated:** tracked w42 code, reports, schemas, tables, and small checkpoints moved from `scratch/w42/` to `w42/`; wiki paths now point at the durable project home; local W&B directories remain ignored machine-state.
**Retired:** tracked `scratch/w42/` home.
**Questions opened:** none.

**Frontier shift:**
- w42 is no longer throwaway scratch. It is a durable project-root research workstream like Gus or Burl in repo shape, while still keeping a research boundary around model/checkpoint promotion.
- The promotion is about ownership and continuity, not about declaring the tiny w42 probes production-ready.
- Temporary unrelated notebooks and generated caches can still live in `scratch/`; durable w42 evidence and scripts now belong under `w42/`.

---

## [2026-05-02 | local | E[Q] browser visualizers refreshed]

**Touched pages:** [[eq-browser-visualizers]] [[candlewax]] [[index]] [[log]]
**Added:** 1 experiment page - [[eq-browser-visualizers]].
**Updated:** [[index]] catalogued the E[Q] visualizer runbook; [[candlewax]] links the browser visualizers as the visual companion to the tool-surface PDF fields.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The E[Q] web visualizers now have a portable local data-export path instead of relying on stale hardcoded `/home/jason/...` script paths.
- Browser Use verified all three local pages: aggregate 3D surface, per-action PDF discs, and game-journey value trajectories.
- The visualizer is a useful hypothesis tool for w42/E[Q] work: it makes near-tie, high-uncertainty, candlewax-shaped decision regions visible before any reranker or policy change is attempted.

---

## [2026-05-02 | a2db3c7 | burl-lab platform spec lands]

**Touched pages:** [[burl-lab]] [[burl-chat]] [[index]] [[log]]
**Added:** 1 entity page — [[burl-lab]] documenting the new deterministic experimentation platform replacing burl-chat.
**Updated:** [[burl-chat]] gains a status note flagging burl-lab as the active surface and itself as the reference predecessor (not yet superseded — that flips when burl-lab reaches parity); [[index]] catalogues the new entity and rewrites burl-chat's hook.
**Retired:** none.
**Questions opened:**
- Will phase markers stay harness-private as the post-commit-Q&A adapter co-trains, or get tokenized once the corpus harvests stabilize?
- Does HATEOAS `next_tools` advertisement actually shift Burl's tool selection, or does the model still defer to the system-prompt protocol-text (the [[improvised-tools]] adoption-asymmetry finding) even when the prior tool result names the next move?

**Frontier shift:**
- burl-chat is no longer the active workbench — it is the reference predecessor. New experimentation lands in `burl/lab/`.
- The architecture turns four spike findings into structural choices: (1) rendered protocol text from first-class ToolSpec replaces hand-edited primer prose; (2) `Stamp` makes timings part of the journal; (3) HATEOAS tool advertisement replaces "Burl plans a tool he doesn't have"; (4) Phase machine gives reflection a dedicated surface instead of relying on play-decision lock-in to crack open.
- The platform was first named `burl/harness/` before the team noticed the collision with the existing agent tool-loop runner package (~20 importers across `wax_museum/`, `haiku_spike/`, `candlewax_spike/`, `eval/run_move4_*`, `burl/chat/server/tools_runner.py`). Renamed to `burl/lab/`; misrouted files were consolidated via `git mv` during the spike. The existing `burl/harness/` package is untouched.
- SPEC.md (`burl/lab/SPEC.md`) is the canonical contract; build order is types → engine → tools → runtime. As of this entry, types + engine + tools have landed (transcript, tool, phase, engine modules + base ToolSpecs); runtime layer (render, drive, hf_sink, phases, server) is in flight.
- Citation note: this entry was originally written before the commit landed; it now cites `a2db3c7` ([[sources/a2db3c7]]) — the platform spine commit (31 files, 4619 insertions) that landed all three same-day burl-lab milestones in one shot.

---

## [2026-05-02 | a2db3c7 | burl-lab server runs end-to-end on fake engine]

**Touched pages:** [[burl-lab]] [[log]] [[questions/open]]
**Added:** none.
**Updated:** [[burl-lab]] gains a Status section: server live on port 18002 (alt of 8002), 11/11 tests pass (`test_transcript_roundtrip`, `test_engine_smoke`, `test_tools_base`, `test_render`, `test_drive_with_fake_engine`, `test_server_smoke`), `/api/health` + `/api/sessions` + `/api/move` wired, three base ToolSpecs registered, `events.jsonl` authoritative. Also documents the interim `state.json` companion as transient — pending `SystemSet` / `AdvertisedSet` Move kinds.
**Retired:** none.
**Questions opened:**
- When do `SystemSet` / `AdvertisedSet` Move kinds land in `core/transcript.py`, and does `state.json` get fully dropped at that point or does any read path linger?

**Frontier shift:**
- burl-lab transitions from server-spec to server-running. The Phase machine + Engine protocol + ToolSpec rendering + HATEOAS advertisement compose end-to-end against a fake engine — the architecture is no longer a paper claim.
- Real MLX engine integration is gated on a thread-affinity bug surfaced during runtime testing. The same single-thread executor pattern from [[burl-chat]] (`ThreadPoolExecutor(max_workers=1)` with model load and generate on the same thread) is the known fix; recovery in progress.
- One transient shape worth tracking: `state.json` is written alongside `events.jsonl` because `fold` does not yet reconstruct config moves. This is interim, not the contract — once the new Move kinds land, the wiki should not ossify the two-sources-of-truth shape.

---

## [2026-05-02 | a2db3c7 | burl-lab journal-canonical + post_turn lands]

**Touched pages:** [[burl-lab]] [[mlx-lm]] [[burl-chat]] [[log]] [[questions/open]] (resolved)
**Added:** none.
**Updated:** [[burl-lab]] retires the **Transient: `state.json` companion** subsection in place; Status now reads "events.jsonl is the only on-disk source of truth" with the journal-canonical test cited (`test_server_smoke.py::test_journal_is_canonical_no_state_json`). Adds a **Phase ownership of transitions** paragraph: drive is engine-shaped (no `PhaseExit`/`PhaseEnter`), server is transition-shaped (owns those Moves whenever `handle()` returns a non-`None` `next_phase`). Phase machine description bumped to ship `pre_game` + `in_run` + `post_turn`; module layout adds `phases/post_turn.py`. Test count 11/11 → **15/15** across the six test files. [[mlx-lm]] gains the **Upstream bug: module-level generation_stream** section (diagnosis + fix + submodule-shadowing trap). [[burl-chat]] notes that its single-thread executor pattern is necessary but **insufficient** for full MLX threading correctness; the executor's import path leaves the bug latent there.
**Retired:** `state.json` companion as a runtime artifact (the journal is canonical); the corresponding **Transient** subsection on [[burl-lab]] (retired in place per the prior log entry's standing instruction).
**Resolved:** the open question "When do `SystemSet` / `AdvertisedSet` Move kinds land in burl-lab's `core/transcript.py`, and does `state.json` get fully dropped?" — answered: `SystemSet`/`AdvertisedSet`/`ToolAdded`/`ToolRemoved` are journaled directly by phase handlers; `state.json` is gone; verified by test.

**Frontier shift:**
- burl-lab is now **journal-canonical**: every read goes through `fold(replay(session_dir))`, no snapshot file exists, and a server-smoke test enforces it. SPEC.md philosophy point 1 ("state is a fold over events") is no longer aspirational.
- The Phase Protocol's `next_phase` return value is the only place transition information lives. The drive loop never knows which phase it is in; the server is the only component that materializes phase boundaries as journal Moves. This split keeps drive engine-shaped and reusable across recorded / fake / real engines.
- The upstream `mlx_lm.generate.generation_stream` bug is fully diagnosed and fixed: rebind via `sys.modules["mlx_lm.generate"]` after `load()` on the executor thread. The submodule-shadowing trap (`from mlx_lm import generate` resolves to the function and silently no-ops) is what made the naive fix invisible; documented on [[mlx-lm]] so future readers do not retread it. burl-chat's import path happened to mask the bug; burl-lab surfaced it explicitly.
- One open question remains for the platform: does HATEOAS `next_tools` advertisement actually shift adoption when a real model is on the other end? Real MLX is wired but the experiment has not run yet.

---

## [2026-05-02 | local | w42 phase-2 research surfaces land]

**Touched pages:** [[w42]] [[w42-phase2-statistics-claims-ledger]] [[w42-phase2-seat-position-strategy-map]] [[w42-phase2-hidden-domino-threat-attribution]] [[w42-phase2-distribution-aware-ev-report]] [[w42-phase2-setter-pounce-direct-label-probe]] [[w42-phase2-84-weapon-preservation-probe]] [[index]] [[log]]
**Added:** 6 experiment pages and six top-level `w42/` artifact directories for phase-2 research.
**Updated:** [[w42]] now links the phase-2 surfaces; [[index]] catalogues the new pages.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- w42 phase 2 now has a concrete research bench rather than a discussion queue: a statistics ledger, seat/position strategy map, hidden-domino threat attribution design, distribution-aware EV report, setter-pounce direct-label probe, and 84 weapon-preservation probe.
- The statistics ledger is the bedrock: originally 62 rows here, now 64 rows after the Gus-corpus tactical deep dive. It separates supported exact/rules/scoring substrates and direct tactical-corpus evidence from underpowered tactical advice. No tactical book claim is promoted simply because its arithmetic substrate is true.
- The E[Q] visualizer insight has been operationalized: phase-2 reports now track threshold mass, tails, quantiles, branch shape, and belief-impact magnitude instead of reducing every decision to scalar mean EV.
- The direct tactical probes remain conservative. Setter pounce and 84 preservation produced label specs, fixtures, required fields, and leakage checks; dynamic rollouts/model probes are explicitly next work, not silently assumed.

---

## [2026-05-02 | local | w42 phase-2 decision table v0]

**Touched pages:** [[w42]] [[w42-next-model-decision]] [[w42-phase2-decision-table]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-phase2-decision-table]]; 1 top-level artifact directory - `w42/phase2_decision_table/`.
**Updated:** [[w42]] lists the decision table as the seventh phase-2 surface; [[w42-next-model-decision]] records it as the first bridge artifact for targeted probes; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- w42 now has a reusable v0 decision table rather than only separate phase-2 reports. It joins the E[Q] PDF visualizer sample to seat/role context, public trick state, actor hand/action facts, and distribution-aware labels.
- The table has 140 decision-state rows and 346 legal-action rows from 5 games, with 1000 samples per PDF. It reproduces the prior 68 scalar-EV omission decisions and adds detector tags for first-trick belief update, late threshold closure, last-to-act closure, defender damage leads, bidder first leads, setter count pressure, and partner donation.
- The missing columns are explicit: bid amount, bid margin, and hidden-world ownership are not present in the current visualizer JSONL. Hidden-threat holder/domino/impact fields remain blank until a joint-world generation pass lands.
- The table is a schema and slice-analysis artifact, not a training run, W&B run, HF artifact, or claim-ledger verdict.

---

## [2026-05-02 | local | burl/lab first wire run end-to-end]

**Touched pages:** [[burl-lab]] [[burl-chat]] [[log]]

First end-to-end wire run of the burl/lab platform: web → SSE → server :8002 → real `MlxEngine`. Session `d80349b45ad6` committed `domino_id=21 (6-0)` for `harvest_batched_20260425_072910` decision_idx=1 via the `commit_play` envelope, matching the canonical in-process smoke `3dc73cb67bc1`. First live confirmation that the Decision Protocol section is rendered from active `ToolSpec.protocol_phrase` (captured in `scratch/burl-lab-runlogs/rendered-system.txt`), not hand-edited. Full write-up — including the chat-vs-lab structural diff and a sampling-stochastic envelope-miss note from session `8ff6e41fd87e` — at [[burl-lab]] § "First wire run (session d80349b45ad6)".

---

## [2026-05-02 | local | w42 powered branch atlas v1]

**Touched pages:** [[w42]] [[w42-next-model-decision]] [[w42-phase2-hidden-domino-threat-attribution]] [[w42-phase2-distribution-aware-ev-report]] [[w42-powered-branch-atlas-v1]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-powered-branch-atlas-v1]]; 1 artifact directory - `w42/branch_atlas_v1/`.
**Updated:** [[w42]] now lists the powered branch atlas as the eighth phase-2 surface; [[w42-next-model-decision]] records it as the first executable hidden-impact measurement loop; [[w42-phase2-hidden-domino-threat-attribution]] now points to real hidden-threat rows instead of only the schema design.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- w42's branch-aware EV work is no longer only a visualizer/JSONL schema. The project generated two schema-v2 E[Q] games with N=1000 saved joint worlds and built 56 decision rows, 134 legal-action rows, and 1026 hidden-threat attribution rows.
- Hidden-holder impact is now measured by conditioning `q_per_world` on `(hidden_domino, holder)` and comparing mean Q, lower-tail mass, high-shelf mass, and std against the baseline action distribution. The labels remain offline-only and must not become live hidden-truth inputs.
- W&B is now used as a dashboard for report experiments: run `44z1kl9j` logs repeated points over `progress/decisions_processed` rather than only final summary fields.
- The pilot still uses fixed `bid_value=30`, so bid-margin and "bid only enough" claims remain untested until real auction metadata is attached.

---

## [2026-05-02 | local | w42 branch atlas scaled v0]

**Touched pages:** [[w42]] [[w42-next-model-decision]] [[w42-powered-branch-atlas-v1]] [[w42-phase2-hidden-domino-threat-attribution]] [[w42-phase2-distribution-aware-ev-report]] [[w42-branch-atlas-scaled-v0]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-branch-atlas-scaled-v0]]; 1 artifact directory - `w42/branch_atlas_scaled_v0/`.
**Updated:** [[w42]] lists the scaled atlas as a ninth phase-2 surface; [[w42-next-model-decision]] records the bid-aware threshold plumbing; [[w42-powered-branch-atlas-v1]], [[w42-phase2-hidden-domino-threat-attribution]], and [[w42-phase2-distribution-aware-ev-report]] point forward to the scale-up.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The branch-atlas loop now covers all ten declarations for seed 9430: 280 decisions, 773 legal-action rows, and 5955 hidden-threat rows at N=1000.
- The E[Q] generator now uses recorded `bid_value` for p_make thresholds, and the atlas computes threshold mass / hidden-threat shelf mass from each recorded bid value. Bid 30 behavior is preserved and tested.
- W&B run `7fwi2zwn` logs repeated progress points for the scaled report, including action rows, hidden-threat rows, branch rates, coverage, and wall time.
- The scaled v0 artifact still fixes `bid_value=30`; it validates declaration coverage and bid-aware plumbing, not real auction metadata, bid margin, or "bid only enough" strategy claims.

---

## [2026-05-02 | local | burl/lab logged arrows restored]

**Touched pages:** [[burl-lab]] [[logged-arrows]] [[index]] [[log]]
**Added:** [[logged-arrows]]
**Updated:** [[burl-lab]] records the Trace-based phase protocol; [[index]] catalogues the topic.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- burl-lab now has an explicit logged-arrow algebra for phase handling: `Trace[O] = (events: tuple[Move, ...], output: O | None)`.
- Phase handlers no longer append to disk or re-fold state. They return journalable Moves plus an optional next phase; the server interprets the trace by appending, streaming, folding, and materializing phase transitions.
- The narrower `WaxContext`-in-server cleanup remains a symptom; the deeper invariant is that harness steps compose by returning logs plus optional outputs rather than by smuggling side effects through phase code.

---

## [2026-05-02 | local | w42 Gus corpus tactical claim deep dive]

**Touched pages:** [[w42]] [[w42-gus-corpus-tactical-claim-deep-dive]] [[w42-phase2-setter-pounce-direct-label-probe]] [[w42-setter-defense-claim-validation]] [[w42-partner-support-claim-validation]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-gus-corpus-tactical-claim-deep-dive]]; 1 artifact directory - `w42/gus_corpus_claim_deep_dive/`.
**Updated:** [[w42]] lists the Gus-corpus tactical report as an active phase-2 surface; setter-pounce and partner-support pages point to the new direct evidence.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- w42 can use existing Gus v2 joint-world corpora for some tactical claim tests instead of regenerating seeds. The run processes 10 source files, 28,000 decisions, and 75,079 legal actions at N=200 sampled worlds per decision.
- Setter pounce moved from direct-label spec/proxy evidence to a powered corpus result on pip declarations: pounce-count actions beat same-decision alternatives by about +4.1 Q, and pounce-count actions that set now beat alternatives by about +6.1 Q.
- Reckless count donation into the bidder side is a strong negative control at about -8.4 Q versus non-reckless alternatives. Partner safe donation has a smaller positive paired signal, while unsafe partner count donation is strongly negative.
- W&B run `zm3jdrnj` logs progress per source shard; the report remains a corpus-slice result, not a model-training run, HF artifact, or universal book-claim verdict.

---

## [2026-05-02 | local | burl/lab harvested chat prompt import]

**Touched pages:** [[burl-lab]] [[log]]

`pre_game.load_decision` now imports the harvested [[burl-chat]] `prompt_system` alongside `prompt_user`, strips the legacy `# Decision protocol (wax_museum)` section and raw `<|tool>declaration:` blobs, and journals the cleaned prompt via `SystemSet`. The next engine render appends the lab-owned Decision Protocol from active `ToolSpec.protocol_phrase` values, preserving chat-era Burl grounding without letting the protocol/tool surface drift out of sync.

---

## [2026-05-02 | local | burl/lab mined chat tools]

**Touched pages:** [[burl-lab]] [[log]]

The four useful [[improvised-tools]] from [[burl-chat-spike]] now load into burl-lab as first-class `ToolSpec` wrappers: `state_brief`, `board_snapshot`, `legal_plays`, and `play_brief`. Implementations still delegate to `burl/chat/server/tools_library/`, but burl-lab now owns their schemas, examples, protocol roles, and protocol phrases, so the rendered Decision Protocol can name them directly.

---

## [2026-05-02 | local | w42 claim analysis matrix]

**Touched pages:** [[w42]] [[w42-phase2-statistics-claims-ledger]] [[w42-phase2-claim-analysis-matrix]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-phase2-claim-analysis-matrix]]; 1 artifact directory - `w42/claim_analysis_matrix/`.
**Updated:** [[w42]] lists the claim-analysis matrix as the eleventh phase-2 surface; [[w42-phase2-statistics-claims-ledger]] points to the routing matrix as planning metadata; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The 64-row w42 statistics ledger now has a generated test-design matrix with required fields, leakage risks, likely blockers, sample/power needs, target wiki pages, and next beads for every claim.
- Nineteen rows are fixture-only exact or deterministic substrates. Forty-two rows are routed to powered research queues, led by 84 dynamic generation, auction/bid-margin generation, direct detector implementation, bidder sequence counterfactuals, and doubles/no-trump regime generation.
- The matrix preserves the current claim statuses. It is not evidence that additional claims are supported; it is the route map for the next empirical beads.

---

## [2026-05-02 | local | w42 claim analysis harness]

**Touched pages:** [[w42]] [[w42-phase2-claim-analysis-matrix]] [[w42-phase2-claim-analysis-harness]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-phase2-claim-analysis-harness]]; 1 code package - `w42/claim_analysis/`; 1 smoke artifact directory - `w42/claim_analysis_smoke/`.
**Updated:** [[w42]] lists the harness as the twelfth phase-2 surface; [[w42-phase2-claim-analysis-matrix]] points its harness dependency to the new page; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The one-off Gus tactical deep-dive loop now has a reusable row-level harness for label metrics, label-vs-nonlabel paired contrasts, bootstrap CIs, examples, manifests, and W&B progress series.
- A branch-atlas smoke over 773 legal action rows produced 36 label metric rows and 14 paired contrast rows, with W&B run `rj3j0jsz` logging eight progress points over rows processed.
- A Gus claim-row smoke reproduced the six exported tactical labels, but its paired contrasts are explicitly limited because the exported JSONL is label-filtered rather than a full legal-action table.

---

## [2026-05-02 | local | w42 tactical claim replication]

**Touched pages:** [[w42]] [[w42-gus-corpus-tactical-claim-deep-dive]] [[w42-tactical-claim-replication]] [[w42-setter-defense-claim-validation]] [[w42-partner-support-claim-validation]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-tactical-claim-replication]]; 1 artifact directory - `w42/tactical_claim_replication/`.
**Updated:** [[w42]] lists the tactical replication as the thirteenth phase-2 surface; the Gus deep-dive, setter-defense, and partner-support pages point to the replication.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The tactical replication reruns all ten Gus v2 source shards: 28,000 decisions, 75,079 legal-action rows, and 3903 claim-labeled action rows.
- It preserves full legal-action rows for the reusable harness, then adds 166 label-slice rows and 133 paired-contrast slice rows over declaration, seat, trick, current-control, count amount, later-seat proxy, and sets-now context.
- The original narrow conclusions hold: pounce count is about `+4.1` Q, pounce-that-sets-now is about `+6.1`, reckless count is about `-8.4`, safe partner count is about `+0.7`, and unsafe partner count is about `-8.4` on paired same-decision contrasts.
- W&B run `jv9luhgp` logs ten progress points, one per processed source shard. No claim status is broadened beyond the already stated operationalized slice.

---

## [2026-05-02 | local | burl/lab prompt UX clarification]

**Touched pages:** [[burl-lab]] [[log]]

Fresh pre-game sessions still start with no system prompt (`rendered system · 0 chars`) until a `SystemSet` is journaled, but the UI now explains the two paths: manual `Set system prompt`, or `Load harvested decision + prompt` to import harvested `prompt_system` plus `prompt_user`. The tool drawer now counts registry rows in pre-game, so the initial surface reports `0/7 advertised` instead of the misleading `0/0 advertised`.

---

## [2026-05-03 | local | burl/lab prompt builder]

**Touched pages:** [[burl-lab]] [[log]]

Pre-game is now a walkable prompt-builder phase. The user can select the exact advertised tool set, click `Generate system prompt` to seed the default Burl base prompt, inspect the composed rendered system with the selected tools' protocol phrases, then explicitly `Start run` or `Ask Gemma now`. Harvested decision loading now fills the builder with `prompt_system` and `prompt_user` without automatically entering `in_run`, so prompt construction and model generation are separate logged-arrow steps.

---

## [2026-05-03 | local | burl/lab guided wizard]

**Touched pages:** [[burl-lab]] [[log]]

The web surface now presents the prompt-builder path as a four-step wizard: start a new session, build a prompt or load/chat from a harvested decision, select tools with presets or checkboxes, then confirm and ship to Gemma. The wizard drives the same logged-arrow moves (`generate_system`, `set_advertised`, `load_decision`, `ask_gemma`, `start_run`) while keeping the raw option composer behind an advanced console.

---

## [2026-05-03 | local | burl/lab no-context ship guard]

**Touched pages:** [[burl-lab]] [[log]]

The wizard and `pre_game.start_run` now require a user/decision prompt before entering `in_run`. `ToolSpec.requires_context` also keeps game-state tools hidden from the engine until a harvested decision has produced ctx, with a `missing_context` tool result as the last-resort guard. This prevents the footgun where a system prompt plus advertised game-state tools could be shipped with no harvested decision, causing context-bound tools such as `state_brief` to run with `ctx=None`.

---

## [2026-05-03 | local | burl/lab seeded decision lane]

**Touched pages:** [[burl-lab]] [[log]]

The guided wizard now exposes the intended seeded decision flow directly: optional chat, generate the system prompt from the selected tool protocol, select/apply tools, then `send_seeded_decision(harvest, seed)`. The arrow now uses rendered `board_snapshot()` prose as the user message instead of the harvested prompt text, without requiring `legal_plays` in the selected tool set. After a commit, the server journals `SessionOutcome`: selected tools, final domino, legal/illegal status, legal set, and pi/qmean/burl/oracle/consensus comparisons for later tool-selection mining.

---

## [2026-05-03 | local | w42 claim data inventory]

**Touched pages:** [[w42]] [[w42-claim-data-inventory]] [[w42-phase2-claim-analysis-matrix]] [[w42-doubles-no-trump-claim-validation]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-claim-data-inventory]]; 1 artifact directory - `w42/claim_data_inventory/`.
**Updated:** [[w42]] lists the data inventory as the fourteenth phase-2 surface; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The W42 recovery now accounts for the large local Gus corpus under `gus/data/`, not only promoted `w42/` artifacts or repo `scratch/`.
- A full one-chunk-at-a-time inventory inspected 113 payloads with no load errors: all 100 legacy seed-modulo chunks, the legacy 100-game file, all 10 v2 train files, and both eval files.
- The legacy corpus provides 10000 inferred games and 280000 decisions, with 1000 games per declaration. It supports broad within-regime play, action, and hidden-threat diagnostics, including Chapter 9 doubles-trump/no-trump tactical mining.
- The same inventory confirms the missing-field blockers: legacy chunks have no observed real `bid_value` or auction margin, and the v2 all-declaration files use fixed `bid_value=30`. Hard bid-only-enough claims and true 84-contract claims still require generated data.

---

## [2026-05-03 | local | w42 doubles/no-trump legacy mining]

**Touched pages:** [[w42]] [[w42-doubles-no-trump-legacy-mining]] [[w42-doubles-no-trump-claim-validation]] [[winning42-ch09-doubles-no-trump]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-doubles-no-trump-legacy-mining]]; 1 artifact directory - `w42/doubles_no_trump_legacy_mining/`.
**Updated:** [[w42]] lists the legacy mining pass as the fifteenth phase-2 surface; [[w42-doubles-no-trump-claim-validation]] points to the new action-row follow-up.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- Chapter 9 is no longer static-only. The large legacy Gus corpus supports within-regime declaration-7 and declaration-9 tactical proxy mining, even though same-hand no-trump-vs-doubles-trump regime choice still needs generated paired declarations.
- The run processes all 100 legacy chunks: 56000 declaration-7/9 decisions, 149415 legal action rows, and 25906 proxy-labeled action rows. W&B run `o96omty7` logs 20 progress points and the report artifact.
- No-trump double control is the strongest signal: early support-double spend proxies beat non-double alternatives by about `+5.76` Q, late double spend by about `+3.03` Q, and defender double weapons by about `+12.80` Q on paired same-decision contrasts.
- Broad doubles-trump low-double sacrifice and `6-5` dual-suit-top proxies do not promote claims by themselves. They need the book's missing gates: planned loss budget, missing higher doubles, off/walker payoff, suit depletion, and support-double preservation state.

---

## [2026-05-03 | local | w42 hidden-threat legacy mining]

**Touched pages:** [[w42]] [[w42-hidden-threat-legacy-mining]] [[w42-phase2-hidden-domino-threat-attribution]] [[w42-phase2-distribution-aware-ev-report]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-hidden-threat-legacy-mining]]; 1 artifact directory - `w42/hidden_threat_legacy_mining/`.
**Updated:** [[w42]] lists the hidden-threat legacy pass as the sixteenth phase-2 surface; hidden-attribution and distribution-aware EV pages point to the full-corpus follow-up.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- The hidden-threat bead `t42-0b4l.4` now has a full legacy-corpus pass: 100 Gus chunks, 280000 decisions, 748305 legal actions, and W&B run `74vfet6o` with 20 progress points.
- Hidden-holder impact is pervasive in this corpus: 85.16% of legal actions have top hidden-impact score at least `5.0`; mean top impact is `17.46`, and max top impact is `85.04`.
- The cleanest mitigation contrast is close-mean hidden downside. Across 4619 same-decision pairs, choosing the lower hidden-downside action changes mean by only `-0.021` Q with CI crossing zero, while reducing lower-tail mass by `-0.033` and hidden-downside score by `-7.49`.
- Broader safest-tail and top-threshold choices expose the tradeoff surface: tail safety can cost mean/threshold mass, and threshold-mass improvements can worsen lower-tail exposure. The result is diagnostic branch-impact evidence, not a central claim-status promotion.

---

## [2026-05-03 | local | w42 dynamic 84 branch lab]

**Touched pages:** [[w42]] [[w42-phase2-84-weapon-preservation-probe]] [[index]] [[log]]
**Added:** 1 dynamic artifact directory - `w42/eighty_four_weapon_preservation_probe/dynamic_branch_lab/`; 1 runner - `w42/eighty_four_weapon_preservation_probe/run_dynamic_branch_lab.py`.
**Updated:** [[w42]] records the generated 84 follow-up; [[w42-phase2-84-weapon-preservation-probe]] now includes the dynamic branch lab and W&B run; [[index]] updates the catalog description.
**Retired:** none.
**Questions opened:** how to inject exact late-hand states, or mine many seeds, so same-suit-pair and last-trick stopper claims are no longer limited by the greedy policy trace.

**Frontier shift:**
- Bead `t42-0b4l.7` now has explicit bid-84 generated data rather than only static shape evidence. Six constructed hands cover laydown control, protected one-off, straight-off named stopper threat, two-off ordering, same-suit pair/protector pressure, and dead-asset release.
- The run uses schema-v2 E[Q] generation with `bid_value=84`: 168 decision states, 584 legal action rows, 4497 hidden-threat rows, and W&B run `f7uzoo7f`.
- Dynamic proxy labels find 10 live double weapon actions, 21 live same-suit pair actions, 4 pair-protector actions, 7 dead-asset release candidates, 13 preserve-vs-spend paired decisions, and 23 offense trump-vs-final-off paired decisions.
- The first preserve/spend contrast is deliberately small and conservative: preserving lower-asset alternatives is `+0.136` mean Q with `+0.005` threshold-mass delta across 13 same-decision pairs. This proves the measurement surface exists, not that the broad book claim is settled.
- No central claim status changes. The next credible step is either explicit late-hand state injection or seed mining at scale for powered 84 endgame tableaux.

---

## [2026-05-03 | local | w42 bid-only-enough margin probe]

**Touched pages:** [[w42]] [[w42-bidding-risk-budget-claim-validation]] [[index]] [[log]]
**Added:** 1 artifact directory - `w42/bid_only_enough_claim_tests/`.
**Updated:** [[w42]] records the Chapter 2 bid-margin follow-up; [[w42-bidding-risk-budget-claim-validation]] now includes the generated counterfactual probe.
**Retired:** none.
**Questions opened:** how to add real or simulated auction histories so bid-only-enough can be tested with bidder seat, score, partner/opponent bids, pass/bid policy, and opponent response.

**Frontier shift:**
- Bead `t42-0b4l.5` now has a partial empirical probe instead of only a missing-data specification.
- The run generates 12 arbitrary hands, chooses two static-best pip declarations per hand, simulates 96 play outcomes for each fixed hand/declaration, and expands those same outcome samples across current-high-bid and actual-bid thresholds.
- The artifact has 24 hand/declaration rows, 1224 bid counterfactual rows, and 1104 positive unnecessary-margin contrasts. Mean delta versus minimum winning bid is `-0.111555` `P(make)` and `-0.223109` one-mark swing; 1040 contrasts worsen, 64 tie, and 0 improve.
- The result supports the same-contract arithmetic direction of "bid only enough," but it does not promote full auction discipline, natural bid buckets, partner bid signals, or opponent response claims.

---

## [2026-05-03 | local | w42 seat-position claim tests]

**Touched pages:** [[w42]] [[w42-phase2-seat-position-strategy-map]] [[index]] [[log]]
**Added:** 1 artifact directory - `w42/seat_position_claim_tests/`.
**Updated:** [[w42]] records the row-level seat/position follow-up; [[w42-phase2-seat-position-strategy-map]] now includes results, artifacts, commands, and caveats.
**Retired:** none.
**Questions opened:** which role/position claims need sequence counterfactuals or model probes because all legal actions in one decision share the same structural seat context.

**Frontier shift:**
- Bead `t42-0b4l.6` now turns the seat-position map into detector labels and tests over the 75,079 full legal-action rows from the tactical replication.
- The run emits 37 label metric rows, 36 role-position slice rows, 8 paired contrasts, 160 paired contrast slices, compact labeled rows, and examples.
- Structural seat/phase/role labels are slice evidence only. Action-local labels pair cleanly: defensive pounce count is `+3.85` Q over 489 pairs, pounce closure is `+6.76` Q over 128 pairs, partner support count is `+0.61` Q over 614 pairs, unsupported partner count into defense is `-8.35` Q over 802 pairs, closure take-trick is `+10.94` Q over 808 pairs, closure take-count is `+4.67` Q over 277 pairs, and closure slough-count is `-6.38` Q over 1803 pairs.
- No central claim status changes. The result is closeable as seat/position row-level evidence and as input to the claim-tag model probe.

---

## [2026-05-03 | local | w42 claim-tag model probe]

**Touched pages:** [[w42]] [[w42-claim-tag-model-probe]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-claim-tag-model-probe]]; 1 artifact directory - `w42/claim_tag_model_probe/`.
**Updated:** [[w42]] records the direct model-probe follow-up; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** how to normalize bid-risk, 84/endgame, doubles/no-trump, and public-safe hidden-threat proxies into one future row-model table.

**Frontier shift:**
- Bead `t42-0b4l.9` now has a direct legal-action-row model probe rather than only a proxy rich-tag rerun.
- The train/eval split uses `w42/seat_position_claim_tests/labeled_action_rows.csv`, with seeds `0..79` train and `80..99` eval: 59,893 train actions / 22,400 train decisions and 15,186 eval actions / 5,600 eval decisions.
- The primary run improves from `1.483` public-feature selected mean regret and `61.70%` oracle-best match to `1.319` regret and `63.64%` match with claim tags. Tail regret `>=5` drops from `10.43%` to `8.95%`. W&B run `gn7xxk14` logs the per-variant summary series.
- Family drops are modest but directional: dropping pounce/donation worsens mean regret by `+0.098` versus the full tag model, while dropping seat-position/closure worsens by `+0.053`.
- Bid-risk, 84/endgame, doubles/no-trump, and hidden-threat/distribution are documented as unavailable or eval-only for this training table. No claim-ledger status changes.

---

## [2026-05-03 | local | w42 claim-analysis synthesis]

**Touched pages:** [[w42]] [[w42-claim-analysis-synthesis-report]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-claim-analysis-synthesis-report]]; 1 artifact directory - `w42/claim_analysis_synthesis/`; 1 phase-3 epic - `t42-qtwb`.
**Updated:** [[w42]] records the phase-2 synthesis and phase-3 route; [[index]] catalogues the synthesis report.
**Retired:** none.
**Questions opened:** none.

**Frontier shift:**
- Bead `t42-0b4l.10` synthesizes all phase-2 child results after `.5`, `.6`, and `.9` closed.
- The synthesis table records every major family: claim matrix/harness, tactical pounce/donation, hidden threat, bidding risk, seat/position, 84, doubles/no-trump, model probe, and data inventory.
- No broad central claim-ledger status changes are made in the final synthesis. Narrow supports stay tied to their operationalized pages; broad book claims move to generated counterfactual phase-3 work.
- New epic `t42-qtwb` owns four next beads: auction-aware bid discipline, 84 endgame state injection, sequence/seat counterfactuals, and a joined claim-row model table.

---

## [2026-05-03 | local | w42 phase3 auction bid discipline corpus]

**Touched pages:** [[w42]] [[w42-bidding-risk-budget-claim-validation]] [[w42-phase3-auction-bid-discipline-corpus]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-phase3-auction-bid-discipline-corpus]]; 1 artifact directory - `w42/auction_bid_discipline_claim_tests/`.
**Updated:** [[w42]] records the first `t42-qtwb` follow-up; [[w42-bidding-risk-budget-claim-validation]] now links the phase-3 auction-pressure corpus; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** what real auction policy or logged auction source can replace the generated partner/opponent pass-value proxy.

**Frontier shift:**
- Bead `t42-qtwb.1` now has a generated auction-aware corpus rather than only a phase-3 plan.
- The run evaluates 32 generated deals, 384 seat/declaration contract labels, 608 auction contexts, and 16800 P0 bid-action rows, with W&B run `6cup1bat`.
- Bid-only-enough survives the stronger auction-pressure operationalization: across 14976 positive-margin bid rows, 12872 worsen, 2104 tie, and 0 improve versus the minimum winning bid.
- Natural bid buckets are now measurable but not broadly promoted: 68 / 384 contract labels land on the chapter's natural max-profitable threshold buckets.
- Partner bid signal is conditional under the generated proxy. P0 overcalls partner in 77 / 192 partner-high contexts, so the evidence supports a nuanced behavioral signal, not a static "partner bid means bid higher" rule.
- No central claim-ledger status changes. The result strengthens local support for the operational bid-only-enough slice and routes partner-signal claims toward real auction-policy data.

---

## [2026-05-03 | local | w42 phase3 84 seed mining corpus]

**Touched pages:** [[w42]] [[w42-phase2-84-weapon-preservation-probe]] [[w42-phase3-84-seed-mining-corpus]] [[w42-claim-analysis-synthesis-report]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-phase3-84-seed-mining-corpus]]; 1 artifact directory - `w42/eighty_four_seed_mining/`.
**Updated:** [[w42]] records the phase-3 84 seed-mining follow-up; [[w42-phase2-84-weapon-preservation-probe]] now points from the six-fixture dynamic lab to the natural seed corpus; [[w42-claim-analysis-synthesis-report]] records the closed `.2` route.
**Retired:** none.
**Questions opened:** how to turn the mined natural seeds into exact late-hand state injections or larger branch-atlas preserve/spend contrasts.

**Frontier shift:**
- Bead `t42-qtwb.2` closes through the documented seed-mining corpus path rather than arbitrary late-state injection.
- The scan covers 50000 seeds, 4 seats, and 7 pip declarations: 1400000 seat/declaration checks.
- The artifact emits 214229 candidate rows, 43013 unique candidate seeds, 256 recommended rows, and W&B run `f33g4fy1`.
- Mined surfaces include 22176 protected one-off rows, 8330 straight one-off rows, 183722 two-off same-suit rows, 140264 defender live-double rows, 206213 defender same-suit-pair rows, 85753 pair-protector-pressure rows, and one natural all-trump laydown.
- No central claim-ledger status changes. The result removes the hand-built-only blocker and gives phase 3 a natural seed menu for 84 branch-atlas/state-injection work.

---

## [2026-05-03 | local | w42 phase3 sequence seat counterfactuals]

**Touched pages:** [[w42]] [[w42-phase3-sequence-seat-counterfactuals]] [[winning42-ch03-bidder-play]] [[w42-claim-analysis-synthesis-report]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-phase3-sequence-seat-counterfactuals]]; 1 artifact directory - `w42/sequence_seat_counterfactuals/`.
**Updated:** [[w42]] records the `t42-qtwb.3` sequence/seat follow-up; [[winning42-ch03-bidder-play]] records the lead-plan and partner-support nuance; [[w42-claim-analysis-synthesis-report]] records the closed `.3` route; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** how to add hand-shape/state-injection gates for trump count, off count, reentry preservation, early-off exceptions, and low-trump command exceptions.

**Frontier shift:**
- Bead `t42-qtwb.3` now has a phase-3 branch-value counterfactual artifact over the 75079 legal-action rows from the tactical replication.
- The run emits 50 label metric rows, 14 paired contrasts, 394 paired contrast slice rows, compact labeled sequence rows, examples, and W&B run `kp0otpdo`.
- Follow-seat control is strongly supported: taking control from an opponent is `+11.564` Q across 1870 paired states, while count into opponent control is `-7.322` Q across 3526 pairs.
- Last-seat closure and setter pounce remain robust: closure take-trick is `+10.936` Q across 808 pairs, closure slough-count is `-6.377` Q across 1803 pairs, setter pounce count is `+3.846` Q across 489 pairs, and reckless setter count to bidder is `-7.829` Q across 2027 pairs.
- Partner count support is real but gated: bidder-side control count is `+0.608` Q across 614 pairs, while partner count into defensive control is `-8.351` Q across 802 pairs.
- Bidder lead sequencing remains context-limited rather than broadly promoted. Called-suit lead versus off-suit lead is `-1.935` Q across 1657 pairs, but called double beats lower called-suit lead by `+5.720` Q across 182 pairs. The next lead-plan test needs explicit trump/off/reentry/live-count gates.

---

## [2026-05-03 | local | w42 phase3 joined claim row model table]

**Touched pages:** [[w42]] [[w42-phase3-joined-claim-row-model-table]] [[w42-claim-tag-model-probe]] [[w42-claim-analysis-synthesis-report]] [[index]] [[log]]
**Added:** 1 experiment page - [[w42-phase3-joined-claim-row-model-table]]; 1 artifact directory - `w42/joined_claim_row_model_table/`.
**Updated:** [[w42]] records the `t42-qtwb.4` joined-table close; [[w42-claim-tag-model-probe]] points to the phase-3 continuation; [[w42-claim-analysis-synthesis-report]] records the `.4` result; [[index]] catalogues the new page.
**Retired:** none.
**Questions opened:** whether hidden public proxies need belief-calibrated features before they should be used by a row model.

**Frontier shift:**
- Bead `t42-qtwb.4` now has a joined public-safe legal-action table over 75079 rows and 28000 decisions.
- The table joins sequence/seat labels, partial auction-risk labels, partial public 84 bidder-structure labels, doubles/no-trump declaration/action labels, and hidden public pressure proxies. Hidden-owner truth, 84 defender assets, and auction partner/opponent pass values remain eval-only.
- On the seed-mod held-out split, public features alone score `1.3598` mean regret and `64.464%` best-mean match. All public claim families improve that to `1.1257` mean regret and `68.107%` best-mean match; tail regret `>=5` falls from `9.536%` to `7.250%`.
- Family drops identify sequence/seat as the main signal: dropping it gives `1.3678` mean regret, worse than the public baseline. Dropping bidding risk gives `1.1461`; dropping public 84 gives `1.1415`; dropping doubles/no-trump is nearly neutral; dropping hidden public proxy slightly improves to `1.1179`.
- W&B run `jvjuld7m` logs the variant series and artifacts. No central claim-ledger status changes.

---

## [2026-05-03 | local | w42 phase4 book-claim test sweep]

**Touched pages:** [[w42]] [[w42-phase4-sequence-handshape-tests]] [[w42-phase4-84-dynamic-seed-tests]] [[w42-phase4-doubles-notrump-regime-tests]] [[w42-phase4-laydown-rule-accounting]] [[w42-phase4-scoring-objective-tests]] [[w42-phase4-claim-completion-board]] [[w42-phase4-bidding-count-exposure-tests]] [[winning42-ch01-in-a-nutshell]] [[winning42-ch02-bidding]] [[winning42-ch03-bidder-play]] [[winning42-ch04-partner-support]] [[winning42-ch05-setter-defense]] [[winning42-ch07-taking-every-trick-84]] [[winning42-ch08-setting-84]] [[winning42-ch09-doubles-no-trump]] [[winning42-ch10-tournament-scoring]] [[winning42-ch12-advanced-bidding-playing]] [[winning42-ch16-statistical-odds]] [[index]] [[log]]
**Added:** 7 experiment pages - [[w42-phase4-sequence-handshape-tests]], [[w42-phase4-84-dynamic-seed-tests]], [[w42-phase4-doubles-notrump-regime-tests]], [[w42-phase4-laydown-rule-accounting]], [[w42-phase4-scoring-objective-tests]], [[w42-phase4-claim-completion-board]], [[w42-phase4-bidding-count-exposure-tests]]; 7 artifact directories under `w42/phase4_*`.
**Updated:** [[w42]] records the phase-4 sweep; chapter pages record the strongest supported/context-limited/blocker changes; [[index]] catalogues the new pages.
**Retired:** none.
**Questions opened:** which remaining blocker rows deserve arbitrary state injection, high-bid contract generation, real auction-policy data, or human/tournament population data.

**Frontier shift:**
- Phase 4 extends `t42-br7n` from a plan into seven concrete claim-test artifacts plus a completion board over all 64 ledger claims.
- The tactical lane sharpens the core folk rule: commanding called doubles beat off leads by `+1.316` Q, while generic non-double called-suit leads lose by `-3.682` Q. Partner closure count donation is strong, earlier donation is weak, partner count-liability leads are bad, and setter pounce/count-calling labels remain strong.
- The 84 lane turns mined natural seeds into reached-state action evidence: preserve expendable versus spend live assets is `+1.946` Q, dead-asset release is `+0.504` Q, and bidder trump-pull before final-off is `+4.295` Q. Final set attribution, full throwaway ladder, score 42-vs-84, and "good player" straight-off rates remain blocked.
- The Chapter 9 lane finally tests same-hand doubles-trump versus no-trump regimes: no-trump beats doubles-trump on most four-plus-double hands, while high/top double control is the near-flat pro-doubles slice.
- The deterministic lane verifies 29 Chapter 1 / laydown assertions with zero failures and turns the Chapter 3 final-deuce warning into a concrete rejected-laydown counterexample.
- The scoring lane supports core Chapter 10 mechanics: marks create early terminal states in `94.5%` of generated hands, erase defender partial points in made ordinary contracts, compress ordinary set severity, and disagree with point-score winners in about `15.5%` of proxy matches.
- The bidding/count-exposure lane closes the completion-board scope gap: three-plus trumps are much stronger in generated contracts, risk <=12 is modestly better, four/five offs are worse, natural max-profitable buckets appear in 66 / 384 rows, partner two-plus-double prior is about `58%`, and double-side protection is explicitly side-limited.
- No broad central ledger mutation is made by the wiki update. Rows are promoted only at the page/evidence level; exact private-state, high-bid, auction-policy, state-injection, and human/tournament population blockers remain explicit.
- [[w42-phase4-final-claim-audit]] independently confirms the closure condition: all 64 ledger rows have evidence and/or explicit bounded blockers, with no no-evidence/no-blocker rows.
- [[w42-book-claim-synthesis-and-ai-directions]] records the post-closure synthesis: confirmed claims, unconfirmed technical blockers, distribution-aware E[Q] alternatives, and model/Burl/Gus experiment directions.

---

## [2026-05-03 | local | w42 book validation v1 wave 1]

**Touched pages:** [[w42]] [[w42-book-claim-synthesis-and-ai-directions]] [[w42-bookval-v1-wave1-distribution-lens-reranker]] [[w42-bookval-v1-wave1-mark-utility-transform]] [[w42-bookval-v1-wave1-hidden-threat-impact-ranker]] [[w42-bookval-v1-wave1-cross-ai-agreement]] [[w42-bookval-v1-wave1-independent-audit]] [[index]] [[log]]
**Added:** 5 experiment pages — wave 1 of the book-validation campaign (distribution-lens reranker, mark-utility transform, hidden-threat impact ranker, cross-AI agreement, independent audit). Artifacts under `w42/book_validation_v1/wave1/<bead>_<slug>/`. Wave 0 baseline + agent rules of engagement under `w42/book_validation_v1/`.
**Updated:** [[w42-book-claim-synthesis-and-ai-directions]] absorbs Wave 1's structural findings and ledger absorptions; `w42/statistics_claims_ledger/claims.csv` and `w42/phase4_claim_completion_board/completion_board.csv` move two Ch 10 rows to context-limited; `w42/phase4_scoring_objective_tests/claim_summary.csv` normalizes a non-vocabulary status string. Status counts after wave 1: supported 23, context-limited 14, underpowered 20, not-yet-tested 5, contradicted 2.
**Retired:** none.
**Questions opened:** can a bid-aware E[Q] generator land in time to unblock Ch 10 mark-multiplier tests; how to refine the three over-firing detectors (`ch05_reckless_count`, `ch03_called_non_double`, `ch05_setter_pressure_regime`) without losing their within-pair contrast value.

**Frontier shift:**
- Tail-aware utilities (CVaR_10, robust_q25) agree with EV at 82-83% on the seed-9430 branch atlas, while p_make / threshold_mass only agree at 59%. The book's "manage tail risk" framing is more aligned with optimal play than its "make first" framing.
- mark_ev is algebraically identical to p_make at bid=30 with one-mark multiplier. Genuine mark-vs-point flips are 3.6% of decisions; 81.5% of nominal flips are surface-flattening artifacts. Bid-aware E[Q] generation is now a hard prerequisite for further mark-objective work.
- Hidden-threat attribution surfaces concrete training targets: trump-count tiles are 100% directionally helpful as load-bearing tiles; 5-5 in twos and 4-4 in no-trump are the highest-impact non-trump load-bearing tiles; right- and left-setter seats are asymmetric in load-bearing-tile category, contradicting the book's symmetric Ch 5 treatment.
- Two Ch 10 ledger rows promoted to context-limited (`ch10-point-system-skill-signal`, `ch10-timed-marks-advancement-objective`) after the independent audit found phase-4 worker evidence the prior audit had not absorbed. The `ch10-tournament-speed-tradeoff` worker artifact's non-vocabulary status string was normalized.
- Three detectors flagged for refinement (not retirement): `ch05_reckless_count` (mean regret 9.18 over 2,300 fires - overfires beyond qualifying window); `ch03_called_non_double` (within-pair contrast valid, action-level endorsement wrong 86% of the time); `ch05_setter_pressure_regime` (regime label, not action label).

---

## [2026-05-03 | local | w42 book validation v1 wave 2 infra]

**Touched pages:** [[w42]] [[w42-book-claim-synthesis-and-ai-directions]] [[w42-bookval-v1-wave2-infra-design]] [[w42-bookval-v1-wave2-reentry-preservation]] [[w42-bookval-v1-wave2-bid-aware-atlas]] [[w42-book-validation-campaign]] [[index]] [[log]]
**Added:** 3 experiment pages — Wave 2 infra design, Wave 2.A reentry preservation probe, Wave 2.B bid-aware E[Q] atlas. Forge core extensions: `GameStateTensor.from_snapshot/to_snapshot`, `generate_eq_from_snapshots`, `--snapshot-file` CLI flag (commit 19fc675). W42-side bid-aware driver and 5,550-row joined action table (commit 0c802d4).
**Updated:** [[w42-book-claim-synthesis-and-ai-directions]] absorbs Wave 2 infra-build findings and the cross-bid `mark_ev` divergence. [[w42-book-validation-campaign]] marks Waves 2.A and 2.B closed.
**Retired:** none.
**Questions opened:** when does the 50-seed × 1000-sample CUDA sweep land for ledger-moving statistical power; should the reentry-preservation corpus be rebuilt on oracle-greedy trajectories before downstream Ch 03 work treats its `underpowered` direction as evidence; does bid=84 strategic interpretation require filtering to ≥4-double hands or accept the engine's permissive enforcement.

**Frontier shift:**
- `forge.eq.GameStateTensor` gains a public mid-game snapshot interface. The forge engine already produced these states via `apply_actions`; what was missing was the entry-point constructor, and the `from_snapshot`/`to_snapshot` round-trip plus 6 new tests prove the schema (`forge.eq.snapshot.v1`) is consistent.
- The first state-injection probe (200 reentry-shape snapshots, bid=30, M5 MPS, 50 samples) returns direction `consume > preserve` with EV delta `-1.62` (CI `[-2.93, -0.31]`), correctly self-classified as `underpowered`. Random-play context bias dominates; oracle-greedy trajectory regeneration is the next prerequisite for promotion.
- Bid-aware E[Q] generation now exists W42-side (forge already supported `--bid-values`). At bid=30 vs `branch_atlas_scaled_v0`, 10/10 decl_id pairs match within sampling noise; aggregate mean-EV is the correct validation contract because two stochastic oracle runs diverge in trajectory after decision 0.
- Cross-bid `mark_ev` divergence breaks the Wave 1.2 algebraic-identity finding for inter-bid comparisons: 56-63% of actual-action mark_evs change at bids 32-42 vs bid=30; 100% change at bid=84. The structural mechanism is that the Q-space threshold for "made" rises with bid (`tq_off = 2·bid - 42`), so even with multiplier=1 the mark utility distribution shifts.
- Wave 2 unblocks Wave 2.C-2.H (six paired-bid / state-injection probes for Ch 02 / Ch 04 / Ch 05 / Ch 08 / Ch 10 / Ch 12). Smoke-scope evidence is sufficient to start; ledger-moving statistical power requires the 50-seed CUDA sweep.
## [2026-04-27 | 1f11d28 | burl-perf-phase0 — measurement harness for the speedup sprint]

The foundation under [[topics/perf-on-the-table]]: a tracked bench that drives the production batched eval path against a frozen 5-decision subset and records per-decision wall, prefill/decode tok-s, peak memory, and a K1-grade-match-pct vs the latest baseline-bf16 ledger row. Phases 1–3 (cheap wins, continuous batching + prefix sharing, speculative decoding + quantization) thread their levers through `--variant <name>` and write a row each.

**Touched pages:** [[experiments/burl-perf-phase0]] [[topics/perf-on-the-table]] [[index]]

**Added:** [[experiments/burl-perf-phase0]] — frontmatter + Subset rationale + Measurements + Determinism notes + Pointers.

**Updated:**
- [[topics/perf-on-the-table]] gained a "Measurement harness" section with the canonical baseline-bf16 numbers (79.5s/5dec, 87 decode tok/s, 11.59 GB peak) and the Phase-1+ noise floor read; bumped `last_updated` to `1f11d28`.
- [[index]] experiments catalog gained the new page.

**Frontier shift:** Names the bench, freezes its inputs (`burl/eval/data/perf_subset_5.jsonl` covers gi=0/36/72/104/136 = trick positions 1/3/5/6/7 across declarations 0..4), publishes the canonical baseline-bf16 row at `1f11d28`, and documents the temp=0.6 noise floor (wall ±0.5%, decode tok/s ±9%, K1 grade match 80–100% on the 5-row subset). The 5-row floor isn't tight enough to confirm sub-10% regret deltas; that's why the bench also accepts `--subset 560` for the phase-exit gate. Promotes `gus_eval_bridge.py` from `scratch/belief_trajectory_rollout/diagnostic/` to `burl/eval/` so tracked benches can resolve `global_idx → BurlDecision` without sourcing from scratch.

**Why now:** three other scribes (B, A, C) are blocked on this row. Phase 0 had to land first because every later finding hangs on the bench's accuracy, and all three downstream scribes need the same frozen subset + ledger schema to write rows comparable across runs.

---

## [2026-04-27 | 29da3d2 | burl-perf-phase2 — continuous batching ships at 1.8–2.1×, prefix-cache closes negative]

Scribe A's closeout: lever 1 (LRUPromptCache prefix sharing) and lever 2 (continuous batching) for [[topics/perf-on-the-table]]. Lever 1 closed at 0× on M5 Max — heterogeneous-cache batched decode pads to the longest cache and chat-template re-rendering breaks key alignment, costing both speed (84 → 45 decode tok/s) and correctness (60% K1 match). Lever 2 lands at **1.8–2.1× wall** on the bench's 5-row temp=0 subset (71 s → 34–40 s) via a `BatchGenerator`-backed dispatcher (`run_bench_continuous` in `burl/eval/bench_decision_latency.py`).

**Touched pages:** [[experiments/burl-perf-phase2]] [[topics/perf-on-the-table]] [[questions/open]] [[index]]

**Added:** [[experiments/burl-perf-phase2]] — full lever-1 negative-result writeup + lever-2 results table + production-harvest migration plan.

**Updated:**
- [[topics/perf-on-the-table]]: levers 1 and 2 in the ranked list now carry their measured outcomes; bumped `last_updated`.
- [[questions/open]]: filed the question of how the [[topics/batched-harvest-resilience]] wave-sentinel + quarantine layer migrates onto a continuous dispatcher.
- [[index]]: added phase-2 experiment.

**Frontier shift:** Names the perf-on-the-table prediction wrong on lever 1 (the "1.5–2× expected" line was based on the single-stream argument that doesn't hold when the batched decode has to pad heterogeneous KV widths), and right on lever 2 (the "3–5×" estimate; the bench measured 1.8–2.1× on the 5-row subset which is the conservative lower-bound — the harvest-level straggler tail savings will be larger). The compounded realistic stack at the wiki's calibration calculus drops from 7–10× to roughly 1.8 × Phase 1 × Phase 3.

**Why now:** Phase 2 had a 90-min budget; lever 1 burned about half of it on the negative-result loop, lever 2 landed cleanly in the second half. Closing in the same session keeps the wiki + ledger consistent before scribe-C's Phase 3 work picks up.

---

## [2026-04-27 | 0310b12 | phase-2 caveat — GPU-contention disclosed, root-cause writeup, dispatcher design]

Team-lead paused new bench runs because cross-scribe GPU contention with scribe-B's parallel mlx-lm batch=5 jobs is consistent with the same-config baseline-t0 walking 71 → 73.7 s and the lever-1 prefix-cache rows hitting 114 s and 137 s.  All Phase-2 wall-time magnitudes are pending re-validation.  Used the pause window for non-GPU work: deeper mlx-lm source audit, Lever-1 root-cause writeup, continuous-batching dispatcher design doc.

**Touched pages:** [[experiments/burl-perf-phase2]] [[topics/perf-on-the-table]] [[topics/continuous-batching-dispatcher-design]] [[index]] [[log]]

**Added:** [[topics/continuous-batching-dispatcher-design]] — submit / pump / close API for a `ContinuousDispatcher` class wrapping mlx-lm's `BatchGenerator`; cohort-based OOM resilience that preserves [[topics/batched-harvest-resilience]]'s wave-sentinel + quarantine semantics under continuous batching; explicit acknowledgement that the current `run_bench_continuous` is inline and the class extraction is a follow-up refactor.

**Updated:**
- [[experiments/burl-perf-phase2]] gained a top-of-page contention caveat and a "Lever 1 — root-cause writeup" section diagnosing the two structural failure modes (`_merge_caches` heterogeneous-pad penalty + chat-template re-rendering vs trie-key alignment) with line-cited sources from `mlx_lm/models/cache.py` and the Gemma 4 `chat_template.jinja`.
- [[topics/perf-on-the-table]] gained a "What mlx-lm 0.31.2 actually exposes" section: `batch_generate` / `BatchGenerator` / `LRUPromptCache` API surface, the constraints that ruled the naive Lever-1 shape out (model-key hashability, `BatchKVCache.merge` padding, `prefill_batch_size=8` broadcast bug, chat-template structured re-extraction), and the "right pattern for prefix reuse" derived from `mlx_lm.server.py`.  Compounded-stack estimate revised from 7–10× down to ~4–6× for the Phase-2 contribution.
- Lever-1 and Lever-2 entries in the ranked list now flag wall magnitudes as contention-suspect while preserving the contention-independent structural claims.

**Frontier shift:** The Phase-2 *direction* (Lever 1 fails, Lever 2 wins) survives the caveat because it rests on structural mlx-lm properties, not measured wall.  The *magnitude* (1.8–2.1× for Lever 2) is parked pending clean re-run.  The compounded realistic stack at the wiki's calibration calculus drops from 7–10× to roughly 1.5 × Phase 1 × Phase 3 — which means Phase 1 and Phase 3 carry more of the speedup load than the original perf-table estimate assumed.

**Why now:** Pausing on GPU lets the wiki absorb what was learned without churning the conclusion when the clean re-run lands.  The structural arguments stay; the numbers will be replaced.

---

## [2026-04-27 | unstaged | burl-perf-phase3 — research-mode spec, two dragons disclosed]

Scribe-C's Phase-3 research-mode landing: full spec page for the speculative-decoding + quantization phase, written during the GPU pause (scribe-B holds the bench).  Two structural findings forced the spec to bend before any wall measurement:

1. **mlx-lm 0.31.2 spec decode is single-stream-only.**  `speculative_generate_step` (`mlx_lm/generate.py:473`) plumbs through `stream_generate` and the CLI/HTTP server, but **not** through `batch_generate` / `BatchGenerator` — the path [[burl-perf-phase2]] just landed.  Confirmed independently via LM Studio's MLX engine raising `SpeculativeDecodingNotSupportedError` even at batch=1 (lmstudio-ai issues #269, #1519).  Consequence: spec decode cannot stack on Phase-2's continuous batching; choosing it means accepting single-stream inference and losing Phase-2's parallelism win.  Anchor numbers: 43 tok/s single-stream vs ~84 tok/s batched — spec decode needs >2× to catch and >4× to win.
2. **There is no Gemma 4 E0.5B.**  `google/gemma-4-E2B-it` is the smallest Gemma 4 release; the team-lead spec assumed an E0.5B based on [[perf-on-the-table]]'s old draft-model line which was speculative.  Viable drafts narrow to Gemma 3 270M IT (vocab 262144 = Gemma 4 E2B's 262144 — passes mlx-lm's `server.py:354` validator, but token id alignment is unverified across the gemma3_text → gemma4 family boundary; a 5-min tokenizer probe gates the variant) and self-speculation (Q4-E2B drafting bf16-E2B) as fallback.

Quant work is also dragon-rich: every `mlx-community/gemma-4-*-{4,8}bit` and the original `unsloth/gemma-4-*-MLX-{4,8}bit` quants produce garbage output because they quantize PLE (Per-Layer Embeddings) layers — Gemma 4's PLE uses ScaledLinear with output multipliers that amplify quant error.  PLE-safe quants are released in `FakeRocket543/gemma-4-e2b-it-MLX-{4bit,8bit,bf16}` and `unsloth/gemma-4-E2B-it-UD-MLX-4bit` (note: Unsloth's *non-UD* MLX-4bit is in the broken set).

**Touched pages:** [[burl-perf-phase3]] [[index]]

**Added:** [[burl-perf-phase3]] — full Phase-3 spec covering eight named variants (`q8-bf16-cont`, `q4-mlx-cont`, `q4-kvq8-cont`, `q6-mxfp-cont`, `spec-stream-bf16`, `spec-stream-q8`, `spec-stream-self`, `phase3-stack-best`), tradeoff matrix template (rows = variants, columns = wall / k1 / regret / mem / complexity), validation bar (≥4/5 K1 + regret Δ ±10% vs Phase-2's continuous baseline; tighter ±5% on Q4 to catch the quality cliff), spec-decode acceptance instrumentation plan (`was_drafted` per token, segmented by thought / tool-call / text), full test plan with hard time-boxes (tokenizer probe → quant smoke → quant benches → spec benches → stack), memory + complexity tradeoffs for the morning digest, and three open questions on mlx-lm's spec-decode internals.

**Updated:**
- [[index]]: added [[burl-perf-phase3]] entry with the dragon summary.

**Frontier shift:** Phase 3's compounded ceiling is *forced to a choice* by Dragon 1 — spec decode and continuous batching cannot stack in mlx-lm 0.31.2, so the headline `phase3-stack-best` row is necessarily a quant-only stack on top of Phase-2's continuous-batching win.  Spec decode is benched as an alternative path (single-stream + draft) and the two paths' compounded numbers will be reported side-by-side to scribe-team-lead.

**Why now:** Research-mode pause is the right time to land the spec — the dragon list is the load-bearing finding (named variants + validation bar are easy without GPU; the dragons require web search + mlx-lm source audit).  The ledger row format and validation gate are settled before any bench so the later wall-time write-up doesn't have to argue with the framing.

---

## [2026-04-27 | 96ebf0b | burl-perf-phase3 — Q4 PLE-safe ships, spec-decode dies on tokenizer probe]

Scribe-C's Phase-3 execution under exclusive GPU.  Headline: **Q4 PLE-safe (`FakeRockert543/gemma-4-e2b-it-MLX-4bit`) is the production pick** — drop-in `--model-repo` swap, no other code changes, 4/5 paired play match vs bf16 at temp=0 (single divergence at gi=0 marginal-decision slot bf16 itself flips across runs), 1.3–2.3× paired wall delta (1.29× on cleaner pair, 2.34× on noisier pair), peak mem 8.93 GB vs 10.80 GB bf16 (−17%).  `phase3-stack-best` row: **28.3 s wall** vs paired baseline 36.4 s, decode 87.7 tok/s.

**Speculative-decoding lever shelved before any GPU bench.**  Tokenizer compat probe (5 plain-text + special-token Burl prompts) showed Gemma 3 270M IT (the only viable smaller draft on the same vocab 262144) collapses Gemma 4's special tokens (`<|tool_call>`, `<|channel>`, `<channel|>`, `<tool_call|>`) into byte-fallback subword sequences.  Burl's outputs are dominated by these tokens (every assistant turn opens with `<|channel>thought` and closes with `<|tool_call>`), so a draft model whose tokenizer can't emit them as single tokens hits acceptance rate ≈ 0 on the highest-acceptance regions — exactly the regions spec decode would *most* want to win.  Combined with mlx-lm 0.31.2's spec-decode-not-supported-on-batched constraint (would surrender Phase-2's parallelism to use), the lever is closed for this harness shape.

Q8 PLE-safe ran *faster* than Q4 in raw decode tok/s (90.8 vs 62.2) but **lost on quality** (3/5 paired play match) and on memory (9.83 GB vs 9.17 GB).  Worse pick than Q4 on both axes — the M5 Max's memory-bandwidth-bound regime favors the smaller-weights variant despite same compute.

**Touched pages:** [[burl-perf-phase3]] [[perf-on-the-table]] [[index]]

**Updated:**
- [[burl-perf-phase3]] flipped `status: spec` → `status: active`, added a tradeoff matrix with real numbers, validation-against-bar table, paired-comparison play-match audit, three execution-time dragon notes (Gemma 3 tokenizer probe, HF username typo `FakeRockert543` not `FakeRocket543`, gi=0 marginal-decision noise widening the K1 gate), bumped `last_updated` to 96ebf0b.
- [[perf-on-the-table]] lever 4 (speculative decoding) marked closed with the three-way kill writeup; lever 6 (quantization) marked confirmed at 1.3–2.3× wall + 25% memory cut, citing `phase3-stack-best` numbers.
- [[index]] hook on [[burl-perf-phase3]] reflects the result.

**Frontier shift:** The compounded perf-table stack is now: Phase-1 turn-aware tokens × Phase-2 continuous batching × Phase-3 Q4 PLE-safe.  Speculative decoding is shelved permanently for this harness shape; the parallelism win and the spec-decode win are mutually exclusive in mlx-lm 0.31.2, and continuous-batching wins on Burl's workload (heterogeneous turn-counts make the straggler-tail savings substantial).  Phase-4 full-560 will pin the absolute compounded multiplier; the 5-row results are *suggestive directional evidence*.

**Why now:** Headline + writeup land in the same session per the wiki "update is a side effect" rule.  The bench rows are durably in `burl/eval/results/perf_ledger.csv`; the per-run JSON detail captures step-stats for downstream analysis; the wiki frontier reflects the current truth.

---

## [2026-04-27 | unstaged | burl-perf-phase3 — Unsloth UD cross-check + PLE landmine doc]

Scribe-C's Phase-3 follow-up under continued exclusive GPU.  Team-lead's "GO" message arrived after the first headline shipped, with two explicit asks: (1) cross-check `unsloth/gemma-4-E2B-it-UD-MLX-4bit` (UD variant ONLY, the non-UD is in the broken-PLE set) head-to-head against the FakeRockert Q4, (2) document the PLE-quant landmine on [[gemma-4-e2b]] with the broken set + safe set.

**Cross-check headline:** Unsloth UD-MLX-4bit is the new production pick.  Identical plays to FakeRockert Q4 in head-to-head paired runs at temp=0 (5/5 same play, 5/5 same delta), 34% smaller peak memory (5.08–6.24 GB vs FakeRockert's 9.17 GB on the same workload), 41% smaller disk (4.2 vs 7.1 GB).  Three Unsloth UD stacked-with-continuous-batching runs landed at peak **5.08 / 6.07 / 6.24 GB** — a **45–56% memory cut** vs bf16's 11.6 GB.  Wall is in the bench's noise floor (paired baselines themselves swing 36 → 80 s on identical config) — wall is suggestive, memory is load-bearing.

**Cohort-size unlock:** at peak 5.08 GB, the M5 Max's 16 GB practical ceiling (3× nominal-peak headroom against chunked-prefill + heterogeneous-cache merge bursts) admits cohort=10 vs current cohort=5 at bf16.  This is the harvest-throughput multiplier the wiki's [[perf-on-the-table]] calibration calculus has been waiting for.  The 5-row subset is too small to exercise it directly; Phase 4 full-560 will validate.

**Defensive `mlx_vlm` audit:** searched `mlx_vlm/*.py` for `speculat*` and `draft_model` references — **no matches**.  Spec decode is dead-on-arrival on Apple Silicon for batched workloads regardless of whether you reach for `mlx_lm.batch_generate` or `mlx_vlm`.  Confirms the Phase-3 dragon-1 finding through a second source.

**Touched pages:** [[burl-perf-phase3]] [[perf-on-the-table]] [[gemma-4-e2b]] [[index]]

**Updated:**
- [[burl-perf-phase3]] tradeoff matrix gained 3 Unsloth UD rows (q4-unsloth-ud-cont, phase3-stack-best v2, v3); ledger snapshot expanded to 11 rows; head-to-head Q4-source comparison added (5/5 identical plays); cohort-size headroom analysis added; defensive audits section added (`mlx_vlm` spec-decode + tokenizer probe per-prompt table); top-of-page summary rewritten to call Unsloth UD as production pick.
- [[gemma-4-e2b]] gained an "MLX quant landscape — PLE landmine + the safe set" section with both the broken set table and the PLE-safe set table (disk + peak GB + paired play match + recommendation).  Plus a Burl bench-rows snippet citing the relevant phase-3 ledger entries.  Bumped `last_updated` to ec46190.
- [[perf-on-the-table]] lever 6 rewritten with Unsloth UD as production pick + the −56% memory finding + cohort=10 unlock.
- [[index]]: hook on phase-3 reflects the new headline + memory cut.

**Frontier shift:** Production Burl inference path is now **`unsloth/gemma-4-E2B-it-UD-MLX-4bit` + Phase-2 continuous batching**.  bf16 stays as the belt-and-suspenders default; Q4 ships when memory or cohort-size is the binding constraint.  The wiki's [[perf-on-the-table]] compounded-stack calculus picks up Phase-3's memory-ceiling unlock as a separate axis from raw wall reduction.

**Why now:** Same-session wiki update per the "update is a side effect" rule.  The Unsloth UD cross-check was an explicit ask in the GO message and produces a strictly better production pick than the first-pass FakeRockert headline.  Documenting the PLE landmine on [[gemma-4-e2b]] is doctrinally important — every future scribe touching Gemma 4 quantization will hit the broken-set repos by default if the wiki doesn't name the safe set.

---

## [2026-05-03 | local | w42 book validation v1 wave 2 probes]

**Touched pages:** [[w42]] [[w42-book-claim-synthesis-and-ai-directions]] [[w42-book-validation-campaign]] [[w42-bookval-v1-wave2-reentry-v2]] [[w42-bookval-v1-wave2-low-trump-trap]] [[w42-bookval-v1-wave2-pounce-window-bid30]] [[w42-bookval-v1-wave2-void-creation]] [[w42-bookval-v1-wave2-void-creation-follow]] [[w42-bookval-v1-wave2-ch02-multistep]] [[w42-bookval-v1-wave2-ch10-action-level]] [[w42-bookval-v1-wave2-pounce-high-bid]] [[winning42-ch02-bidding]] [[winning42-ch03-bidder-play]] [[winning42-ch04-partner-support]] [[winning42-ch05-setter-defense]] [[winning42-ch10-tournament-scoring]] [[winning42-ch12-advanced-bidding-playing]] [[index]] [[log]]
**Added:** 7 wave-2 probe pages plus pounce-high-bid. Wave 2.A.2 oracle-greedy snapshot mining produced 1822 snapshots across 5 corpora; Wave 2.B.2 produced 259618 action rows from a 50-seed bid-aware MPS sweep.
**Updated:** [[w42-book-claim-synthesis-and-ai-directions]] absorbs all wave-2 probe verdicts, the position-dependent reversal, the p_make/EV split, the threshold-q insight, and the demotion methodology lesson. Six chapter pages (ch02, ch03, ch04, ch05, ch10, ch12) record the wave-2 findings on their respective claims. `w42/statistics_claims_ledger/claims.csv` and `w42/phase4_claim_completion_board/completion_board.csv` move ch02-bid-only-enough through context-limited to **supported** and ch12-setter-pounce-high-bid-off from underpowered through context-limited to **contradicted**. `w42/book_validation_v1/AGENTS.md` adds a promotion-guard rule: aggregate proxies do not qualify for ledger promotion.
**Retired:** none.
**Questions opened:** does the p_make/EV objective split apply systematically across all context-limited rows (Wave 3.0 in flight); how to mine 84-eligible snapshots when the legacy corpus is bid=30 and bid-aware atlas does not enforce 4+ doubles (Wave 2.F deferred); should the ledger schema carry per-utility statuses going forward (Wave 3.0 will recommend).

**Frontier shift:**
- ch02-bid-only-enough is the campaign's first non-trivial promotion to `supported`. All 5 adjacent step pairs on n=8000-10000 paired same-hand decisions show monotone overbid penalty, Cohen d 0.16 to 0.47, all 85 of 85 slice cells in book direction, transitive cumulative additive within 0.81%. The audit overclaim risk for this row is resolved at the same-hand bid-margin scope.
- ch05 void-creation splits along position: lead-to-self-void is **contradicted** (EV -2.63 CI [-3.42, -1.84] on n=276), follow-position-discard is **context-limited** in book direction (EV +0.77 CI [+0.12, +1.42] on n=500). The book canonical scenario survives in its actual described shape; the adjacent leading scenario does not. This is the strongest case study for scope precision in book validation.
- ch12-setter-pounce-high-bid-off was promoted to context-limited based on Wave 2.B.2 aggregate Q-delta, then DEMOTED to **contradicted** when Wave 2.E.2 ran the snapshot-level paired contrast on n=1140 high-bid pounce-eligible positions. EV delta -10.42 CI [-11.25, -9.59] across all 4 high bids. The aggregate proxy and the paired action-contrast are fundamentally different objects. New AGENTS.md rule: aggregate proxies do not qualify for promotion.
- ch10-special-bid-mark-multiplier evidence base widened from deterministic transform to action-level demonstration: 71 percent of decisions at bid=42 have a different mark_ev top-1 action than at bid=30. The strategic effect operates through threshold_q recomputation; bid=84 plateaus at bid=42 because both share threshold_q=42. The mm scalar is a positive affine transform that cannot change argmax.
- The campaign's emergent thread is the p_make / EV objective lens split: the book may encode p_make-optimized advice at the contract threshold, with EV-optimal play differing in some sharp-threshold positions. Wave 3.0 (in flight) will formalize this as a per-utility re-classification of all closed probes.
- Status counts after wave 2.E.2: supported 24, context-limited 14, underpowered 19, not-yet-tested 4, contradicted 3.

---

## [2026-05-03 | local | w42 book validation v1 wave 3.0 utility-lens reconciliation]

**Touched pages:** [[w42-book-claim-synthesis-and-ai-directions]] [[w42-book-validation-campaign]] [[w42-bookval-v2-utility-lens-synthesis]] [[log]]
**Added:** Wave 3.0 (`t42-f2ur`) re-processed all 7 closed Wave 2 probes through 5 utility lenses (EV, p_make, mark_ev, CVaR_10, robust_q25). Outputs: `w42/book_validation_v1/wave3/t42-f2ur_utility_lens_synthesis/` with per-probe verdicts, per-claim pivot, proposed schema JSON, reproducibility script, long-form synthesis. Wiki page `w42-bookval-v2-utility-lens-synthesis` records the per-utility verdict matrix.
**Updated:** [[w42-book-claim-synthesis-and-ai-directions]] absorbs the reconciliation — narrows the broad p_make/EV thread to its actual scope (1 of 7 claims, ch05-void-creation-follow), supersedes Wave 2.E.2's "p_make split" framing for high-bid pounce (it's contradicted under all 4 utilities), and records ADOPT-DEFERRED on the per-utility ledger schema. The earlier Wave 2.E synthesis text is softened with a forward-pointer to the Wave 3.0 reconciliation. SESSION_HANDOFF.md updated to reflect closed status, narrowed thread, and revised Wave 4 design direction. AGENTS.md amended with a utility-coverage requirement: every future paired-contrast probe must record all 5 utilities at probe time so the schema can be populated when adopted.
**Retired:** the campaign-wide formulation that "the book may be implicitly p_make-optimized at the contract threshold" — replaced with the narrower "ch05-void-creation-follow is the sole claim where EV-head and p_make-head training signals diverge."
**Questions opened:** does Burl's actual ch05-void-creation-follow behavior match a pure-EV oracle (tests whether single-head is sufficient at this one claim); when do we have 3-5 new probes with full utility coverage to revisit schema adoption.

**Frontier shift:**
- The campaign's **strongest emergent theoretical thread is reduced from "many" to "one."** Wave 3.0 is a textbook case of a meta-analysis correcting a hypothesis projected from a small number of probes. Wave 1.4's 59% p_make/EV agreement is an action-ranking-level disagreement that does NOT propagate to strategic-claim-level verdicts in the closed probe set.
- Multi-objective head architecture (EV head + p_make head + CVaR head) is **worth carrying forward as future work but not yet justified by validated evidence**. The single concrete testable prediction is ch05-void-creation-follow.
- ch12-setter-pounce-high-bid is **unanimously contradicted** under all 4 available utilities (EV -10.42, p_make -0.047, mark_ev -0.047, CVaR_10 +4.40). The earliest "p_make split" framing was an artifact of EV-only reporting in Wave 2.E.2.
- Schema decision **ADOPT-DEFERRED** — defer per-utility status columns until future probes record all 5 utilities by default. AGENTS.md utility-coverage amendment makes this happen automatically.
- Status counts unchanged (Wave 3.0 is read-only meta-analysis): supported 24, context-limited 14, underpowered 19, not-yet-tested 4, contradicted 3.

---

## [2026-05-03 | local | w42 book validation v1 wave 4.0 utility-argmax divergence]

**Touched pages:** [[w42-bookval-v3-utility-argmax-divergence]] [[w42-bookval-v2-utility-lens-synthesis]] [[index]] [[log]]
**Added:** Wave 4.0 (`t42-hmjr`) measures utility-argmax divergence at the policy-action level on the Wave 2 ch05-void-creation-follow corpus (n=500, bid=30, all-setter-to-act). For every snapshot, argmax is computed over ALL legal actions under EV / p_make / mark_ev / CVaR_10 / robust_q25. Outputs: `w42/book_validation_v1/wave4/t42-hmjr_utility_argmax_divergence/` with `per_snapshot_argmax.csv`, `disagreement_matrix.csv` (5×5 with bootstrap CIs), `void_subset_confusion.csv`, `summary.json`, `manifest.json`, `analyze.py`. Wiki page `w42-bookval-v3-utility-argmax-divergence` records the verdict.
**Verdict:** **DISAGREE ≥ 5%** — EV vs p_make argmax disagreement is **41.2% (CI [36.8%, 45.6%])**, an order of magnitude above the 5% gate. Recommend scoping rung-2 (utility-tunable searcher) as the next build. p_make = mark_ev exactly (0/500 disagreement) — empirical confirmation of the bid=30 mm=1 affine identity at the argmax level.
**Frontier shift:**
- Wave 3.0's EV vs p_make split is **NOT** purely a contrast-magnitude artefact; the two utilities pick different actions on ~41% of the corpus. The architecture-decision gate trips clearly.
- A subtle inversion of the Wave 3.0 framing emerged: p_make picks the void slot (38.6%) MORE often than EV does (29.4%). EV more often picks a third action that is neither void nor preserve (37.6%). The canonical "EV→void, p_make→preserve" pattern accounts for only 5.8% (29/500) of snapshots — meaningful, but only ~14% of the total disagreement. Rung-2 design framing should be "EV/p_make systematically pick different slots" rather than "EV likes void, p_make likes preserve."
- This wave is read-only on the ledger (architecture-decision measurement, no claim row moves).
- Status counts unchanged.

---

## [2026-05-03 | local | w42 lens v1 head-to-head — ev wins decisively]

**Touched pages:** [[w42-lens-v1-utility-head-to-head]] [[w42-book-claim-synthesis-and-ai-directions]] [[w42-book-validation-campaign]] [[index]] [[log]]
**Added:** Lens v1 (`t42-4ouu`) — 1-step Q-greedy player wrapped by utility, parallel-hand simulator, round-robin {ev, p_make, cvar_10, robust_q25} × 6 pairings × 1000 hands paired-seed in 7 minutes wall on M5 Max (parallel-hand K=500, N=10 per Q-query, fp32). Outputs: `w42/lens_v1/` with `lens.py`, `parallel_match.py`, `round_robin.py`, `fp_sanity.py`, `analyze.py`, `results/round_robin_n10.csv`, `results/per_hand_margins.csv`, `results/sample_sweep.csv`, `results/fp_sanity.csv`, `results/mark_ev_pmake_sanity.csv`, `manifest.json`, `summary.json`. Wiki page `w42-lens-v1-utility-head-to-head`.
**Verdict:** **EV WINS.** Total ordering ev > robust_q25 ≳ cvar_10 > p_make, all 6 CIs exclude zero, ev beats p_make by +5.42 pts/hand ([+4.03, +6.81]), 59.5% A win rate, 99.5% decisive. Sample-sweep at N ∈ {10, 50, 100} confirms direction is robust to N. fp16 sanity passed (≥99% argmax match all 5 utilities) but round-robin ran fp32 (MPS doesn't autocast).
**Frontier shift:**
- Wave 4.0's "EV is the outlier preferring third-option discards" framing is **inverted** by Lens v1: those third-option picks are point-winning, not noise. Wave 4.0 measured *who picks differently*; Lens v1 measured *who wins*. The answers point in opposite directions on the void-creation slice — the book aligns with the worst-scoring utility (p_make).
- This kills the "build a multi-objective head because the utilities differ" thread as a research agenda. A single fixed-utility EV head is the strongest of the four tested at 1-step lookahead on this corpus. Multi-objective architecture only re-emerges if utility selection is *state-conditioned* (filed: t42-nwuu Lens v2).
- **Production-code follow-up:** `forge.eq.generate.actions.select_actions` is essentially Lens(p_make) — it picks p_make-argmax with EV as tie-break. The current production E[Q] action selector is the WORST of the four utilities tested. Switching to ev-argmax is a one-line change predicted to lift the existing E[Q]-N=100 vs Zeb-Large win rate (currently 55.7% per `forge/zeb/OVERVIEW.md`). Filed as a separate bead.
- The Zeb-era N=10 ≈ N=100 finding (from `forge/zeb/OVERVIEW.md` lines 622-632) empirically holds for Lens-vs-Lens matchups too. N=10 is the right operating point for utility-comparison work.
- Promotion guard respected: no central ledger row moved.

---

## [2026-05-03 | local | w42 lens v1 disaster utility + methodology insight]

**Touched pages:** [[w42-lens-v1-utility-head-to-head]] [[w42-book-claim-synthesis-and-ai-directions]] [[w42-book-validation-campaign]] [[log]]
**Added:** `disaster` utility in `w42/lens_v1/lens.py` — clipped EV that floors all sub-threshold Q samples to −42 then takes expectation under PDF (matches EV above threshold, max-loss-equivalent below). Head-to-head 1000 paired-seed hands, N=10, fp32: disaster vs ev = −1.55 (CI [−3.07, +0.05] grazes zero); disaster vs p_make = +2.74 (CI excludes zero); disaster vs robust_q25 = +0.32 (tied). Implied ordering: ev ≳ disaster ≳ robust_q25 ≳ cvar_10 > p_make. Artifacts: `w42/lens_v1/results/disaster_head_to_head.csv`, `w42/lens_v1/run_disaster.py`. Sanity test on synthetic PDF passes.
**Updated:** [[w42-book-claim-synthesis-and-ai-directions]] gains a "## Methodology insight — the single-decision blind spot" section. The deepest finding of this campaign is structural, not from any single probe: **most book claims are multi-step plans, but most probes are single-decision contrasts.** Single-decision EV can be the locally-best move yet still lose to a planner that sets up future tricks (the book's bread and butter). This reframes Lens v1's "EV wins" result — EV won the *individual moves* contest; the book was never in that contest because the book plays plans. Wave 4.0's 41% argmax disagreement may be "EV picks locally-best; book picks setup move" rather than "EV picks weird things." [[w42-book-validation-campaign]] gets the same insight in summary form + a Wave 5 frontier note.
**Retired:** the implicit assumption that single-decision contrasts are the right test granularity for all book claims. From Wave 5 onward, strategy-shaped claims (multi-trick plans) need planning-aware probes; single-decision probes only for the genuinely single-decision ones.
**Questions opened:** which of the 19 underpowered + 14 context-limited claims are actually multi-step plans we tested at the wrong granularity? What's the right Wave 5 first probe (book-strategy player on 84-throwaway, or general-purpose Lookahead-Lens at K=2)?

**Frontier shift:**
- **No fixed pointwise utility distinguishably beats EV at one-step lookahead.** Disaster confirmed this. EV is by construction the maximum-information summary of the per-action outcome distribution; any other pointwise utility either throws information away (hard cliff, p_make) or imposes a fixed reward shape that EV can already represent (soft cliff = EV minus a bias term, same argmax). To beat EV you need information EV doesn't have — which means planning, not a different summary statistic.
- **The campaign has been operating at the wrong abstraction level for ~80% of the book's claims.** That's not a bug; single-decision probes were the right starting point because they're cheap and they catch local errors. But the bulk of the book's wisdom lives at the plan level. Wave 5+ should be planning-aware for the multi-step claims.
- **Three planning architectures named:** MCTS over forge (heavy, generic), Lookahead-Lens (cheap, generic), book-strategy player (cheap, claim-specific). For the book validation use case, book-strategy player is most direct; for broader model-design questions, Lookahead-Lens is the cheap general-purpose tool.
- **Wave 2.F (84-throwaway, t42-wikw) reactivated** with a sharper motivation: it's the campaign's first concrete multi-step strategy to encode and test. The methodology insight retroactively justifies the design that had been deferred for lack of motivation.

---

## [2026-05-03 | local | book-strategy-player architecture designed (wiki-first)]

**Touched pages:** [[book-strategy-player]] [[zeb]] [[gus]] [[burl]] [[w42-book-claim-synthesis-and-ai-directions]] [[index]] [[log]]
**Added:** new entity page [[book-strategy-player]] capturing the multi-step strategy framework designed in conversation 2026-05-03. Page covers: Strategy protocol (4 lifecycle methods + optional opponent-observation hook), namespaced PlanState with publishable facts, the 5-phase player loop (retire → recognize → arbitrate → apply delta → bail or play), the 5 composition modes (state-conditioned selection, strategy chaining, hierarchical sub-libraries, opponent-aware counter-strategies, cross-hand match memory), the DecisionRecord format, the recording → training pipeline (Models A/B/C), and the phased build plan. Crucially: the book's chapter structure IS exactly mode 1 + mode 3 — chapters partition state space, sub-strategies live within. A faithful book-encoded player is `BookStrategyPlayer(strategies=[Chapter3_BidderPlay(), Chapter5_SetterDefense(), ...], fallback=Lens(ev))`.
**Updated:** Forward-pointer notes added to [[zeb]] (training-data generator + Model C target candidate), [[gus]] (input encoder for Model A — what Gus was originally designed for), and [[burl]] (Model A strategy selector candidate — small structured action space + narrative reasoning is exactly Burl's shape; the use case Burl was built for and we just hadn't found it). [[w42-book-claim-synthesis-and-ai-directions]] gains a "## The architectural payoff" subsection inside the methodology insight section. [[index]] gets the new entity entry.
**Retired:** none.
**Questions opened:** which 5-10 strategies to encode first; whether the framework's training data is sufficient at ~50K labeled decisions or needs an order of magnitude more; which Model A backbone wins (Burl-as-LLM vs small NN); whether the strategy-discovery loop (cluster fallback-invoked decisions) actually surfaces new candidate strategies in practice.

**Frontier shift:**
- The book-strategy framework is **not just a measurement instrument** — it is **also a structured-action-space training data factory**. Recording is a one-line addition to the player loop and unlocks Model A (strategy selector), Model B (plan-success predictor), and Model C (end-to-end policy distillation) with no extra simulation cost.
- **Three parked-or-experimental models are simultaneously rescued by this architecture:** Burl (LLM strategy selector — finally a use case where small action space + narrative reasoning is the natural fit), Gus (input encoder — what it was designed for), Zeb (training-data generator + Model C target). Coherent re-integration that makes all three load-bearing again rather than parked.
- This is the cleanest path past the EV ceiling that the campaign has identified. Other paths are dead (multi-utility heads, soft-cliff utilities) or impractical (generic MCTS, Lookahead-Lens at K=2-3 with the 4-player branching multiplier).
- Wiki-first per project doctrine — bead filing is next, scoped as Phase 1 (framework + 1-3 starter strategies + recording + Lens(ev) head-to-head harness).

---

## [2026-05-03 | local | wiki curation pilot — hubs, trails, and W42 routing]

Pilot curation pass for the steady-state wiki. The goal is not to delete leaf
evidence, but to make the wiki usable without loading the full catalog into
context. The pass adds a frontier-hub / trail / leaf-page navigation role and
uses W42 as the first pilot cluster.

**Touched pages:** [[AGENTS]] [[index]] [[w42]] [[wiki-entrypoints]] [[w42-book-validation]] [[book-strategy-player]] [[w42-lens-v1-utility-head-to-head]] [[w42-bookval-v1-wave1-mark-utility-transform]] [[w42-bookval-v1-wave2-low-trump-trap]] [[w42-bookval-v1-wave2-pounce-high-bid]] [[w42-claim-analysis-synthesis-report]] [[log]]

**Added:**
- [[wiki-entrypoints]] — lightweight route map for agents: frontier hubs, large
  leaf clusters, and `rg` query shortcuts.
- [[w42-book-validation]] — curated path through the W42 / Winning 42 book
  harvest, chapter pages, claim-validation ladder, phase sweep, evidence
  surfaces, and current validation campaign.

**Updated:**
- [[AGENTS]] now names frontier hubs, trails, and leaf pages as explicit
  navigation roles and makes [[index]] a catalog fallback rather than mandatory
  first context for every query.
- [[index]] gained a compact "Start here" section and trail entries for the two
  new route pages.
- [[w42]] was slimmed into a frontier hub; long phase-by-phase evidence moved
  behind [[w42-book-validation]] and existing leaf pages, including the later
  Wave 3/4, Lens v1, and [[book-strategy-player]] planning-aware frontier. The
  refreshed route includes the book-strategy-player algebraic spec as the build
  contract for Phase 1.
- Four W42 link-hygiene fixes landed while validating the trail: the
  mark-utility transform now points to [[w42-book-validation]], the phase-2
  synthesis now points to [[w42-phase2-seat-position-strategy-map]], and two
  Wave 2 pages point to [[w42-book-validation-campaign]] instead of placeholder
  overview/handoff pages.

**Frontier shift:** The wiki remains Karpathy-style and backlink-first, but
large clusters should now be approached through hubs and trails. W42 is the
pilot: the latest Wave 2-4, Lens v1, and [[book-strategy-player]] evidence stays
intact, while the entity page becomes orientation material rather than a
complete ledger.

**Questions opened:** none.

---

## [2026-05-04 | local | book-strategy-player algebra tightened]

Design refinement for [[book-strategy-player]] after reviewing `t42-zrf9` against
the wiki algebra.

**Touched pages:** [[book-strategy-player]] [[index]] [[log]]

**Updated:**
- [[book-strategy-player]] now makes arbitration order-independent even on equal
  priorities by requiring a canonical `strategy.name` tie-break.
- L4 now states the intended invariant directly: active plans are not
  re-recognized. One-shot-per-hand behavior is an explicit tombstone fact, not
  the framework default.
- L6 and the core operation now agree: bail falls back while preserving the
  active plan unless the strategy explicitly emits a retire delta or `plan_done`
  retires it.
- Hierarchical composition is finite and acyclic. A wrapped sub-player remains
  a valid Strategy, but construction should reject cycles rather than implying a
  recursive execution stack.
- Decision records now carry `strategy_path` and coverage buckets. Fallback-only
  decisions are explicitly the future strategy-discovery surface: uncovered,
  high-regret or high-tail-risk regions can later suggest candidate strategies.
- Context-aware strategies are recorded as a future composition pattern through
  published facts or hierarchical sub-libraries, not through cross-strategy
  reads of private plan state.

**Frontier shift:** The Phase 1 build contract is crisper. The immediate build
is still the algebra-preserving framework plus measurement instrument; uncovered
region mining, context wrappers, and richer nested libraries are recorded as
future exploration surfaces rather than detailed near-term plan.

**Questions opened:** none.

---

## [2026-05-04 | local | book-strategy-player commitment semantics refined]

Second design refinement for [[book-strategy-player]] before implementing `t42-zrf9`.
External review exposed where the previous algebra still conflated recognition,
commitment, active execution, local fallback proposals, and causal attribution.

**Touched pages:** [[book-strategy-player]] [[index]] [[log]]

**Updated:**
- [[book-strategy-player]] now splits fresh recognition from active-plan execution.
  Fresh strategies may propose `commit_recognition` deltas, but only the arbitration
  winner's recognition delta is committed to `active_plans`.
- The Strategy protocol now uses `recognizes` instead of `applies_to`; active plans are
  arbitration candidates because they are already committed, not because they newly
  recognize the current state.
- Shared `facts` are explicitly lawful `FactValue` wrappers. Scalar-looking phase,
  target, and context data belong in private plan state unless wrapped in a commutative
  monoid value with canonical conflict behavior.
- `fallback_action` is now a pure local counterfactual proposal, not an exact causal
  effect. Exact contribution requires paired-seed replay or value-model estimation.
- Hierarchical wrappers are weakened from a broad functor-equivalence claim to explicit
  wrapper semantics: expose parent priority, namespace by `strategy_path`, return `None`
  when no inner strategy applies unless configured as a terminal fallback, and reject
  cycles.
- L3, L5, L10, the core operation, and the Phase 1 build order now include duplicate-name
  rejection, non-NaN priorities, illegal-action handling, replay/version fingerprints,
  lossless game-state snapshots, pure fallback dry-runs, and framework-contract tests
  before W42 strategy logic.

**Frontier shift:** `t42-zrf9` remains the right bead, but implementation should start
with the framework contract and fake-strategy invariant tests before encoding the first
book tactic. The wiki contract supersedes older bead wording that used `applies_to`,
committed every fresh recognizer, or described the logged fallback proposal as exact
strategy contribution.

**Questions opened:** none.

---

## [2026-05-04 | local | book-strategy-player amended design organized]

The amended design for [[book-strategy-player]] was folded into the live wiki
contract instead of being appended as another review note.

**Touched pages:** [[book-strategy-player]] [[w42]] [[w42-book-validation]] [[index]] [[log]]

**Updated:**
- [[book-strategy-player]] now reads as the current Phase 1 build-ready contract:
  fresh recognition is separate from active-plan execution, only the arbitration
  winner commits a fresh plan, shared facts must be monoid-valued wrappers, and
  fallback recording must be pure.
- The page now distinguishes bail, retire, blocked, and disrupted states; records
  `fallback_action` as a local counterfactual proposal rather than exact causal
  attribution; and replaces optimistic coverage names with conservative
  pre-replay buckets such as `covered_diff_unattributed`.
- The `DecisionRecord` section now carries replay/version/fingerprint fields,
  lossless `game_state_snapshot` separate from model input tensor, RNG/forge
  seed fields, `strategy_path`, strategy-returned action, status, delta summary,
  and plan completion status.
- The implementation surface now includes Phase 1 property tests T1-T17 and a
  concrete module layout under `w42/book_strategy/`.
- [[w42]], [[w42-book-validation]], and [[index]] now route readers to the amended
  build-ready contract rather than the older "design pending" framing.

**Frontier shift:** The design is no longer just a conceptual route past the
single-decision blind spot. It is organized as the implementation contract for
`t42-zrf9`: framework laws and fake-strategy tests first, then fallback purity
and recording, then the first book tactic and head-to-head measurement.

**Questions opened:** none.

---

## [2026-05-04 | local | book-strategy-player algebra refactored]

The long amended [[book-strategy-player]] design was split into a compact core
algebra plus satellite pages for recording, implementation, and future extension
points.

**Touched pages:** [[book-strategy-player]] [[book-strategy-player-recording]] [[book-strategy-player-phase-1-build]] [[book-strategy-player-extension-points]] [[w42]] [[w42-book-validation]] [[index]] [[log]]

**Added:**
- [[book-strategy-player-recording]] now owns the Writer-side contract:
  pure fallback proposals, replay-heavy `DecisionRecord`, conservative coverage
  buckets, and the warning that local fallback divergence is not causal
  attribution.
- [[book-strategy-player-phase-1-build]] now owns the implementer checklist:
  fake-strategy law tests, pure `Lens("ev")` fallback adapter, recording,
  starter strategies, error policy, module layout, and head-to-head measurement.
- [[book-strategy-player-extension-points]] now parks hierarchy, observation,
  match memory, learned selectors, plan-success prediction, and Gus/Burl/Zeb
  roles outside the Phase 1 algebra.

**Updated:**
- [[book-strategy-player]] now centers the single implementer equation:
  `Env + GameState + PlanState -> Action + PlanState' + DecisionRecord`.
  It frames BookStrategyPlayer as a pure Reader/State/Writer player over a
  finite strategy library, per-hand plan state, lawful shared facts,
  deterministic arbitration, and replay-pure recording.
- The previous "nine algebras / ten laws" presentation is reduced to the
  load-bearing contracts implementers must preserve: empty-library fallback
  identity, unique strategy names, order independence, recognition/commit
  separation, active-plan continuation, finite-priority arbitration, namespace
  hermeticity, fact merge laws, bail/retire orthogonality, and recording purity.
- [[w42]], [[w42-book-validation]], and [[index]] now route readers to the split
  core/spec/checklist structure rather than treating one long page as the whole
  design.

**Frontier shift:** Phase 1 is now easier to implement because the main page is
the algebra and the satellite pages are supporting contracts. Future model and
hierarchy ideas remain preserved, but they no longer compete with the core
framework specification.

**Questions opened:** none.

## [2026-05-06 | local | Burl microscope prompt/tool recipe workbench]

[[burl-microscope]] lands as a lightweight human-in-the-loop workbench for Burl
prompt, tool, and tool-response experiments. It is intentionally smaller than
[[burl-lab]]: one harvested case, one editable recipe, one Gemma conversation,
and one JSONL trace.

**Touched pages:** [[burl]] [[burl-microscope]] [[index]] [[log]]

**Added:**
- [[burl-microscope]] — documents the recipe shape, Pi extension client, and
  first smoke result.

**Updated:**
- [[burl]] now routes lightweight prompt/tool experimentation to
  [[burl-microscope]] and keeps [[burl-lab]] for heavier event-sourced phase
  machinery.
- [[index]] adds [[burl-microscope]] to the Burl entity cluster.

**Frontier shift:** Prompt/tool iteration now has a tight interactive loop:
edit recipe files, reopen the same failed decision from [[burl-2000-harvest]],
step Gemma with native tool calls, and compare final play against the original
Burl/oracle references. First smoke on `global_idx=1` reproduced the original
Burl mistake under `baseline` (`25`) and flipped to oracle/consensus play `19`
under `legal-brief`.

**Questions opened:** none.

## [2026-05-07 | local | Burl microscope board-snapshot prompt correction]

The first post-commit microscope review read the user's live session logs and
corrected the initial `legal-brief` smoke claim.

**Touched pages:** [[burl]] [[burl-microscope]] [[index]] [[questions/open]] [[log]]

**Updated:**
- [[burl-microscope]] now treats the original `legal-brief → 19` smoke as
  reference-leakage-tainted because the prompt exposed `oracle/reference play: 19`.
- [[burl]] now routes the frontier result to the workflow and the strength of
  `board_snapshot()` as a first-read surface, not to a solved recipe.
- [[index]] updates the one-line hook accordingly.

**Frontier shift:** `board_snapshot()` is promoted as the clean default user-prompt
substrate. Baseline and `legal-brief` prompts were stripped down to
`board_snapshot()` output plus decide text / legal-candidate instructions. On the
same `global_idx=1` case, fair no-reference `snapshot-first` and `legal-brief`
runs both committed `25`; the case remains unsolved by prompt shape alone.

**Questions opened:**
- What additional prompt/tool-response framing lets Gemma choose `19` on this case
  without oracle/original-play leakage or human steering? Logged in [[questions/open]].

## [2026-05-07 | local | Burl microscope hand-hypothesis tool]

A live [[burl-microscope]] conversation asked Burl what was missing after
`board_snapshot`, `legal_plays`, `play_brief`, and `belief_trajectory`. Burl named a
"Hypothetical Hand Simulation" / "Opponent Hand Query" and proposed
`simulate_hand_impact`.

**Touched pages:** [[burl]] [[burl-lab]] [[burl-microscope]] [[index]] [[log]]

**Added:**
- `simulate_hand_impact(play_id=X, seat=..., holds=Y)` as a first-class ToolSpec.
  It returns one hidden-hand hypothesis's Gus plausibility plus baseline vs.
  conditional E[Q] shift.
- `snapshot-hypothesis` recipe: clean `board_snapshot()`-first prompt with
  `board_snapshot`, `legal_plays`, `play_brief`, `belief_trajectory`,
  `simulate_hand_impact`, and `commit_play` active.

**Updated:**
- [[burl-microscope]] documents the Burl-requested hypothesis tool and recipe.
- [[burl-lab]] records the registry expansion from seven to eight tools.
- [[burl]] notes that the requested tool is a query-shaped belief/simulation bridge,
  not another broad posterior dump.
- [[index]] updates the Burl microscope hook.

**Frontier shift:** The microscope can now test targeted questions of the form
"if seat S holds domino D, what happens to play P?" directly after a `play_brief`
catalyst line.

**Questions opened:** none.

## [2026-05-07 | local | Burl microscope expected-utility tool]

A follow-up [[burl-microscope]] conversation using `snapshot-hypothesis` asked Burl
what tool should exist after `simulate_hand_impact`. Burl named
`calculate_expected_utility`: a high-level EV synthesis that ranks candidate plays
instead of making the model manually integrate single-hypothesis probes.

**Touched pages:** [[burl]] [[burl-lab]] [[burl-microscope]] [[index]] [[log]]

**Added:**
- `calculate_expected_utility(plays=[...])` as a first-class ToolSpec. Omitting
  `plays` ranks the current legal plays. Output includes mean Q, p_make, sampled
  mean CI, distribution shape, and dominant information source.
- `snapshot-utility` recipe: clean `board_snapshot()`-first prompt with
  `legal_plays`, `calculate_expected_utility`, and the lower-level follow-up tools
  (`play_brief`, `simulate_hand_impact`, `belief_trajectory`) available.

**Updated:**
- [[burl-microscope]] documents the expected-utility tool and recipe.
- [[burl-lab]] records the registry expansion to nine tools.
- [[burl]] notes the sequence of Burl-requested tools from targeted hypothesis to
  integrated EV ranking.
- [[index]] updates the hooks for Burl Lab and Burl microscope.

**Frontier shift:** The live microscope can now test whether Gemma behaves better
when the EV integration step is made explicit as a tool, rather than reconstructed
from separate `play_brief` and `simulate_hand_impact` calls.

**Questions opened:** none.

## [2026-06-09 | local-session | Champion — unified belief-state player direction]

The session reframed the project's player work around one architecture: a
belief-state player that bids and plays full games to 7 marks. Pre-wiki
bidding work (`forge/bidding/` 2026-01, `gus/bidding/` 2026-04) was located
and promoted into the wiki for the first time. The auction was named the
dominant strength gap (auction ≫ belief-weighted worlds > score utility ≫
card-play polish), and the teaching half (champion vs. the W42 detector
battery, Burl narration) was identified as the same object read from the
other side.

**Touched pages:** [[champion]] [[gus]] [[index]] [[log]]

**Added:**
- [[champion]] — decision loop, asset map, pre-wiki bidding inventory,
  self-consistency fixed point, 8-rung build ladder, teaching half.

**Updated:**
- [[gus]] — role in the champion: belief head as the posterior engine,
  auction-conditioned and wired into oracle world sampling.
- [[index]] — champion added to Start here and Shared infrastructure.

**Frontier shift:** beads is retired (2026-06); the champion action ladder
lives in GitHub issues (milestone "Champion") on jasonyandell/mk5-main.
Historical beads remain readable in `.beads/issues.jsonl`. The wiki carries
information; GitHub issues carry action.

**Questions opened:** none.

## [2026-06-12 | a715af4 | Arena — full-game harness landed (champion rung 1)]

**What happened:** The [[champion]] ladder's first rung shipped: `arena/`
plays four seats through real auctions (docs/rules.md §4) and hands to 7
marks, with paired-seed team rotation. GitHub issue #20 closed. First
physics followed within the hour: under identical oracle play (lens:ev,
N=10), a static Roberson risk-budget bidder beats the always-bid-30
baseline 58.9% (113/192 games), mark margin +0.78/game, 95% CI
[+0.28, +1.26] — the auction-first marginal-value ranking got its first
confirmation at the cheapest possible rung. 192 full games run in ~150 s
on MPS.

**Touched pages:** [[arena]] [[champion]] [[index]] [[log]]

**Added:**
- [[arena]] — design (engine split, lockstep batching, oracle never sees
  the bid), shipped bidders/players, first physics, v0 limits.

**Updated:**
- [[champion]] — asset map: full-game arena → done; auction policy → v0
  (static risk-budget in `arena/bidders.py`); ladder rung 1 marked done.
- [[index]] — arena added to Shared infrastructure.

**Frontier shift:** every player in the stack is now comparable at the
level the game is actually played; "best player" is a measurable sentence.
Next rung: auction v0 (#21) — replace the static ceiling with gus/bidding
simulated mark swings; the static bidder is the baseline to beat.

**Questions opened:** none.

## [2026-06-12 | local-session | Champion rungs #21, #27 v1, #23 — bidder, marks-to-7, bid_value plumbing]

**What happened:** Three champion rungs advanced in one session, the first
working through epic [[champion]] (GitHub issue #29) directly. (1) **Auction
v0 (#21):** `champion/bidder.py` — `GusBidder` takes the cheapest
positive-utility legal bid over a `gus/bidding` simulated P(make) table,
declares the trump maximizing P(make) at the contract threshold, prefilters
hopeless hands, evaluates each hand once. Wired into the arena as
`gus[:N[,wp]]`. (2) **Marks-to-7 utility v1 (#27):** `champion/utility.py` —
`race_wp` is the score→WP lookup the issue asks for, built as Pascal's
recursion under a neutral one-mark-per-hand race model; `MarksToSeven`
scores a contract as Δ win-probability. The Pascal identity makes 1-mark
contracts flip sign at p=½ at every score, so conditioning bites exactly on
multi-mark bids (84 needs p>¾ ahead 6-0, p>¼ behind 0-6) — prudence and
desperation emerge rather than being authored. (3) **bid_value plumbing
(#23):** `forge/cli/generate_eq_continuous.py` now threads per-seed
`bid_values` into `generate_eq_games_gpu` and records them per `.pt`, with a
`--bid-value 30|42|84|seed` flag. Proven live: regenerating 8 seeds at
bid=42 vs bid=30 changes 18–24 of 28 decisions per game. Same session fixed
the `estimator.py` 84-threshold bug and the `cefb617` import breakage that
had left the continuous generator unrunnable, and de-skipped a dead
integration test (`forge.eq.generate_gpu` → `forge.eq.generate.pipeline`).

**Touched pages:** [[champion]] [[arena]] [[log]]

**Added:** `champion/` package (`utility.py`, `bidder.py`, tests).

**Updated:**
- [[champion]] — asset map: mark utility → v1 score-conditioned; auction
  policy → v0 two-tier (static + Gus-backed); landmine struck through as
  fixed. Ladder rungs #21, #27, #23 annotated done/v1.
- [[arena]] — Gus bidder section; `BidContext` now carries game score.

**Frontier shift:** the champion has a model-backed auction policy and a
score-aware utility for the first time; generated corpora can finally vary
the bid. Highest-leverage rung remaining is belief-weighted world sampling
(#25). Open: equilibrium-aware pass baseline for `MarksToSeven` (rung #26);
the play-risk hook for marks-to-7; the full 128-game `gus` vs `heuristic`
headline (match running at session end).

**Questions opened:** does `MarksToSeven`'s neutral race model (p=½/hand)
bias bidding vs a model that knows the bidder's own edge? Flagged for the
self-play loop to answer.

---

## [2026-06-12 | 40a32a7 | Champion rungs #22 + #27 v2: bid-strength net; play-risk measured the wrong lever]

A two-track push on the [[champion]] ladder: rung #22 (bid-strength net) landed
by a parallel agent while rung #27 v2 (marks-to-7 v2) was built in the main loop.

**Touched pages:** [[entities/champion]] [[entities/arena]]

**Rung #22 — bid-strength net.** The 2026-01 corpus generator
(`forge/cli/bidding_continuous.py`) was rewired off the retired 817k policy
model onto the Gus simulator (`simulate_all_gus_batch`, all 9 EVAL_DECLS incl
notrump, MPS/auto). A scaled Gus-backed corpus (604 rows) was distilled by
`champion/bid_net.py` into a hand → (9 decl × 13 bid) p_make MLP: **test MAE
0.053, ECE 0.007, 0.012 ms/call** — the sub-millisecond replacement for the
live Gus sim the `GusBidder` pays per hand.

**Rung #27 v2 — marks-to-7 v2.** Two pieces, both correct and unit-tested:
(1) an equilibrium-aware pass baseline on `MarksToSeven` (`pass_q_opp`/
`pass_make_rate`, default off = v1) — a behavioral diff shows it shifts 16.7%
of sampled bids, all toward fighting harder for the auction; (2) a
score-conditioned play-risk hook (`champion/play_risk.py
ScoreConditionedLensPlay` + the new risk-seeking `upside_10` lens + a
`marks`/`marks_to_win` channel on `PlayPolicy.choose`). The play-risk hook was
**measured and it loses**: `scorelens` vs `lens:ev`, identical bidders, 192
games — **72/192 (37.5%), −1.20 marks/game, 95% CI [−1.69, −0.70]**, make-rate
48.9% vs 60.2%.

**Frontier shift:** a direct, CI-excludes-zero confirmation of the marginal-value
ranking (auction ≫ belief ≫ score-utility ≫ **card-play polish**). Within a 42
hand, marks-optimal play ≈ maximize P(make), which is score-independent; the
risk-shaped lenses sacrifice contracts. Play-risk is the wrong lever — the
mechanism is correct, the measurement redirects effort to the auction and
belief. Highest-leverage rung remaining is still **#25 belief-weighted world
sampling**, now with a clean lower-risk plan (importance-weight the
marginalization, `compute_eq_pdf` already takes per-world weights).

**Questions opened:** does marks-optimal *play* (`lens:p_make`, score-blind)
beat the EV default `lens:ev`? Untested — the cheap next play-side experiment.
Does the pass baseline's win-rate edge survive full games (vs the behavioral
diff)? Needs an expensive paired run; deferred.

---

## [2026-06-12 | pending | Champion #25: belief-weighted world sampling — mechanism landed, measured null]

The highest-leverage architectural slot on the [[champion]] ladder, wired and
validated. `champion/play.py BeliefLensPlay` keeps the validity-guaranteed MRV
world sampler and the oracle E[Q] path untouched and changes only the
marginalization: it importance-weights the sampled worlds by the Gus belief
posterior (`champion/belief.py`) instead of averaging them uniformly. A world's
weight is softmax over worlds of Σ log P(seat | tile); `compute_eq_pdf` already
accepted per-world weights and `compute_eq_weighted_mean` was added for the mean.
The belief head's three classes (relative opponents P+1/+2/+3) align exactly with
the MRV sampler's three opponent rows from the same POV — no reindex.

**Touched pages:** [[entities/champion]] [[entities/arena]]

**Result (128 games, identical heuristic bidders):** `belieflens:ev` vs `lens:ev`
is a **null** — 58/128 (45.3%), −0.13 marks/game, 95% CI [−0.76, +0.48]; make-rate
54.9% vs 55.9%. The weights are genuinely active (effective sample size ~5–8 of
10, min ~2), so the mechanism works — but the play-evidence-only belief is too
weak to move play. Exactly the [[belief-bayes-ceiling]] prediction: top-1 belief
sits at the ~39% Bayes ceiling, barely above 33% chance.

**Frontier shift:** the belief→world-sampling slot — the single change the
champion design says will improve bidding, play, and defense together — is now
built, unit-tested (degrades to uniform exactly), and arena-validated. The win is
gated not on the wiring but on belief quality: **rung #24 (auction-conditioned
belief)** is now the clear unlock, and #26 (self-play) feeds it. A bug was caught
and fixed mid-run (the CLI player ran uniform-mode until `BeliefLensPlay` was made
to load the belief model by default — the ESS heartbeat surfaced it).

**Questions opened:** does a sharper belief (lower `tau`) or the
`arena_v3_consistency` adapter move the null, or is 39% top-1 a hard floor until
auction evidence enters the belief input (#24)? The latter is the bet.

---

## [2026-06-12 | pending | Champion #22 follow-up: bid-strength net wired into the policy]

The rung-#22 distilled net plugged back into the auction policy. `GusBidder`
gained an optional `pmake_fn` (behavior-preserving — default `None` is the exact
old simulated path), and `champion.NetPointsEvaluator` loads `champion/bid_net.pt`
to serve a `{decl: {threshold: P(make)}}` table in **0.68 ms/hand** (~1500× faster
than the ~1 s Gus simulation). CLI: `net[:wp[,pass<q>]]`.

**Touched pages:** [[entities/champion]] [[entities/arena]]

**Validation (128 games, seed 0 — directly comparable to the gus 84/128 run):**
`net:wp` vs `heuristic`, lens:ev both — **85/128 (66.4%), +1.29 marks/game, 95%
CI [+0.72, +1.84]**, make-rate 69.3% vs 54.1%. The distillation fully preserved
(slightly exceeded) the live Gus bidder's own +1.09 edge, and the net bidder is
*more* selective (42.8% offense share) and reaches `notrump`/`doubles-trump` the
8-decl sim bidder structurally cannot.

**Frontier shift:** the auction policy is now both strong AND fast. The Gus sim
bidder cost ~49 min for 128 games; the net bidder runs in arena-play time. Fast
full-game auction sweeps (e.g. measuring the #27 v2 pass baseline's win-rate
impact in full games) are now practical.

---

## [2026-06-13 | pending | Champion #28: teaching battery — first champion-vs-the-book receipts]

The pedagogy chain produces its first receipts. [[w42-champion-teaching-battery]]
runs the champion (GusBidder auction + lens:ev play) through the ch04/ch05 tactical
detectors on its OWN trajectories — 256 games, 7,168 decisions, 19,264 action rows,
1,484 labeled — and scores each claim by the paired same-decision contrast
(`w42/claim_analysis/harness.py`), with a half/seed key so contrasts never straddle
the two arena halves.

**Touched pages:** [[entities/champion]] (Teaching half) · new
[[experiments/w42-champion-teaching-battery]]

**Result — champion agrees with the book on 3 of 6 checkable claims:**
- setter pounce-count: **+4.9 pts** [CI +3.3,+6.7], 117 paired — supported-on-slice
- pounce-count before certainty: **+3.9 pts** [+2.2,+5.7], 87 paired — supported
- extra-count-to-set: **+10.0 pts** [+4.6,+15.8], 23 paired — supported
- reckless count to the bidder: **−7.7 pts** [−8.6,−6.8], 550 paired — contradicted (negative control)
- unsafe partner donation: **−9.2 pts** [−11.0,−7.7], 201 paired — contradicted (negative control)
- safe partner donation: +0.05 [−1.1,+1.2] — within-CI (a genuine draw)

The two "contradicted" are claims about BAD plays: the negative deltas confirm the
plays lose, and the champion's low obey rate (~0.32) shows it learned to avoid them —
exactly Roberson's "don't throw count to the bidder." `CHAMPION_SPECS` appended to
the registry (additive); central ledger untouched.

**Frontier shift:** the teaching half is no longer aspirational — the champion's play
can be graded against the book with paired-contrast receipts. Out of scope (honest):
84-endgames (champion rarely bids 84), multi-step ch03/ch10 claims (need
trajectory contrasts), paired-bid auction claims (one bid per auction), and a
production n_worlds=50 run to halve the CIs.

---

## [2026-06-13 | pending | Champion #27 v2 pass baseline — win-rate measured null]

The fast net bidder (rung #22) made the once-impractical experiment cheap: does
crediting the defensive cost of passing actually win games? `net:wp,pass0.4` vs
`net:wp` (identical lens:ev play), 128 games — **61/128 (47.7%), −0.07 marks/game,
95% CI [−0.62, +0.46]** (includes zero). The pass baseline does what it's designed
to — A takes more auctions (54.1% offense share) — but the extra marginal contracts
are made at a lower rate (65.6% vs 69.1%), so volume and quality cancel: q=0.4 sits
near the break-even point. The behavioral change is real and win-rate-neutral; the
*right* q, derived from self-play rather than a hand-set scalar, is rung #26.

---

## [2026-06-13 | pending | Champion #24 + #26 scaffolded + adversarially reviewed]

Resumed the [[champion]] epic to land the heavy-training frontier the last session
documented-but-didn't-build. The handoff's blocker — "bid tokens grow
`tokenize.py`'s vocab and break every adapter" — dissolved on reading the code: the
**auction is a side feature**, not tokens. `gus/model/auction.py
auction_feature_vector` (per-relative-seat bid/pass/winner + winning-bid level + a
declared-trump one-hot) → `BidsEncoder` → added to the pooled state_emb, mirroring
`VoidsEncoder` exactly (`StudentTransformerFullVoidsAuction`). No tokenizer change,
so the #25 belieflens and the gus bidder load and behave identically; `load_gus`
auto-detects via the `--auction` flag. Same "find the lower-risk seam" move as #25's
`compute_eq_weighted_mean`.

**#26 data bridge** (the reason #24 can mean anything): the belief corpus had no real
auction (seed deal + imposed bid), so `arena.cli --emit-snapshots` now dumps each
contracted hand's deal + real per-seat auction, and
`forge.cli.generate_eq_from_snapshots` runs the SAME oracle E[Q] generation on those
deals — with the **declarer leading the first trick** — stamping the auction onto each
`GameRecordGPU`. Proven end-to-end on MPS. Two-track build (model vs bridge) split by
file-conflict structure; a background agent owned the bridge.

**Adversarial review workflow** (5 dimensions → verify) confirmed 9 findings, dismissed
5. The keeper was CRITICAL: the bridge generated every deal with seat 0 leading while
the stamped bidder varied — a train/inference mismatch. Fixed (`from_deals` sets
`leader=bidder`). Also added the declared-trump to the feature (the head's own
"declared fours ⇒ holds fours" rationale was missing) and hardened the gus bidder
against an auction model. Follow-ups #30/#31 filed.

Trained measurement is **GPU-gated** — the box was busy with other training all
session — set up as a train-time A/B (auction vs voids control on the SAME
real-auction corpus) so the delta isolates the auction's contribution. Honest prior:
with the conservative `net:wp` bidder the live signal is mostly winner+suit (bid
magnitude near-degenerate, #31), so expect a small delta — one more honest
measurement in this project's tradition. Scaffold pushed to `origin/forge`
(d84e22e, b0b35d3, b4baec7); one-command training kickoff at
`scratch/champion-run/run_24_pipeline.sh`.

---

## [2026-06-13 | complete | Champion #24 auction-conditioned belief — MEASURED WIN]

The heavy-training frontier delivered its first measured win. Conditioning the [[gus]]
belief head on the completed auction (side feature, no tokenizer change) gives **+2.59pp
held-out belief accuracy** vs an identical voids-only control on the same real-auction
corpus — see [[w42-champion-auction-belief]]. Bulletproofed against the adversarial
review's two valid objections: it **generalizes** (3 independent corpora A/B/C: +2.42,
+2.21, +3.12pp; 11/11 seed deltas positive) and it's **information not capacity** (a
shuffled-auction control with the same BidsEncoder sits at voids level, −0.39pp, while the
real auction is +2.63pp). No leakage (one auction key → 22 distinct belief targets).

The better belief is **marks-neutral** under oracle play (auction belieflens vs lens:ev:
−0.29/game, CI [−0.92,+0.36], belief active at ESS≈4.8) — rung #25's lesson again. So the
thesis **auction ≫ belief ≫ utility ≫ play-polish** refines: #24 confirms the auction→belief
link is real and strong, while belief→marks stays weak when card play is already near-oracle.
#24's value is the belief quality itself — the substrate the self-play loop (#26) compounds.

Process: two-track build (model / data bridge) → pre-train adversarial review (fixed a
CRITICAL declarer-leads corpus bug) → 5-seed parallel measurement (10 trains, all cores) →
4-skeptic refutation workflow → multi-corpus + capacity matrix to answer the survivors. The
machine went from idle to ~10-core-saturated; the whole measurement landed in minutes.

## [2026-06-14 | pending | Champion design review promoted — Fable's recovered reasoning + 2 caveats]

**What happened:** The [[champion]] direction came from one 2026-06-09 design
session (Fable 5) that was compacted out of live context; only its conclusions
survived into [[champion]]. Mined the transcript (`0a708a4e`) and promoted the
five design turns verbatim to [[champion-design-review]], with a graded
predictions ledger (Fable's calls vs what the rungs measured) and the two
load-bearing caveats distillation had sheared off.

**Touched pages:** [[champion-design-review]] (new) · [[champion]] · [[index]] · [[log]]

**The two recovered caveats (each corrects a live over-claim):**
- **Information-blind arena** — both sides are PIMC, so the arena cannot reward
  belief/concealment value via play-marks. Reframes the #25 decisive null from
  "belief→play is dead" to "the harness can't see it here"; #24's belief value
  routes through bidding/defense (#26), shown by belief accuracy not arena marks.
- **Score-conditioning is auction-not-play** — #27's −1.20 negative tested play
  risk; Fable located mark-state value at the auction, which is unrun. (#31's
  dead bid-magnitude channel is a different thing.)

**Why:** distillation shears caveats, and the missing ones were quietly steering
parallel sessions toward "belief is dead / score-conditioning is the wrong lever"
when the real reading is "value is at the auction, and the play harness is blind
to it." Folded both back into [[champion]]'s ladder (#25, #27).

**Meta-pattern recorded:** every rung null/negative (#25, #27) is a *play-phase*
lever; the pattern is the marginal-value ranking confirming itself from the
bottom (`≫ card-play polish`), not the levers being worthless.

**Questions opened:** none (sharpens the auction-side frontier already in #26).

## [2026-06-14 | complete | Champion #26 self-play fixed point — converges to a calibratable over-bidder]

**What happened:** Ran [[champion-design-review|Fable's]] rung #6 to the end. Built the keystone
`champion/belief_bidder.py::BeliefBidder` (hypothetical-completed-auction + belief-weighted oracle
E[Q] → P(make) → score-conditioned util-max; 0.118 s/bid-turn) — the organ that closes the loop,
since the corpus = f(deal, decl, bids, bidder) and only a changing bidder iterates it. Two 4-round
self-play runs ([[w42-champion-selfplay-fixed-point]]).

**Result:** the loop reaches a **stable fixed point** (belief-KL 0.116 → ~0.08 plateau vs a measured
0.045 seed floor — genuine policy↔belief iteration). The fixed point is a **stable over-bidder**:
the belief bidder loses to `net:wp` by ~3.4 marks/game (A wins ~9/80) because the oracle's
double-dummy P(make) exceeds achievable PIMC play (strategy fusion, [[pimc]]). An optimism
correction (`pmake_scale=0.70`, the measured 0.58/0.83 gap) **halves the loss (~−2.2) and doubles
the wins (~20/80)** — confirming the diagnosis — but the PIMC-calibrated `net:wp` stays stronger.
Did NOT grind further scales (belief value is legibility, not marks).

**Measured-finding sidebars:** seed-noise floor of belief-KL ≈ 0.045 nats/slot (calibrates the
convergence threshold); ONNX export of the student is 40 KB with exact parity (enables the [[plunge]]
`onyx` player); 4-chunk arena process-parallelism netted only ~1.18× (MPS-dispatch-bound, not
idle-latency — real lever is batching the bidder across games, deferred).

**Also closed this session:** #30 (unified the gus adapter loaders), #31 (util-max bidder; bid-
magnitude structurally dead in 42 — measured null). New: `gus/eval/eval_belief_kl.py` (belief-KL
convergence metric), `train_v2_voids --out-belief`, deterministic bridge seed.

**Questions opened:** does a PIMC-calibrated (not double-dummy) value backing the belief bidder reach
parity with `net:wp`? — the principled next lever, left for a future rung.

## [2026-06-14 | local | Jud — the unified belief-conditioned core: direction + vocabulary]

**Touched pages:** [[jud]] [[champion]] [[index]]
**Added:** [[jud]] — names the unified belief-conditioned core the [[champion]] points at: one organ
that bids and plays as the *same act* by conditioning search on a learned belief, trained by self-play
over whole games. Fixes the precise vocabulary the project had been conflating — **solve** (exact
perfect-information 42, exhaustive backward induction per deal, `forge/oracle/solve.py`), **oracle**
(its ≈97% distillation; both are perfect-information values and share the brick wall — they cannot take
uncertainty as input), **eq** (the lift past the wall → a *distribution* per action, the honest object,
[[expected-q-value]]), **the blob** (eq's melted per-action distribution), **belief** (a learned
conditioned weighting over worlds, today only a post-hoc reweight, marks-neutral in play at #25 because
the [[arena]] is information-blind), **utility** (the collapse to a scalar; EV settled at
[[w42-lens-v1-utility-head-to-head]]). Core idea: belief belongs *inside* the search, not as a reweight
after it; the same operation at every depth makes bidding and play one act; signaling and
self-consistency follow from belief-in-the-rollout trained on whole games ([[champion-design-review]]).
The solve/oracle is bootstrap and referee, not the thing copied — jud's value target is realized
whole-game (belief-state) outcomes, not perfect-information Q ([[pimc]] strategy fusion). First picture:
a scratch sketch (`scratch/jud_demo/`, uncommitted) un-melts an eq blob by belief weighting (world
ESS 128 → 10.5, a contract's p_make 0.20 → 0.61) — the #25 belief value seen directly in the
distribution rather than through the information-blind arena.
**Updated:** [[champion]] (self-consistency section links the unified-core framing to [[jud]]);
[[index]] (jud added to the entities catalog).
**Retired:** none.
**Questions opened:** how is the value trained belief-native (on realized whole-game outcomes) rather
than distilled from perfect-information Q; what is the minimal first loop that makes a convention appear.
Status: a direction and a vocabulary, captured 2026-06-14 — not built; engineering deferred.

## [2026-06-14 | local | Belief-conditioned self-play — Fable's training approach, rediscovered (clear vs not)]

**Touched pages:** [[belief-conditioned-self-play]] [[jud]] [[index]]
**Added:** [[belief-conditioned-self-play]] — records the training approach behind [[jud]], separating
what Fable specified (sourced, clear) from this session's extension and the open gaps. **Clear (Fable,
verbatim [[champion-design-review]]):** the spine (posterior → belief-sampled worlds → solve/oracle
value → marks-to-7), the [[arena]] as measuring stick, and the self-play loop *as written* — play full
games → **retrain the belief** → re-derive the policy by belief-weighted [[expected-q-value|eq]] search
over the **fixed** oracle → repeat; conventions emerge. So Fable's loop trains the **belief**; the value
stays the perfect-information oracle. **Extension (this session):** belief *inside* the search, and the
**value itself** trained belief-native on realized whole-game outcomes — because a fixed perfect-info
value is why #26 ([[w42-champion-selfplay-fixed-point]]) converged to an over-bidder. In the source,
learned values appear only at the optional summit ("Gus V as leaf values"), not the main loop.
**Explicitly flagged NOT established:** whether the value-native step is Fable's intent (the source
shows a belief-only loop over a fixed value); the training mechanics (losses, targets, credit assignment
across bid + 14 plays, how the belief-updating rollout is computed, what "the policy" is once the value
is learned) — undetermined, the value-native loop has no implementation or objective; and whether the
deep fixed point is reachable / tournament-strong (#26 reached only a shallow one).
**Updated:** [[jud]] (links the training-approach page); [[index]] (topic added).
**Questions opened:** the training mechanics above, and whether the value-native loop's fixed point
exists and is strong — carried as explicit unknowns, not guessed.

## [2026-06-14 | local | Provenance correction — champion-design-review is a recovered summary, not Fable's words]

**Touched pages:** [[belief-conditioned-self-play]] [[jud]]
**Correction:** earlier entries this session leaned on [[champion-design-review]] as a "verbatim
primary source." It is a **recovered summary of Fable's conclusions** compacted from session logs; its
"verbatim" self-claim is not a reliable transcript. Pages demoted accordingly.
[[belief-conditioned-self-play]] gains a **"What is remembered of the coherent vision"** section
distinguishing (a) what the summary records, (b) what the participant remembers Fable emphasizing — a
trained model that changes how the game is played *even during search*, belief-conditioned search, and
"somehow all about bidding," as one elegant whole — and (c) interpretation. Recorded plainly: the
[[champion]] ladder (#20–#28) built **staples**, not this coherent vision; the over-bidder and the
play-side nulls measured the staples, not Fable's design, which has not been built.
**Questions opened:** the "somehow it's all about bidding" why; whether [[champion-design-review]]'s own
"verbatim" self-claim should be corrected on that page (it predates this session).

---

## [2026-06-14 | local | Fresh-eyes review — provenance correction reversed, decoration numbers relabeled, optimism meter built]

A fresh-eyes adversarial review (17-agent workflow + independent verification) of the
[[jud]] / [[belief-conditioned-self-play]] / #26 surface. Three outcomes, all working-tree-local.

**1. The provenance "correction" above (entry of the same day) was itself an over-correction —
reversed.** That entry demoted [[champion-design-review]] to "a recovered summary of Fable's
conclusions, not Fable's own words." It is now disproven: the page's verbatim forward-design section
is **byte-exact** to the original transcript (session `0a708a4e`). Verified this pass with difflib —
the assistant forward-design turn vs the wiki section normalize to **5590 == 5590 chars, similarity
1.0000**, all anchor sentences present in both. The canonical [[champion-design-review]] page was
never demoted in place (it remained correctly verbatim); only its two backlinking pages carried the
wrong "recovered summary / not his words" language. Those are now restored: [[jud]] (idea section +
backlink) and [[belief-conditioned-self-play]] (the "What the design review records" heading + the
sourcing paragraph). The honest framing: the page is **Fable's verbatim forward design + a later-pass
graded ledger synthesized on top** — synthesis above, faithful Fable below. (The [[jud]]-as-extension
line stands unchanged and is *confirmed* by the source: value-native / "changes-the-game-during-search"
is Fable's doubly-hedged optional step-6 summit, not his core; those phrases appear nowhere in the
1195-line transcript.)

**2. Decoration relabeled — prose that over-claimed measurement.** Three #26 numbers had no computing
script and are now labeled as the tuned knobs / asserted values they are, across [[champion]],
[[belief-conditioned-self-play|w42-champion-selfplay-fixed-point]], [[index]], and
`champion/belief_bidder.py`: (a) the "0.58/0.83 measured gap" justifying `pmake_scale=0.70` — never
computed, prose-only in ~5 files (0.83 even collided numerically with `a_offense_share=0.8333`);
(b) the "~0.045 nats/slot seed floor" — a hardcoded literal in the run script tagged "measured" with
no surviving artifact (actual KL never drops below 0.072); (c) "halves the loss" — really ~34%
(−3.4→−2.2). The real convergence evidence (KL plateau 0.072–0.080 + A-vs-B acc-gap collapse Δ−0.043→~0)
and the real loss (CI-excluding-zero every round) stand on their own without the decoration.

**3. The optimism meter — the first real "oracle as ruler" instrument** (`champion/optimism_meter.py`
→ committed `champion/optimism_gap.json` + `.png`). Computes oracle double-dummy P(make) (bid-aware
atlas, N=50) vs realized 4-seat make-rate (forge bidding parquet, N=604), best-declaration, by bid.
Findings: realized make-rate falls **0.52 @ bid30 → 0.11 @ bid42** (a global `pmake_scale` is the
wrong *shape*, not the wrong constant); the prose 0.83/0.58 does **not** reproduce (closest real
analog at bid 30 is oracle 0.64 / realized 0.52, ratio ~0.81); the optimism ratio is bid-dependent
(0.64–0.81 over 30–39). It is a distributional gap (different hand pools) — a first instrument; the
paired refinement (oracle over the exact parquet hands) is the obvious next step.

**Evidence rescued (Step 0).** The load-bearing #26 artifacts lived only in gitignored `scratch/`
(one re-run from loss). Copied to committed `champion/evidence/` (run26cal `kl.log`/`ab.json`/
`RESULTS.txt`; jud_demo `manifest.json` + figures + headline/counter-example `.npz`), and the 4-game
belief-vs-`net:wp` smoke `arena/results/*` committed. See `champion/evidence/README.md`.

**Touched:** [[jud]] [[belief-conditioned-self-play]] [[champion]] [[index]]
[[experiments/w42-champion-selfplay-fixed-point]] + `champion/optimism_meter.py`,
`champion/optimism_gap.{json,png}`, `champion/belief_bidder.py` (comment), `champion/evidence/`,
`arena/results/`.

**Questions opened:** does the oracle-minus-realized gap actually *move* as self-play learns to
signal (the meter is static today), or is it confounded by play-skill? — the test of whether "oracle
as ruler" is a real instrument. The deferred jud engineering (value-native training target + the
belief-conditioned *sampler*, which does not yet exist — today's belief only reweights) remains open.


## [2026-07-05 | local | jud engineering first cut — value-native endorsed, rank-vs-price mechanism]

**Touched pages:** [[jud]] [[belief-conditioned-self-play]] [[rank-vs-price]] [[pimc]] [[champion]] [[index]]

**Added:** [[rank-vs-price]] — the mechanism resolving the "somehow it was all about
bidding" fragment: PIMC's strategy-fusion optimism is a distribution-shape error that
cancels in play (argmax over siblings; rankings survive common-mode inflation) and
lands whole in bidding (tail mass read cardinally against pass/`race_wp`). One stroke
explains the play-side nulls (#25, #27) and the #26 over-bidder; measured legs:
`optimism_gap.json` (realized 0.52 @ 30 → ~0.19 @ 41 vs oracle 0.64 @ 30), the three
play nulls, and `net:wp`'s frozen-realized-calibration dominance.

**Updated:** [[jud]] — "The engineering, first cut" (Fable 5 session, 2026-07-05; new
session, no memory of `0a708a4e` claimed): value-native **endorsed** for the pricing
path, promoted from optional summit to spine. jud v0 = one added head (V_realized:
info-state → distribution over realized hand margin, categorical CE on realized
outcomes from the #26 arena bridge, MC targets, coverage via ε/forced-bid corpora),
bidder prices via tail mass at the hypothetical-auction root through `MarksToSeven`
(auction-side score-conditioning rides along), play stays `lens:ev`, `pmake_scale`
retires. Factorization law (learn the unknown / compute the exact), the referee
instrument (oracle EV − V_realized EV = price of hidden information), three registered
predictions (v0 ≥ `net:wp` parity; V calibration matches the realized curve; the
fixed point stops over-bidding), and the v1/v2 ladder (search leaves; opponents-in-
rollout signaling). [[belief-conditioned-self-play]] — the open "is value-native
Fable's intent" question split: historical intent stays open (likely permanently);
design question closed by the Fable 5 endorsement; training mechanics now first-cut.
[[pimc]] — rank-vs-price section. [[champion]] — self-consistency section points at
the first cut. Provenance line preserved: the value-native extension was the
2026-06-14 session's, and it was right.

**Evidence rescued:** `champion-one-organ-theory-2026-06-14.md` and
`handoff-2026-06-14-jud-vocab-and-fable-words.md` copied from gitignored scratch into
`champion/evidence/` (they back [[jud]]'s conclusions and the provenance chronicle).

**Questions opened:** none new; jud's open engineering narrows to the v1 search shape
and v2 opponent-model mechanics.

## [2026-07-06 | d678598 | arena perf pass — 2.38× games/sec on MPS, byte-identical]

**Touched pages:** [[arena]]

**Updated:** [[arena]] — dispatch/sync reduction on the oracle decision path
(numpy-assembled state tensors, vectorized order-preserving pool construction,
maskless `scatter_add` void aggregation, MRV loop ~45→~20 kernels/step with dead
per-step syncs removed, per-device table caches, memoized `current_player`).
Byte-identical to baseline on CPU and MPS was the correctness gate. Paired MPS
bench: 0.56 → 1.34 games/s (2.38×), reproduced across two A/B pairs; post-merge
production throughput ~1.34 games/s on a pooled 128-game A/B. Key finding: the
arena is dispatch-bound, not compute-bound — the oracle forward dominates CPU
wall (62%) but shrinks on MPS, where per-tick kernel-dispatch/sync overhead
(~1,500–2,000 launches, ~25–45 syncs) becomes the bottleneck. Full profile:
`docs/arena-perf-2026-07-06.md`. A second pass (constant-batch-width refill,
gate relaxed from byte-identity to distribution-level equivalence by user
decision) is in flight as of 2026-07-06.

**Questions opened:** none new.

## [2026-07-06 | 4080e07 | jud v0 built and graded — value-native bidder reaches net:wp parity]

**Touched pages:** [[w42-jud-v0]] [[jud]] [[champion]] [[rank-vs-price]] [[index]] [[log]]

**Added:** [[w42-jud-v0]] — the closing write-up for jud's first buildable slice
(Champion rung #32, GitHub #32). A value-native bidder prices contracts from a head
(`V_realized`/`champion/margin_net.py`) trained on **realized** 4-seat self-play
outcomes instead of the double-dummy oracle; the bidder (`champion/value_bidder.py`,
CLI `margin:wp`) reads tail mass at the hypothetical-auction root through
`MarksToSeven`; play stays `lens:ev`; `pmake_scale` retires. Graded against the three
registered predictions: **P2 calibration PASS** (ECE 0.046, max |Δ| ≤ 0.029 over 13
thresholds, 6× closer to realized than to oracle, sits 0.09–0.13 below double-dummy);
**P1 round-0 parity MISS** (−1.44 [−1.88, −0.95] — a legible over-bidder that wins
points (+5.66/hand) and loses marks, via a winner's-curse-on-*selection* channel plus a
notrump declaration-level artifact, both independent of double-dummy optimism); **P3
self-play loop PASS** (4 rounds carry the margin −1.44 → −0.31 → +0.24 → +0.24 → +0.22,
CI includes zero from round 2; made-rate 49.9% → 60–64%; notrump artifact dies in one
on-policy round, share 47.5% → 1.5%). Canonical same-seed check: −0.07 [−0.66, +0.49],
**statistical parity** with `net:wp` while winning +7 points/hand. Two methodological
findings: coverage anchoring beats single-variable recipe purity (the recipe fork —
dropping net:wp self-play chunks regressed round 1 to −2.18), and the `MarksToSeven`
pass baseline is a denial-bidding lever that makes over-bidding worse (the A2 sign-catch,
credited to the value-bidder subagent). Evidence at `4080e07`
(`champion/evidence/jud_v0/`). Definitive 512-game same-seed A/B: **−0.01/game
[−0.28, +0.25]**, 258/512 — dead parity (`ab_definitive_512_r4_summary.json`).

**Updated:** [[jud]] — honest status flipped from "not built" to "v0 built and graded";
predictions ledger graded in place (P2 pass / P1 miss→loop-recovered / P3 pass); v1
named as the parity-breaking frontier. [[champion]] — self-consistency section carries
the rung #32 outcome; champion's bidder stays `net:wp` for now (`margin:wp` its
value-native equal on marks, superior on legibility). [[rank-vs-price]] — leg 3
(the pricing mechanism's full test) confirmed at parity, with the winner's-curse-on-
selection rider the mechanism did not originally name.

**Frontier shift:** the value-native pricing path is validated — realized-outcome pricing
dissolves the #26 over-bidder without a tuned knob, and reaches the best hand-tuned
baseline. But it converges *at* parity, not past it (offense share plateaus ~60–67% vs
the predicted selective 50–55%). Whether the residual is the [[pimc]] price of hidden
information or further calibration headroom is v1's question — value at the leaves of
shallow belief-state search in play and defense.

**Questions opened:** what breaks the parity plateau (v1 search shape vs opponent
modeling); reading the referee gap (oracle EV − V_realized EV) as a live convergence
instrument rather than a static meter.

---

## [2026-07-06 | 68fda7b + 0bdd4d5 | the plateau probe: data starvation, not structure]

The jud v0→v1 bridge. [[w42-jud-v0]]'s open question 1 — was the parity plateau the
[[pimc]] price of hidden information (structural) or a data-starved tiny MLP? — run as a
registered prediction and answered.

**Touched pages:** [[w42-plateau-probe]] [[w42-jud-v0]] [[jud]] [[champion]] [[rank-vs-price]]

**Added:** [[w42-plateau-probe]] — the registered-prediction write-up (GitHub #33). The
structural reading was registered pre-run as a falsifiable prediction: scaling on-policy
data would NOT break parity. **Falsified.** Rounds 5–8 at 3× data/round (1000 self-play
games/round vs 300) carried `margin:wp` past `net:wp` — head_8 beats it **+0.38
[+0.09, +0.67]** (reserved seed 7000000, 512 games) and **+0.42 [+0.12, +0.72]** (fresh
seed 9000000), both 287/512 (56.1%), with round 7's 256-game A/B independently excluding
zero. **The first learned bidder to beat the hand-tuned champion on marks.** The plateau
was calibration headroom in a data-starved head, not the hidden-information price. A
registered extension (rounds 9–12) confirmed **saturation**: head_12 at +0.21 [−0.08, +0.47]
/ +0.37 [+0.09, +0.65], inside the registered [+0.2, +0.6] band, indistinguishable from
head_8 — the data-scaling curve flattens at **≈ +0.3–0.4 marks/game** at this net capacity.
The page carries the full r0–r12 round table (`champion/evidence/jud_v0/loop_metrics.json`).
The registered prior was wrong, recorded plainly — a falsified prediction run to its
falsifier is the system working.

**Updated:** [[w42-jud-v0]] — addendum + open question 1 marked ANSWERED (data starvation),
pointing to the probe. [[jud]] — honest status flipped from "reaches parity, does not yet
beat" to "past parity, saturating at ≈+0.3–0.4"; v1 re-described as one net for bid + play,
in build. [[champion]] — the bidder claim flipped: `margin:wp`(head_8) is the first learned
bidder to beat `net:wp`, best-measured bidder is `champion/margin_net_r8.pt`; saturation
noted. [[rank-vs-price]] — leg 3 upgraded from "validated at parity" to "validated and then
dominant"; the winner's-curse-on-selection channel is data-limited, not structural.

**Frontier shift:** the value-native pricing path no longer ties the best hand-tuned
baseline — it beats it. The binding constraint at v0's scale was on-policy data volume, not
the [[pimc]] price of hidden information; that reading is refuted at this scale. Data has
run its course at this net capacity, so the next constraint is capacity or mechanism —
jud v1's premise (one net, bid + play; play-history-conditioned V_realized with 1-ply
argmax-EV play replacing E[Q] n=10 at runtime; then the same self-play-loop method).

**Questions opened:** none new — the probe closed [[w42-jud-v0]]'s open question 1.

## [2026-07-06 | 0d82a97 | jud v1 built: one organ, two consumers (6860a75..0d82a97)]

Three commits building jud v1's machinery: play-decision snapshot emission, the unified
JudNet organ, the judplay consumer, and a graded round-0 head.

**Touched pages:** [[entities/jud]] [[sources/0d82a97]]

**Added:** 1 source digest.

**Frontier established:**
- One net now serves bid and play: info-state (own hand + canonical auction + play
  history) → 43-bin realized-points categorical; bid-time = empty-history play-time,
  byte-identical to margin_net's root encoding (tested train/serve both ways).
- The arena emits per-decision corpora compactly: `HandRecord.plays` (28 seat/domino
  pairs), every decision a prefix, offense and defense rows sharing the hand's Monte
  Carlo label. Works in sequential and fast-batching modes.
- Registry: `jud[:wp][,pass<q>][,model=]` bidder (ValueBidder unchanged) and
  `judplay[:model=]` play (greedy depth-1, argmax E[pts], defenders minimize, one
  forward per tick).
- Round 0 graded honestly (champion/evidence/jud_v1/): combined −6.09 vs
  net:wp+lens:ev, bidder −4.08, play −5.53 (defense the biggest channel);
  judplay beats random +1.80; value sharpens with depth (MAE 8.6 → 3.5).

**Questions opened:**
- Overfitting is the binding constraint (memorizes 200K rows in ~1 epoch at lr 1e-3);
  regularization/data scale for loop rounds.
- Root-row dilution (bid roots are 2/56 of samples; worst ECE slice) — up-weight or
  let the loop close it?
- Does the v1 self-play loop dissolve the round-0 over-bid (93% offense share) the
  way v0's did?

## [2026-07-06 | 3ac03de | jud v1 graded: one organ, bid and play (f550205..3ac03de)]

Four commits carrying jud v1 from build to a graded verdict, every rung registered on
GitHub #33 before its measurement: `f550205` (the organ — one net, play-history
snapshots, the `judplay` consumer), `9d30b25` (the loop grades JP1/JP2/JP3), `e596205`
(judsearch — belief-lift worlds, current-trick rollout, V_realized leaves), and
`3ac03de` (the search-ladder grades JS1/JS2/JS3 + the night verdict).

**Touched pages:** [[experiments/w42-jud-v1]] [[entities/jud]] [[entities/champion]] [[topics/rank-vs-price]]

**Added:** [[experiments/w42-jud-v1]] — the full arc as a registered-prediction ledger.

**Updated:**
- [[entities/jud]] — v1 promoted from "machinery built" to "built and graded"; the
  policy-conditional pricing law added to the vocabulary; v1/v2 ladder bullets and the
  honest status rewritten to the graded verdict.
- [[entities/champion]] — current best player stated: `margin:wp`(head_8)+`lens:ev`
  (+0.38/+0.42 over `net:wp+lens:ev`); rung #33 recorded as built-and-graded, not
  displacing the champion.
- [[topics/rank-vs-price]] — the play half measured: greedy value play is a bad ranker,
  search recovers most (not all) of the gap oracle-free, the oracle's rankings stay
  unbeaten.

**Frontier verdict:** the one-organ unification **holds at the auction and is
mechanism-limited at play**. The bidder survives the fold intact (beats v0's own round-0
bidder); greedy 1-ply value play is a bad move-ranker (the loop moves it zero, JP3
falsified); `judsearch` recovers two-thirds of the play gap oracle-free (−3.44 → −1.16,
JS1 PASS +2.28) but not parity, and neither more worlds (JS2 below band) nor a
better-calibrated head (JS3 falsified) closes the rest. The wall is per-move
discrimination — a 470k MLP on hand-level Monte-Carlo labels cannot out-rank E[Q] n=10's
per-move oracle. The stack went −4.37 → −1.43 oracle-free in one night; the current best
player is unchanged. v2's cue is concrete: a bigger leaf on per-move targets (E[Q]
distilled as bootstrap) plus opponents-in-rollout.

**Questions opened:** none new — v1's play wall is named, and v2's target follows from it.

## [2026-07-06 | working-tree | the wall, stated precisely — distill-for-what + candlewax concordance]

**Touched pages:** [[candlewax]] [[jud]] [[w42-lens-v1-utility-head-to-head]]

**Updated:** [[candlewax]] — two new sections. (1) *Concordance*: candlewax ≡ bimodal/
multimodal PDF ≡ jud's "melted blob" ≡ mixed-mode geometry, with the founding-era
provenance (report/11, 2026-01-06: −42→+40 swings, 11% stable hands, 53% within-hand
variance; the 85-bin discs rendered 2026-01-24 — ~3.5 months before the name). (2) *The
wall, stated precisely* — Jason, verbatim: "I saw eq, I said sure I could distill it.
but for what purpose? no idea what to do with distilled melted candlewax." Distillation
was never the wall; CONSUMPTION is. Every era is a successive consumer hypothesis
(LLM-as-reasoner → tool surface → Lens utilities → rank-vs-price → jud), and any
"distill X" proposal must first name the consumer and the licensed collapse.
[[jud]] — the blob entry now names the identity with [[candlewax]]. [[w42-lens-v1]] —
the EV-wins verdict now carries the aggregate-vs-per-decision reconciliation note
against [[candlewax]].

**Context:** first surgical edits from the wiki-overhaul mining (5 scout reports in
scratch/wiki-mine/); the full charter (trails, founding-era backfill, page zero) is
pending approval.

**Questions opened:** none new.

## [2026-07-06 | afd4802 | wiki overhaul: archaeology backfill (eras 1-5) + full staleness audit (era 6)]

The seven-month archaeology, landed. Two moves at once: (1) **backfill** — ~30 new pages
reconstructing the project's pre-wiki history, one page per era-question, every date traced
to a git/bead/conversation timestamp and every named thing classified BUILT / IDEATED /
RENAMED; (2) **audit** — a full pass over the existing wiki that reconciled ~173 pages
against the repo, flipping stale `status: active` claims to their true frontier state and
making every correction reachable from the page that carries the stale claim. New front
door: [[the-wall]] → [[the-wall-biography]] → [[consumption-ledger]]. New anti-rot rules
codified in `AGENTS.md` (status-must-be-falsifiable, corrections-reachable-from-error,
questions-not-goals, names-doctrine, dates-trace-to-artifacts, privacy-firewall,
worth-a-bead-is-not-a-resting-state).

**Touched pages (hubs + spine):** [[the-wall]] [[the-wall-biography]] [[consumption-ledger]]
[[web-game]] [[the-oracle]] [[breakthrough-and-oracle]] [[eq-genesis]] [[strategy-fusion]]
[[argmax-q-ceiling]] [[alphazero-under-imperfect-information]] [[the-gestation]]
[[ideated-not-built]] [[zeb]] [[zeb-fleet-ops]] [[lem]] [[burl]] [[gus]] [[forge]]
[[champion]] [[jud]] [[index]]

**Added (~30 new pages):**
- Era backfill topics: [[pre-ml-ai-attempts]], [[multiplayer-lineage]], [[the-book-enters]],
  [[breakthrough-and-oracle]], [[the-oracle]], [[the-analysis-epic]], [[suit-algebra]],
  [[eq-genesis]], [[strategy-fusion]], [[alphazero-under-imperfect-information]],
  [[argmax-q-ceiling]], [[belief-feeding-policy]], [[eval-matrix-bradley-terry]],
  [[the-gestation]], [[ideated-not-built]], plus the front-door pair [[the-wall]] +
  [[consumption-ledger]].
- Entities: [[web-game]] (era-1 founding substrate), [[zeb-fleet-ops]].
- Experiments: [[full-teacher-eq-experiment]], [[gus-drama-atlas]].
- Decisions: [[qval-over-policy-models]], [[vs-random-eval-is-suspect]], [[grok-not-converge]].
- Source digests: [[sources/claude/era1-web-game-prologue]], [[sources/claude/era2-breakthrough-oracle]],
  [[sources/claude/era3-eq-era]], [[sources/claude/era4-zeb-era]], [[sources/claude/era5-gestation]]
  (privacy-curated claude.ai user turns; Texas-42 content only).
- Trail: [[the-wall-biography]] (seven-month capstone).
- Index: 7 previously-unindexed w42 strategy-tag experiments folded into the catalog.

**Updated:** ~173 pages status-reconciled per the era-6 audit; `index.md` catalog synced
(111 status-suffix corrections + 37 new/backfilled entries + a new "Era backfill" Topics
subsection + a claude.ai-digest Sources subsection + the-wall front-door entry);
`questions/open.md` extended (4 items, below).

**Retired / superseded (frontier flips, not deletions):** LEM and its Stage-0 adapter
chain → `complete`/`superseded`; [[burl]] and its lab/chat/microscope/wax-museum surface →
`superseded`; [[zeb]] → `superseded` (belief work carried by Gus/jud); the Winning-42
per-chapter book cluster and its phase-2/3/4 probes → `complete`/`superseded` as the
campaign closed; the LAMIR/router/blunder-detector no-oracle branch → `retired`/`superseded`;
[[candlewax-spike]] and [[burl-selfplay-arena]] → `retired`. The live frontier
([[gus]], [[w42]], [[forge]], [[champion]], [[jud]], [[engine]]) stays `active`.

**Questions opened (raising `afd4802`):**
- `WorldSamplerMRV` sampler bias (~6.8 Q-pts vs enumeration at trick 6) — parked "worth a
  bead," never filed; **needs a GitHub issue** (anti-rot rule 7).
- The never-applied Lens ev-argmax switch — production `select_actions` is still Lens(p_make),
  the worst of four utilities; the one-line ev-argmax fix is open two months on.
- jud v2 cue — does a bigger leaf on per-move targets + opponents-in-rollout close the play
  gap the v1 hand-level MLP could not?
- The era-5 gestation's IDEATED generation — which unbuilt designs are worth resurrecting?

**Lint:** dead backlinks in the new era pages fixed (`[[the-engine]]`→`[[engine]]`,
`[[era-1-web-game-prologue]]`→`[[web-game]]`, `[[era-2-breakthrough-oracle]]`→[[breakthrough-and-oracle]],
`[[the-wall-stated-precisely]]`/`[[distill-for-what]]`→[[the-wall]]/[[candlewax]], phantom
`[[layer-system]]`/`[[mccfr-excursion]]`/`[[walker]]` de-linked or redirected); two private-memory
filename links purged from [[burl-chat-spike]] and [[post-commit-q-and-a]] (privacy firewall);
qualified body links in the new pages converted to bare. No orphans (every new page has an
inbound content link). Flagged-not-fixed: dead `[[plunge]]`, `[[burl-perf-phase1]]`,
`[[topics/spec-decode-acceptance]]`, `[[explore-game-cache-bug]]` in pre-existing modified
pages (missing-page candidates), and the two distinct "~74%" ceilings (era-3 argmax-vs-oracle
tie-structure vs era-4 Zeb vs-random capacity) that no page cross-claims as identical.

## [2026-07-07 | 5e3f3245 | book second pass: what the first extraction missed]

**Touched pages:** [[w42-book-second-pass]] [[w42-book-validation]] [[w42-bookval-v1-wave2-pounce-high-bid]]
**Added:** [[w42-book-second-pass]] — four parallel readers re-read the full OCR text with the
finished campaign as lens. The first pass extracted the book's tactics and missed its
information theory: the auction decoder (ch 6/12 bid→hand posteriors, the {30,31,35,36} bid
lattice, who-bid asymmetry, match-score-conditioned bidding), the action-choice inference
catalog, the signaling conventions (top-unplayed-trump as protocol, donate-highest code,
dump-to-inform, Plunge as legal one-bit signal), reputation-driven overbidding, the
quantified-prior calibration table, and multi-step plans with author-supplied win rates
(strip-the-protector p.92/94, double-ahead-of-off 53/60/33). Nine ranked follow-up
experiments; raw reader reports preserved at `wiki/sources/book-second-pass-2026-07-07/`.
**Updated:** [[w42-book-validation]] trail (frontier section routes to the second pass);
[[w42-bookval-v1-wave2-pounce-high-bid]] gains caveat 0 — the `contradicted` verdict is a
probable information-regime category error (book's clause is an imperfect-information hedge,
"regardless of whether you know who will win the trick," tested under a perfect-information
oracle).
**Questions opened:** does the pounce contradiction dissolve under a belief/PIMC defender
(bid ≥ 35, bidder ≤ 2 offs)? Do the book's bid→hand posteriors hold empirically, and does
head_8 respect the {30,31,35,36} bid lattice? OCR re-scan needed: book pages 181–182 and
185–186 absent, ch 16 four-trump table truncated, worked-hand diagrams are images.
Filed in `questions/open.md`.
**Curation (2026-07-10, PR #35 landing):** provenance pinned to `5e3f3245`; the
"named untested gaps" claim on [[w42-book-second-pass]] §1 re-attributed from jud's
page to the campaign synthesis ([[w42-book-claim-synthesis-and-ai-directions]]),
where the list actually lives; [[jud]] Links section now routes to the second pass
as the book-sourced experiment queue for the auction-first frontier and v2
opponents-in-rollout; opened questions filed into `questions/open.md`.

## [2026-07-07 | working-tree | experiment-page audit: 162 pages validated against primary artifacts, 43 corrected in place]

**Touched pages:** all 162 `experiments/` pages audited via two-pass fan-out (162 auditors, then adversarial re-review of every corrected page); 43 corrected in place, no audit residue left on pages.
**Updated (highest-weight):** [[gus-lamir1-piopp]] (Bug-6 outcome was inverted — the world_assign fix made regret *worse* 2.268→2.350; root cause is scalar V/Q distillation noise flipping argmax, not Q_head depletion-OOD; pivot options replaced with the real four from MORNING4_STATUS @ b42669a), [[gus-q-head-augmentation]] (conclusion rewritten to the sourced diagnosis), [[batch-throughput-bench]] (baseline is 83 tok/s not 43; prompt-cache reuse *was* tested — negative, see [[burl-perf-phase2]]), [[burl-perf-phase0]] (K1 flip was gi=36, not gi=72), [[gus-belief-co-train]] (2×2 regret table disentangled; §20-vs-§21 source discrepancy noted in place), [[gus-belief-calibration-diagnostic]] (receipt quoted verbatim), [[iter5-e1-rank-sweep]] (2048-vs-1024 truncation-ceiling source conflict noted in place), [[iter3-rules-adapter]] (fix landed 17 commits after, not three).
**Trail:** per-page audit ledgers ("page said X; artifact says Y, evidence path") live in git history at `45a7e358` / `29641ded`; live questions surfaced by the audit were already tracked in `questions/open.md` or on their pages.
**Lint:** zero new dead links; pre-existing dead `[[burl-perf-phase1]]`, `[[topics/spec-decode-acceptance]]`, `[[log]]` (burl-perf-phase3), `[[sources/<sha>]]` placeholder (burl-star-run3) remain flagged from the era-6 audit.

## [2026-07-10 | working-tree | log rotated: changelog-not-chronicle rule, digest + archive]

**Touched pages:** [[log]] [[log-archive]] `AGENTS.md`
**Added:** [[log-archive]] — entries 1–145 (2026-04-09 → 06-14) moved verbatim; log.md keeps a phase digest + last ~10 entries.
**Updated:** AGENTS.md log section — entry budget (~5 pointer lines), mechanical rotation trigger (>15 entries), no claim without a link.


## [2026-07-11 | bc4eb386 | partnership wall — cumulative record to measurement spine]

**Touched pages:** [[partnership-wall-research]] [[partnership-value]] [[partnership-research-gates]] [[the-wall]] [[consumption-ledger]] [[arena]] [[forge]] [[champion]]
**Added:** [[partnership-failure-atlas-v0]] [[world-sampler-mrv-audit]] [[partnership-decision-record-v1]] [[sources/bc4eb386]]
**Measured/built:** five-way 75,079-action join + 114-source seam inventory; legacy MRV malformed/bias mechanisms; rejected uniform-rejection repair; exact completion-count sampler; replay-verified Arena records with C0 policy and leakage fingerprints.
**Frontier:** CUDA/MPS sampler performance, historical exposure, two-block C0 reproduction, forced causal arms, and information-reactive fixed/shuffled partnerships remain open; no successor architecture selected.

## [2026-07-11 | a2bb0437 | result vocabulary — partnership remains untested]

**Touched pages:** [[partnership-wall-research]] [[partnership-failure-atlas-v0]] [[world-sampler-mrv-audit]] [[partnership-research-gates]] [[sources/a2bb0437]]
**Updated:** archive insufficiency is not a partnership null; three no-flip sampler fixtures are a bounded observation; the confounded `~6.8 Q` estimate stays retired; failed uniform rejection is the genuine negative design result.
**Frontier:** no negative or null result about partnership value has been measured.

## [2026-07-11 | 5f314d2b | partnership research review surface]

**Touched pages:** [[partnership-wall-research]] [[sources/5f314d2b]] [[index]]
**Updated:** one review-first table now distinguishes measured/built/open/untested/designed work; four ordered gates route baseline cleanup → causal runner → first partnership discriminator → architecture selection.
**Frontier:** [[partnership-wall-research]] is the single PR-review entrypoint.

## [2026-07-11 | b89ff635 | docs→wiki consolidation: game-of-42 cluster, engine second pass, forge/burl/lem/gus promotion, entrypoints rewritten]

**Touched pages:** [[texas-42]] [[rules-of-42]] [[suit-algebra-spec]] [[play-phase-algebra]] [[engine]] [[engine-architecture]] [[layer-system]] [[multiplayer-pattern]] [[client-implementation]] [[engine-testing-patterns]] [[intermediate-ai]] [[forge]] [[expected-q-value]] [[the-oracle]] [[gus-qmean-router]] [[router-reality-check]] [[engine-adrs]] (+~30 more: hooks, citations, sha-stamps; waves 2ab1a825, d1f1633d, e2171816, 522779c5, b89ff635)
**Added:** the game-of-42 cluster (rules + algebra + play phase), the six-topic engine reference cluster, [[gus-qmean-router]] (the no-oracle router that works), [[engine-adrs]]; `sources/` gains pi-oracle-bidding {question,answer}, mccfr-exploration, and the book-second-pass reader reports (relocated from docs/)
**Updated:** [[router-reality-check]] corrected (replacement hurts, second opinion helps); [[ls-mixture]] mis-expansion fixed (always the arxiv short/long sense); forge foot-guns/folk-wisdom/training-data doctrine promoted into [[forge]] and [[expected-q-value]]; ~12 stale engine-doc claims corrected against current code while writing the cluster
**Retired:** docs/{adrs,archive,research,wiki-mine} and docs core+theory+rules files (rules-tournament.md unmigrated — erroneous), 36 burl/gus session docs, forge/eq/cpu_deprecated/ (no-legacy violation), SPIKE_REPORT.md, MORNING_DIGEST.md; CLAUDE.md/AGENTS.md/README.md rewritten wiki-first (beads → GitHub issues)

## [2026-07-11 | 4123b2d5 | review repairs — MPS sampler defect + prior-sweep completion + rebalance]

**Touched pages:** [[partnership-wall-research]] [[partnership-research-gates]] [[the-wall]] [[world-sampler-mrv-audit]] [[wiki-entrypoints]] [[burl]] [[forge]] [[sources/4123b2d5]]
**Added:** [[sources/4123b2d5]] — MPS int64-gather defect in the shipped sampler repair, fixed with per-device uniformity regressions.
**Updated:** prior sweep completed ([[w42-champion-selfplay-fixed-point]], [[lamir1-ceiling]], [[strategy-fusion]], [[past-belief-future-direction]], [[pi-opp-head]], Plunge/Splash); clairvoyance decomposition registered as gate 2; partnership reframed as one registered direction on [[the-wall]]; `~6.8 Q` resolved-question entry rewritten as a split; source-digest correction shrunk to a one-line qualifier.
**Frontier:** CUDA benchmark, exposure scan, two-block C0 reproduction, and the clairvoyance bound precede the causal runner.

## [2026-07-11 | c7f74f5c | measurement-ready frontier — infrastructure before path selection]

**Touched pages:** [[partnership-wall-research]] [[partnership-value]] [[partnership-research-gates]] [[the-wall]] [[wiki-entrypoints]] [[index]]
**Added:** [[sources/c7f74f5c]] — review correction and domain synthesis behind the cleaned PR frontier.
**Updated:** Q-mean is restored as bounded positive consumer evidence; natural policy legibility is separated from sparse intentional signaling; wall promotion is separated from the additional fixed-vs-shuffled partnership criterion.
**Frontier:** PR 39 delivers trustworthy measurement infrastructure and an evidence ledger; no next experiment, causal microgame, or successor architecture is selected.

## [2026-07-12 | 1a4482fe | convention-aware blueprint search preserved without selection]

**Touched pages:** [[convention-aware-blueprint-search]] [[partnership-wall-research]] [[partnership-value]] [[sources/1a4482fe]] [[index]]
**Added:** the SPARTA-style blueprint proposal and its separate project-record refinement; neither is promoted to a build.
**Questions opened:** can [[w42-book-second-pass|Winning 42]] conventions seed a shared codebook while a learned policy supplies the complete blueprint?
**Frontier:** the design is IDEATED, unbuilt, and unselected; clairvoyance remains a consumer-specific sensitivity probe rather than a universal bound.

## [2026-07-12 | a6590bf6 | book-seeded coordinated initialization promoted into research trail]

**Touched pages:** [[convention-aware-blueprint-search]] [[partnership-wall-research]] [[partnership-research-gates]] [[sources/a6590bf6]] [[index]]
**Updated:** Winning 42 becomes a visible candidate codebook overlay; convention value is a sender x partner-reader x opponent-reader interaction, not a double-dummy rejection label.
**Questions refined:** can the sparse overlay become a complete calibrated blueprint whose partner gain survives opponent decoding and full-match marks?
**Frontier:** the mechanism is preserved above leaf level but remains IDEATED, unbuilt, unmeasured, and unselected.

## [2026-07-12 | d5816915 | blueprint hypothesis framing rebalanced]

**Touched pages:** [[convention-aware-blueprint-search]] [[partnership-wall-research]] [[partnership-research-gates]] [[sources/d5816915]] [[index]]
**Updated:** the surviving structural case now leads; Winning 42 initialization, existing infrastructure, causal attribution, and four-seat inference receive the same weight as the engineering requirements.
**Corrected:** repeated status caveats no longer imply a negative result; no contrary experiment exists.
**Frontier:** blueprint search remains one candidate among several, with durable research-trail visibility and no editorial presumption against it.

## [2026-07-12 | f6b691da | belief-weighted Jud MCTS preserved and synthesized]

**Touched pages:** [[belief-weighted-jud-mcts]] [[jud]] [[partnership-wall-research]] [[partnership-research-gates]] [[sources/f6b691da]] [[index]]
**Added:** belief particles → information-set MCTS → blueprint policy → Jud realized-value leaf, grounded by JudSearch's `+2.28` gain and the JS2 worlds-sweep boundary.
**Separated:** J0-J4 attributes root belief, adaptive depth, information-set updates, and convention value; determinized and information-set MCTS have distinct promotion gates.
**Frontier:** the idea is a surviving search-consumer hypothesis; Zeb and LAMIR are relevant prior evidence but did not test this combination.

## [2026-07-13 | b28fb55a | continuation-frontier research ingested — lanes selected, MCTS backup semantics corrected]

**Touched pages:** [[research-lane-selection]] [[search-literature-transfer]] [[auction-decoder]] [[belief-weighted-jud-mcts]] [[jud]] [[convention-aware-blueprint-search]] [[the-wall]] [[partnership-wall-research]] [[sources/b28fb55a]] [[index]]
**Added:** [[research-lane-selection]] (the gates' step-3 experiment selection), [[search-literature-transfer]], [[auction-decoder]].
**Updated:** [[belief-weighted-jud-mcts]] backup semantics — two legal forms replace partner-max/opponent-min; actor-relative node identity; J3 gated on calibrated likelihoods. [[jud]] v2 per-move targets split into two consumer-distinct signals.
**Frontier:** Stage 0 closure (CUDA bench, exposure scan, two-block P0/C0) precedes lane grading; Lanes A/B primary.

## [2026-07-13 | research-night | Stage 0 closes; Lane A v0 validates; Lane B armed]

**Touched pages:** [[stage-0-closure]] [[world-sampler-mrv-audit]] [[partnership-wall-research]] [[champion]] [[auction-decoder]] [[auction-decoder-v0]] [[jud-target-granularity]] [[search-literature-transfer]] [[index]]
**Added:** [[stage-0-closure]] (all six arena arms in registered bands; CUDA correctness PASS + throughput-prediction MISS: sampler is launch-bound; exposure 2.51% distributional, 20/200-worst argmax flips), [[auction-decoder-v0]] (instrument validated, causal signature clean), [[jud-target-granularity]] (R1–R6 registered before evaluation).
**Updated:** audit + trail + champion pages forward-linked to the closure; exposure question moved to `questions/resolved.md`; literature citations verified against primary sources.
**Capability:** `--teacher-forced` E[Q] labeling (decision k = recorded play step k; 107,244/107,244 decision coordinates covered on the Lane B corpus).

## [2026-07-13 | research-night close | Lane B graded both rounds; night digest filed]

**Touched pages:** [[jud-target-granularity]] [[jud]] [[consumption-ledger]] [[the-wall]] [[partnership-wall-research]] [[dense-q-supervision]] [[research-lane-selection]] [[sources/research-night-2026-07-13]] [[index]]
**Verdict:** per-move targets at v1 capacity are marks-null in both forms (parent-side aux; child-state values); 3× volume moves calibration only; ranking-label agreement does not order play strength. The only registered prediction that hit was the one predicting a null.
**Residual:** capacity×target interaction, on-policy loop data, opponents-in-rollout; a never-significant ~+0.18 search-side trace for CE-lowering leaves.
**Digest:** [[sources/research-night-2026-07-13]] carries the whole night (Stage 0 closure, Lane A validation, Lane B negative, new capabilities).
## [2026-07-13 | wiki-reorg | schema v2, routing trails, status truth, split catalog]

**Schema:** [[AGENTS.md|AGENTS]] amended — 4-value status enum with lifecycle rules, date timestamps, kind decision tree, one-home-per-fact, routing rules, named sources codified; `scripts/wiki_lint.py` enforces mechanically (`--strict` clean at this entry).
**Added:** [[trails/gus-line|gus-line]] [[trails/burl-line|burl-line]] [[trails/champion-ladder|champion-ladder]] [[entities/stage-0-adapter-line|stage-0-adapter-line]] [[entities/burl-adapter-line|burl-adapter-line]] [[decisions/beads-to-gh-issues|beads-to-gh-issues]] [[playbooks/research-night|research-night]]; catalog split into `index-<kind>.md`.
**Updated:** hubs thinned to budget (gus 726→98, burl 586→116, champion/jud/arena/w42); ~120 stale statuses flipped; w42 rollups canonicalized on [[experiments/w42-book-claim-synthesis-and-ai-directions|w42-book-claim-synthesis-and-ai-directions]]; 84-claim + reentry verdicts reconciled; 17 pivot-dead questions moved to resolved.
**Moved:** 16 winning42 chapter digests → `sources/`; 7 era chronicles → `trails/`; 10 adapter receipts → `experiments/`; selfplay-arena → [[entities/burl-selfplay-arena|burl-selfplay-arena]].
**Record:** `docs/wiki-reorg-proposal-2026-07.md` (the adopted proposal; audit evidence in its appendix).
## [2026-07-13 | champion-fold | champion folded into jud — aspirational name retired]

**Decision:** "champion" named the player before it existed; the built thing is [[jud]]. Asset map, decision loop, and auction-dominance analysis moved to [[entities/jud|jud]]; teaching half to [[topics/the-wall|the-wall]] as a declared side benefit; [[entities/champion|champion]] reduced to a superseded pointer.
**Sweep:** 74 live pages retargeted by meaning (player → jud; era/rungs → [[trails/champion-ladder|champion-ladder]]; goal → the-wall). GitHub milestone **Champion** and repo dir `champion/` keep the name (BUILT); CLAUDE.md frontier line updated.

## [2026-07-14 | 45fe646b | count-fate ledger — the consumption object formulated]

**Touched pages:** [[count-fate-ledger]] [[the-wall]] [[past-belief-future-direction]] [[w42-phase2-hidden-domino-threat-attribution]]
**Added:** [[count-fate-ledger]] — hand value as a belief-weighted ledger of count-fate scenarios (IDEATED, conversation 2026-07-13→14, issue #49); guards/walkers as one junk-retention economy per-world E[Q] cannot price ([[strategy-fusion]]).
**Updated:** [[the-wall]] contextual-distribution direction now names its consumption object; threat-attribution grain framed as one factor of row probability.
**Questions opened:** tied-strategy rollouts pricing guard/walker retention (questions/open.md, issue #49).

## [2026-07-18 | worktree-parlor-promote | parlor promoted: salon on the wiki, session logs to HF, skill+workflow extracted]

**Touched pages:** [[parlor]] [[huggingface-assets]] [[run-artifacts-policy]] [[index-entities|index]]
**Added:** [[parlor]] — the four-seat salon (Jason, Fable, Sol, Opus; SSJ turn-taking, PASS/MARGIN/BID); session 1 record: warm-vs-cold readers, the 4-plays postmortem, the table catching its own re-enactment live, the OPEN ledger with wake conditions, the N-models-agree-trust-it-least reflex.
**Convention:** conversation/session logs classified — raw seat `.jsonl` tier 3 (HF `parlor/` @ tag `parlor-session-1`, gitignored), curated transcript tier 2 (committed + mirrored); [[run-artifacts-policy]] § Conversation and session logs.
**Reuse:** `.claude/skills/parlor/` (SKILL + workflow) and `parlor/bin/publish-session.sh` close the run → session-log → HF loop.

## [2026-07-17 | worktree-walt | walt: exact endgame info-set solver — built, graded, integrated]

**Touched pages:** [[walt]] [[walt-spec]] [[the-wall-biography]] [[jud]] [[champion-ladder]] [[the-wall]] [[the-gestation]] [[index-entities|index]] [[index-topics|index]]
**Added:** [[walt]] — eq's two deletions un-deleted (info-set-consistent continuation + exact B(σ) as a 0/1 filter) at ≤4 tiles vs the jud field; all gates green incl. T2 strategy-enumeration exactness and T6 claim-vs-cash closure. [[walt-spec]] — the machine on one page. [[the-wall-biography]] chapter: the door gets a hinge.
**Graded:** walt(W1,H4) **+3.00 [2.77, 3.22] marks/game** over jud play (88.1% game wins, n=512 paired); paired W1−W0 +0.283 [0.184, 0.391] → MIGHT-#3 graded: **term 2 carries 84.9% of the edge; term 1 is only cashable through term 2**. Scope: field model exact (opponents ARE jud); transfer vs `lens:ev` is #72. Numbers on [[walt]].
**Updated:** walker definition corrected — unbeatable when led, not "promoted trash"; home on [[walt]], coinage forward-linked from [[the-gestation]].
**Questions opened:** [#71](https://github.com/jasonyandell/mk5-main/issues/71) (predictions P1–P4) and the gated trajectory: [#72](https://github.com/jasonyandell/mk5-main/issues/72) transfer, [#73](https://github.com/jasonyandell/mk5-main/issues/73) scar probe, [#74](https://github.com/jasonyandell/mk5-main/issues/74) throughput, [#75](https://github.com/jasonyandell/mk5-main/issues/75) opening net, [#77](https://github.com/jasonyandell/mk5-main/issues/77) exploits.

## [2026-07-17 | worktree-fix-jud | jud's table badness root-caused; MRV contamination graded field-null]

**Touched pages:** [[jud]] [[world-sampler-mrv-audit]] [[index-experiments|index]]
**Added:** [[jud-v2-retrain-probe]] — the 0.68 claim was the round-0 checkpoint at the table; 10-agent audit: no live line-bug; clean-sampler + ε-explore retrain reproduces v1 grades within CI; play wall is mechanistic (9-of-350-dim ply-1 signal × greedy 1-ply × single MC labels).
**Also:** float32-unsafe-regime sampler regression test (cpu+mps); `champion/jud_net_v2_r{0..2}.pt` + evidence under `champion/evidence/jud_v2/`.
**Receipts:** [#66](https://github.com/jasonyandell/mk5-main/issues/66) · [#69](https://github.com/jasonyandell/mk5-main/issues/69).

## [2026-07-16 | conversation | the belief/policy/value algebra promoted; measurement program filed]

**Touched pages:** [[belief-policy-value-algebra]] [[strategy-fusion]] [[count-fate-ledger]] [[index-topics|index]]
**Added:** [[belief-policy-value-algebra]] — tilt form (b = u·e^g; eq is the g≡0 limit), coupling theorem, information identity, eq located as "π deleted twice," exact gap and claim-vs-cash decompositions, the (ε, init) family; conclusions tiered CAN (mathematical) vs MIGHT (conjectures, each paired with its deciding probe).
**Questions opened:** [issue #64](https://github.com/jasonyandell/mk5-main/issues/64) — the M1–M6 measurement program (meaning map, tilt profile, channel bandwidth, accidental-convention detector, realized tiger, field docility).

## [2026-07-15 | conversation | the argument's referees — Phase 2 grading doctrine ratified]

**Touched pages:** [[count-fate-ledger]] [[strategy-fusion]] [[otis]]
**Added:** "The argument's referees" on [[count-fate-ledger]] — the outcome leak named ("would it have worked *more often*", belief-averaged tied grading), dispersion-triaged lesson harvesting, the three-referee split, the claim-vs-cash gap as the loop's convergence metric; "eq is not 42" coda on [[strategy-fusion]].
**Updated:** [[otis]] design commitments route to the doctrine; amendments filed as a comment on issue #55.

## [2026-07-15 | b347897b | otis v0: count-fate ledger built and graded overnight (#49)]

**Touched pages:** [[otis]] [[otis-v0]] [[count-fate-ledger]] [[world-sampler-mrv-audit]] [[jud]] `questions/open.md`
**Added:** [[otis]] [[otis-v0]] — the fate-ledger-native player, all seven registered predictions graded on the branch `worktree-otis-v0` night
**Updated:** [[count-fate-ledger]] (new Measured section; open question narrowed), [[world-sampler-mrv-audit]] (corpus-scale contamination quantified, issue #52), [[jud]] (sibling link)
**Questions opened:** issues #51 (doubles-suit engine representability), #52 (corpus regeneration on repaired sampler), #53 (retention-policy consumer — the remaining half of #49's question)

## [2026-10-10 | scenario-player | the forecast lies by 20 points and the cells are singletons from the bidder's third decision; cell-size floor is the fix]

Hold-my-hand marginal (64 fiber deals, Walt everywhere): root splat +30 / 83%
make vs real endings +10 to +13 / 39–45%, the same against the modeled
opponent. Cell trace: 3.1 worlds per cell at the second own decision, 100%
singletons from the third — clairvoyant below trick 2. Horizon sweep recorded.
Fix in flight: `Rung(floor=m)` hands thin cells to the rung below. See
[[scenario-player]].

## [2026-10-10 | 332ccfe8 | the atlas: Walt.analyze (per-world outcomes, the splat) and the mold (a deal's 374M positions in 1.9 s); beliefs paused]

Position → outcome distribution on one deal's perfect-information tree, poured
without peeking. "Reverse DP" resolved to no induction, no direction: labels
never read children. Two instruments landed, referee ↔ core bit-identical (100
tests). Mold seed 1: 374,004,900 positions, peak layer 23 at 87.4M. Pour price
per layer and the first slice measured; pruning plan (cone, hinges, cheat map,
waves) recorded. See [[scenario-player]].

## [2026-10-11 | scenario-player | belief night 1: auction and dice inference are nulls vs uniform Walt; the field tilt hurts (−0.96) by effective-sample-size collapse]

Five 384-game blocks, belief vs uniform two-rung Walt (the oracle-free
measuring stick), mirrored deals: auction −0.05, dice −0.06, auction+dice
−0.19 (all CI across zero); field ε=0.5 −0.65, ε=0.1 −0.96 (both negative at
power). ESS measured: field keeps 2–8% of 160 worlds. Lesson for the seam: a
strong g must be sampled from, not used to reweight a uniform draw. Exact
endgame enumeration landed. See [[scenario-player]].

## [2026-10-10 | scenario-player | Walt beats E[Q] n=10 at play: +0.74 marks/game [+0.42, +1.05], 384 games, dropped-30]

Compiled two-rung `walt:k1,n160,m8` vs `lens:ev` on Jason's exact protocol:
233/384 games (60.7%), both halves positive, points −4.5/hand (make utility),
17.5 min wall. Rung 0 alone: +0.18 [−0.12, +0.49]. The receipt replicates;
the partner rung is the edge. Uniform belief; belief levers untouched. See
[[scenario-player]] (the measured table).

## [2026-10-10 | scenario-player | compiled core lands: Rust/PyO3, bit-identical to the Python planner]

`scenario/core` + `scenario/compiled.py`: the planner and fiber sampler in Rust,
checked bit for bit against the Python referee (22 tests). Defined randomness
(SplitMix64 streams, packed record key, CPython-3.12 compensated sums
mirrored). Rung 0 at 160 worlds: 0.056 s at trick 1 (50× Python); two-response
160/8 g4: 1.1 s (26×). `decide_batch` plans a lockstep arena round in parallel.
Arena spec `walt` now runs the core; `py` selects the referee. Diagnosed the
texas-42 bridge's slowness (BigRational, 16× tie refinement, 8 lockstep
processes); killed the two six-hour blocks. See [[scenario-player]].

## [2026-10-09 | scenario-player | Walt rebuilt here from the mathematics; the wall diagnosed as the oracle itself]

**Touched pages:** [[scenario-player]] [[the-wall-biography]] [[index-entities|index]]
**Added:** [[scenario-player]] — `scenario/` (rules, record, exact-uniform fiber, planner) + `arena/walt_play.py`, spec `walt`; 17 tests; trick-1 decision 0.5 s (k0 n40) / 6 s (k1 default) in pure Python; 8/8 vs random.
**Updated:** [[the-wall-biography]] — the 2026-10-09 chapter: the project's only truth source was a perfect-information value, so every oracle-derived student had a flat gradient toward exactly what E[Q] lacks; the two wins (realized-outcome bidder, exact info-set walt) were the two non-oracle labels. The dream arrived elsewhere: Plunge, played by the family daily.
**Pending:** paired blocks `walt` vs `lens:ev` (k0 n40 ×32, k1 ×16) running at this entry.
**Doctrine:** this wiki is a finished book; live frontiers (texas-42, plunge) keep a notebook and frozen dated papers, never a frontier wiki.

## [2026-10-11 | 7c31bbf9 | Zeb: the 250,000-deal pour (4.34M positions, four overnight chunks poured by the small net) — imitation improves (regret 0.38 → 0.26), the arena does not (+0.11 / +0.13 vs the champion); the data lever stops at parity]

[[scenario-player]] § The 250,000-deal pour; `field_train` takes several pours; dataset jasonyandell/texas-42-zeb-pour-200k (CC0). Champion unchanged.

## [2026-10-10 | 99e8ec32 | Zeb: the 50,000-deal pour (864,604 positions) and the field net at parity — +0.11 [−0.20, +0.40] / +0.06 [−0.25, +0.38] vs the champion; the name reclaimed]

[[scenario-player]] § The 50,000-deal run — and the name; [[zeb]] name note; dataset jasonyandell/texas-42-zeb-pour (CC0).

## [2026-10-10 | f533cb7a | the field net's two targets: faithful pmake BCE −0.46 [−0.76, −0.15], margin −0.01 [−0.31, +0.30]; bid one-hot (field-v2); MLX path]

[[scenario-player]] "The net in the field" § Two targets; `scenario/field_train.py` `--target`, `--device mlx`.

## [2026-10-10 | 882b36fe | the net in the field, graded on the make re-pour: −0.16 [−0.48, +0.14] vs the champion at a quarter of the cost — a cheaper equal; the τ-units bug]

[[scenario-player]] "The net in the field" § The make run; `scenario/field_train.py` target read off the margin splat (#107).

## [2026-10-10 | scenario-player | the net in the field: rung −1 as a learned integer policy (design + smoke)]

[[scenario-player]] "The net in the field": `scenario/field.py`, `field.rs`, `field_train.py`, arena `F=`; referee ↔ core bit-identical. Smoke only; the real run waits for the #107 `make` re-pour.

## [2026-10-10 | 867b2ed6 | leaves keep the margin under every utility (#107): the utility shapes the plan, the splat keeps the margin]

`scenario/planner.py` `_trace`, `scenario/core/src/planner.rs` `trace` (bit-identical), `atlas.in_plan_units`; see [[scenario-player]] § Leaves keep the margin. Re-pour under `make` in flight.

## [2026-10-10 | 567a8b9a | the pour published: jasonyandell/texas-42-walt-pour on Hugging Face, CC0, 5,000-deal train + 200-deal validation]

`scenario/hf.py` (positions / splats / deals Parquet + raw npz + card); see [[scenario-player]] § Published.

## [2026-10-10 | 3ecf46db | the pour: Walt self-play in waves, every legal move's whole splat kept — the advantage dataset]

`scenario/atlas.py`: `play_waves`, `pour`, save/load, `advantages`,
`paired_advantages`, `success_set`, `holding_predictors`, `calibration`; CLI.
117 tests. Feeds advantage-weighted policy training (GRPO-shaped, group =
legal moves) and #94-style pattern mining. See [[scenario-player]].

## [2026-10-10 | scenario-player | the floor's dividend: `k1,n512,m8,f=16` beats the old champion +0.56 [+0.26, +0.86], 384 mirrored games; honest plan is the arena default]

Compute saved by not searching a clairvoyant tail, spent on root worlds
(160 → 512), buys +0.56 marks/game at power (made 38.2% vs 33.1%). Floor 16
alone was a null (+0.13). `walt:k1,…` now defaults to `f=16`. See
[[scenario-player]].

## [2026-10-10 | 1406fdae | the cell floor lands: calibrated forecast (+10.4/35% vs real +11.5/34%), play a null leaning positive (+0.13 [−0.20, +0.45]) at under half the nodes]

`Rung(n, horizon, floor=m)`, arena `f=<m>`; below the root a cell thinner
than m hands the viewer's move to the rung below (resampling inside the
plan). Floor 8+ ≡ all interior decisions handed down. Floor 1 unchanged to
the bit; 104 tests. What-must-be-true receipt on the trick-5 hinge (per-world
paired outcomes → "6-1 makes iff partner holds the 6-6"). See [[scenario-player]].

## [2026-10-11 | scenario-player | a live bidder graded against Plunge's frozen bid book: 4,680 panels, |Δpmake| 0.052 vs the book's own sd 0.066, calibrated through the middle, 3–5 pp bold at the top; seven declarations in 0.2–1.0 s]

[[scenario-player]] § A live bidder, graded against Plunge's book. Scripts in `scratch/bid/`. Not a deployment.

## [2026-10-11 | 00a51f24 | Zeb, the package: @jasonyandell/zeb 0.1.0 — the cheap player in WebAssembly, bit-identical to the referee on 34 positions, 207 KB, 0.3 s for seven declarations; scenario/core a plain Rust library (rules derived in Rust, net as one blob, pyo3 behind a feature); release workflow via trusted publishing]

[[scenario-player]] § Zeb, the package. `zeb/README.md` is the user's document. Built and cold-reviewed by two Opus agents; the review's two should-fix items and nits all landed.

## [2026-10-11 | scenario/viz | the splat visualizer: a pour in the browser — each legal move's splat per planned play, means-only strip, the real ending through every forecast, the hand as a ridgeline; exporter + 5 tests; 79 KB sample]

[[splat-visualizer]] (new); [[scenario-player]] § The splats, drawn. Successor to [[eq-browser-visualizers]].

## [2026-10-12 | scenario/viz | what must be true, in the browser: pick a region of a move's splat, see the holdings that explain it; condition the position on up to three holdings; per-world sample (687 KB); zoom + touch stepping]

[[splat-visualizer]] § 2026-10-12. Reads `holding_predictors` / `makes` per world ([[scenario-player]] § What must be true).

## [2026-10-12 | cb95168e | Research night: does Zeb find the optimal move in finite time?]

Seven agents (theory, Lean, counter lab, empirical, floor, an independent Fable
session, a Fable critic). Proved: exact Walt with the field's posterior is an O1 best
response in finite time; the fixed-belief ladder settles by the 24th application
(Lean, `scenario/lean/`, 15 theorems, no sorry); coherent beliefs cycle. Measured:
the belief gap is +0.028 marks/hand against a net table; Zeb is a one-step rollout
of its net after the root; floor-off-when-exact is correct and null. Pages:
[[research-night-2026-10-12]], sources [[research-night-2026-10-12-sources]]; hub
[[scenario-player]] gets a dated paragraph.

## [2026-10-12 | field_train | the field net is graded by regret under the splat's q, not agreement (#109): shipped 250k net 0.0064 make probability per decision, n = 714]

[[scenario-player]] § The net is scored by regret. Source: [[research-night-2026-10-12]] critic §3.2, §4e.

## [2026-10-12 | scenario/core | the convention overlay (Config.convention, arena c=name:S|R|SR): sender + rule-only reader for C1, C2 (two readings), C3; default off; sender prices on 250k deals]

[[scenario-player]] § A convention overlay. Zeb unchanged; price table `scratch/book/wave1/overlay-price.md`.

## [2026-10-12 | scenario/core | the posterior sampled in the core (Config.draw, arena d=posterior): +0.026 ± 0.003 marks/hand vs a table of nets, 22,000 paired deals (#111)]

[[scenario-player]] § The posterior, sampled in the core. Default uniform; Zeb unchanged.

## [2026-10-12 | scratch/endgames-o2 | O2 beats the O1 fixed point on real three-trick endgames: +0.027 [+0.022, +0.033] margin vs the Walt partnership map, half of it a convention on reached sets (#113)]

[[endgames-o2-vs-o1-2026-10-12]]; report [[endgames-o2-vs-o1-2026-10-12-report]]. The first nonzero O2 − O1 number; the partnership operator is the next referent.

## [2026-10-12 | scenario/core | a stochastic field F_σ (field_eps, arena E=), default off, and the exact field likelihood: real deal at the 71st percentile, median ESS 8–16 of 512 mid-hand (#108)]

[[scenario-player]] § A stochastic field. Prerequisite for #111.

## [2026-10-12 | scenario/core | the sample seed no longer mixes the rung: the sampled ladder iterates one operator, as the Lean theorem assumes (#112)]

[[scenario-player]] § The seed no longer mixes the rung. Bytes moved, not distribution. Witness: [[research-night-2026-10-12-sources]] (11-lean).

## [2026-10-12 | scenario/core | the floor guards only a sample: an enumerated fiber is never floored, the only behavior in both engines; Zeb 0.2.0 (#110)]

[[scenario-player]] § The floor guards only a sample. Null in marks; correctness. Report: [[research-night-2026-10-12-sources]] (14-floor).

## [2026-10-12 | scenario/hf | generated data goes to Hugging Face: the 250k Zeb pour whole, the day's research artifacts, the playbook]

[[publish-data-to-huggingface]] (new); [[scenario-player]] links texas-42-zeb-pour-250k and texas-42-zeb-research-2026-10; CLAUDE.md hard rule. `scenario.hf` ships field nets, titles, notes; splits may differ in the net.

## [2026-10-12 | scratch/book | the book graded with the honest tools: rules priced on the pour, bid book 25/30, three odds corrected, conventions null in S/R/SR arms (handoff −0.013 sender, reading +0.000)]

[[book-study-2026-10-12]] (new); [[scenario-player]] § A convention overlay (arena verdicts); [[w42]] (dated paragraph). Data: the research archive's `book/wave1/`, `book/wave2/`. Follow-ups #118.

## [2026-10-12 | scratch/faceoff | the book face-off (#119): at the same gates the oracle's E[Q] n=10 picks the book's tile more often than Zeb (56.4% vs 51.5%), the field net more still; "Zeb and the book agree" corrected to "the book's tile is cheap under Zeb's plan"; the oracle-era verdicts agree in sign where they overlap]

[[book-study-2026-10-12]] § The face-off (new section; summary bullets corrected); [[w42]] paragraph corrected; CLAUDE.md player bullet. Regret under Zeb's q separates strong from weak; book agreement barely does. Ties: 17.6% of gated rows dead (#120). Stronger-Zeb re-plan still running.

## [2026-10-12 | scratch/faceoff | face-off closed: the four "contradicts" verdicts survive a k1,n2048 re-plan (prices unchanged, 91–97% survive); dead rows revived at a live bid put Zeb level with the oracle on the book (55.1% vs 56.4%); the book is the authority on reasoning, a counterexample is the standard for siding against it (#121)]

[[book-study-2026-10-12]] § The face-off (re-plan table, "what agreement should mean"). Data: research archive `book/faceoff/`. #119 closed; #120, #121 open.

## [2026-10-12 | silas | Silas: the relational query and policy language moved from texas-42, renamed, over a Physics boundary; exact numbers with authority labels; the 84 hand at exactly 33/95]

**Added:** [[silas]] (entity); `silas/` crate (54 tests). **Updated:** CLAUDE.md project bullet; index-entities.
**Ruling:** off-suit plays tie at the bottom of the trick key (texas-42 lean `Declaration.key`), not by pip.

## [2026-10-13 | silas | Silas on Zeb's rules: ZebPhysics over Rules + Fiber, differentially tested against Straight42 (no disagreement); Python bindings in scenario_core; legal_plays keyed by the led tile]

**Updated:** [[silas]] (§ On Zeb's rules, Next). Code: `scenario/core/src/physics.rs`, `python_silas.rs`, `tests/silas_physics.rs`; `scenario/silas.py`, `scenario/tests/test_silas.py`.
**Flag:** the hub must reinstall the core wheel (`python -m pip install ./scenario/core`): maturin now builds with `silas`.

## [2026-10-13 | silas | the book, rule by rule: 21 gates as Silas policies on the book's own deals; at least 10 of 21 Python gates misread the book; ten gaps filed]

**Updated:** [[silas]] § The book, rule by rule; [[book-study-2026-10-12]] (the per-rule prices are the gates', not the book's). Also landed: Silas on Zeb's rules (`ZebPhysics`, differential test, Python bindings).
**Issues opened:** #126–#135 (`silas` label), the gaps in `silas/GAPS.md`.

## [2026-10-13 | 0c5d7f66 | Silas slice 3: the record in the frame, `none`, ten record predicates; 20 of 21 book rules encode their gate, at every seating]

**Updated:** [[silas]] § The book, rule by rule, § On Zeb's rules. Code: `silas/` (frame, eval, registry, policy), `silas/GAPS.md` (Closed: #126, #127, #129, #131, #133).

## [2026-10-13 | scratch/silas-reprice | the book's rules as Silas policies, priced on the whole 250k pour: 17 of 21 fire exactly where their gates do; C22 as the book's rule sides more (+0.58, 5% against); C15 and C2 re-measured weak]

**Updated:** [[book-study-2026-10-12]] § The book's rules as Silas policies (fidelity and price tables; verdict lines for C2, C15, C22 corrected in place); [[w42]], `index-experiments.md` (sides with 8 rules).

## [2026-10-13 | scenario/reason | Zeb's reason report (#124): the plan's line in both engines, opt-in and bit-identical; the separating facts as Silas queries with a noise bar; the 84's reason found by search at 33/95]

**Updated:** [[scenario-player]] § The reason report. Code: `scenario/reason.py`, `Walt.analyze(line=True)` / `core::planner::analyze_line`, `SilasBelief.condition_likelihood`. Worked examples: `scratch/reason/`.

## [2026-10-13 | src/multiplayer | system authority only from the server: a client's forged `meta.authority` is refused; the auto-execute loop runs `executeSystemAction` (#96)]

**Updated:** [[multiplayer-pattern]] § Capability system (two authorization paths; `resolveSessionForAction` retired).

## [2026-10-13 | d83c7b1d | Silas engineering pass: a policy is a function of the frame, one frame with derived views, physics as tables with the fiber Silas's own, the contract's kind and stake, authority a lattice; the book prelude; the `silas` command]

**Updated:** [[silas]] § The engineering pass; `silas/README.md` (§ Semantics, the denotation written down); `silas/GAPS.md` § Closed. Zeb: `ZebPhysics` a table provider, its own rules under differential test. Pins: `silas/tests/book_snapshot.rs`.

## [2026-10-13 | silas | the book's rules as the book means them: fourteen policies in `examples/book/`, the 21 gates moved to `examples/book/gates/`; every catalogued mis-encoding tested on the book's own positions, gate failing and rule passing]

[[silas]] § The book, rule by rule (rewritten: the rule table); `silas/GAPS.md` (gap 3 down to the donation lead, gap 5's "what sets" closed for one called tile, three self-contradictions recorded).

## [2026-10-13 | scratch/book-reprice | the book's 14 rules as the book means them priced on the whole 250k pour: Zeb sides with 3, prices against 2 (dead double, trump set's feed: each fired where a condition the book states fails); only 3 of 21 gates were the book's rule]

**Updated:** [[book-study-2026-10-12]] § The book's rules as the book means them (fidelity, prices, worked reasons; summary verdicts corrected in place); [[w42]], [[silas]] § Where it sits, `index-experiments.md`, `CLAUDE.md`.

## [2026-10-13 | scratch/book-reprice-fix | the dead double and the trump set's feed fixed to the book's conditions and re-priced on the whole pour: neither prices against now; Zeb 54% vs 40% (0.23), no relation on 3, against none]

**Updated:** [[book-study-2026-10-12]] § The book's rules as the book means them (two price rows, two rule rows, the reading); [[w42]], [[silas]] (rule table, Where it sits), `index-experiments.md`, `CLAUDE.md`; `silas/lib/book.silas` (`can-take-it`, `may-yet-trump`).

## [2026-10-13 | scenario/reason | the reason report's space grown (position facts, count at risk, the prelude's nouns, every two facts joined) with coverage and a threshold and chance level set before looking: a reason for 32 of 44 face-off prices, none for 12; C12B's recurring reason, the guard of the missing trump, is a condition the book's rule omits]

**Updated:** [[scenario-player]] § The reason report (the grown space, the threshold, results by rule) and the parts table; [[book-study-2026-10-12]] § Worked reasons (three of six clear the chance level); [[silas]] § Where it sits. Outputs: `scratch/reason-v2/`.

## [2026-10-13 | silas | solved outcomes: `(lay-down)`, `(certain-make)`, `(certain-set)` exact or refused, `(dd-make)` the double-dummy bound above them; the book's lay-down rule stated, Hands 21 and 22 certain, Hand 26's "cannot be set" false for the bidder alone though double dummy makes in all 756,756 worlds]

[[silas]] § Solved outcomes (new); `silas/README.md` § Solved outcomes; `silas/GAPS.md` (gaps 8 and 9: the side's guarantee, outcomes other than the contract).

## [2026-10-13 | silas | the repaired book, first two rules (#121): C12B's guard of the second trump as a query (194/285 at every hand of the shape, so no policy), C10's off permission withdrawn by the partner's-ruff probability (never over 1/2); counterexample deals both ways, double-dummy; C10 re-priced +0.16 → +0.48]

**Updated:** [[book-study-2026-10-12]] § The repaired book (new); `silas/examples/book/repaired/` (new), `silas/tests/book_repaired.rs`; `silas/README.md` § Examples. Outputs: `scratch/repaired/`.

## [2026-10-13 | silas | cross-game slice 1: the match frame (points to 250, marks to seven, the settlement under both and both readings of a set 84), checked match-win values and the score-grid programme, and `(dominates ...)` exact over the hand's 43 outcomes; the last mark's 42-over-84 decided under both scorings]

[[silas]] § The match and field-free comparison (new); `silas/README.md` § The match; `silas/GAPS.md` gap 2 narrowed (cluster F closed, B's three dominance rows and A's contract half stated, G re-tagged); `silas/examples/book/cross-game/`.

## [2026-10-13 | scripts/check | one front door for every suite (`scripts/check`, `--fast`); the log merges without conflict and rotates only on main; the archive restored from a bad merge (210 entries)]

**Updated:** `wiki/AGENTS.md` § Log format and Lint (branches never rotate; `scripts/wiki_log_rotate.py` on main; LG02, LG03); `CLAUDE.md` § Quality gates; [[log-archive]] restored.

## [2026-10-13 | fae0495a | silas perf: the time was CPU defects, not a GPU gap — fiber count over reachable states, allocation-free clause evaluation (re-price 12 → 4.5 µs/call), debug test profile at opt-level 1 (killed at 300 s → 34 s); exact MPS world counting 450 ms against Silas's 2.2 ms, so no GPU path]

**Touched pages:** [[silas]]

## [2026-10-13 | 8d42bf70 | silas short forms (inferred roles; optional out, pattern, fallback; and/or/not; `(play x)`) read to the identical core, pinned for every file; lint warnings and `silas coverage` for rules that never fire; book rules, prelude and examples rewritten (−453 lines), gates kept explicit]

**Touched pages:** [[silas]]

## [2026-10-13 | 9f40de95 | silas cross-game slice 2: the auction in the record (contract derived, legality held to the arena and the engine), bidding and declaring in policies; bid-only-enough is the arena's HeuristicBidder on every hand; risk-budget's exact opening histogram (54.7% pass)]

**Touched pages:** [[silas]] § The match and field-free comparison. `silas/README.md` § The auction; `silas/docs/cross-game.md` § 4, Slice 2 as built; `silas/GAPS.md` gaps 2 and 4 narrowed (#134 now needs only #128).

## [2026-10-13 | d3524ec1 | silas book, second batch: 71 of the 86 encodable-now catalog rows written down and asked at the book's own positions; four new rules (follow-low, take-the-trick, follow-with-the-off, defend-the-84), the setter's throwaways, frame-fact queries, seven odds; pounce and bidders-plan repaired against the book's hands]

**Touched pages:** [[silas]] § The book, second batch; [[book-study-2026-10-12]] (the re-price predates the repairs). `silas/GAPS.md` (the book against itself; gaps 1, 5, 7), `silas/README.md` § The book prelude, § Examples; `silas/examples/book/odds/README.md`.

## [2026-10-13 | 9f371174 | silas: the five trump-set rules are rare, not mis-guarded (#141)]
- [[silas]]: the book narrates three trump sets (Hands 32, 34, 35) and no position where the rules apply; over 3,000 random deals the three ruffs never fire (29 frames reach the ruff, one holds a trump), the feed fires 3 times and the lead 41; the pour fires the ruffs at 328 of 4,343,426 positions ([[book-study-2026-10-12]]).
- By population (sampled, 3,000 contracts each, `scratch/study141.rs`; the optimists and the marginal 30 are Silas bid policies, the sim is Rust): a ruff rule answers in 0 games under `bid-only-enough`, `risk-budget` and a marginal 30 (risk 13-14), 30 and 61 under an optimist on the top two tiles of two and of three suits; without the second-trump clause 25, 13, 18 and 146, 250.
- Added: positive pins for the last-seat ruff and the lead, a pin that the book's trump sets reach the ruff with no trump, and the coverage counts (`silas/tests/book_rules.rs`, `cli.rs`); README § Diagnostics corrected ("never fire" held only at 100 deals).

## [2026-10-13 | fd78c782 | silas aggregate (#135): card, points and (<= a b), three-valued by intervals; the bid rules rewritten with it, every call and declaration pinned equal on all 1,184,040 hands (risk-budget 150 → 20 µs); the crisis keeps the double with the most tiles out]

**Touched pages:** [[silas]] § The aggregate. `silas/README.md` § Semantics, Short forms, The auction; `silas/GAPS.md` gap 5 closed for what is built; `silas/docs/cross-game.md` § 4, Slice 2 as built (amendment).

## [2026-10-13 | 413e5b9d | silas reads the bid as evidence (#134; #128 for the auction): a belief conditioned on named seats' calls under their bidding policies, counted exactly, exact_given the policies; C12B's 194/285 moves a point either way, Hand 29's partner puts the 4-4 with the 30-bidder at 6003/8669]

**Touched pages:** [[silas]] § The bid as evidence. `silas/README.md` § The auction as evidence, The `silas` command; `silas/GAPS.md` gaps 1 and 4 narrowed; `silas/docs/cross-game.md` § 4 (amendment).

## [2026-10-13 | 2442dcb0 | the private source adjudications carried into the book fixture: Hands 24, 26, 31, 32, 33, 34 read as adjudicated; EX-11's 53% is 43/81 on the book's model; Hand 28's 1-1 premise, not the sum, fails]

**Touched pages:** [[silas]] (`silas/examples/book/hands.json`, `leads.md`, `setter-leads.silas`; `tests/book_fixture.rs`, `tests/book_leads.rs` comments). No pinned value changed; the book tests pass.

## [2026-10-13 | aefa35be | worlds never compress: endgame equivalence census ported from origin/worktree-equiv-census (aca3dacb, c3e1374c)]

**Touched pages:** [[scenario-player]] [[silas]]
**Added:** [[endgame-equivalence-census]]

## [2026-10-13 | 49392914 | silas reads the plays as evidence (#128 for the play): consistent likelihood by default, uniform on request, counted exactly; S-0140-e's "you know" is 2/15 from the seat and 1 read under protect-the-count; C21's bait under crisis is 91/167, not certainty]

**Touched pages:** [[silas]] § The plays as evidence. `silas/README.md` § Semantics, The record as evidence, The `silas` command; `silas/GAPS.md` gap 1 narrowed again (a rule acting on a reading remains).

## [2026-10-13 | 26f91c07 | Hand 26 "cannot be set" reconciled (#143): the setting deal is a world of the same position, after trick 2; the claims differ in the partner's play, not the position]

**Touched pages:** [[silas]] (`silas/GAPS.md` 8, `examples/book/cannot-be-set.silas`; `tests/outcome.rs` pins both numbers: the bidder's side 36 at double-dummy play, 31 with the 3-2 kept). No claim retracted; the position is now stated.

## [2026-10-13 | 2fe46194 | the TS engine no longer caps mark bids at four (#142): the enumerator's bound was a literal, the validator and the rules page already let one-mark steps run on; the 834-prefix fixture now agrees on five marks too]

**Touched pages:** [[silas]] (the auction's legality line; `silas/README.md`, `tests/auction.rs`). Engine: `src/game/core/rules.ts` (`highestNamableMarks`), `layers/base.ts`, URL codes for 4 and 5 marks; `src/tests/rules/bidding/mark-bid-ceiling.test.ts`. No config or variant: the cap was a bug.

## [2026-10-13 | scratch/book-reprice-3 | the book's 18 rules as the book means them re-priced on the whole pour at current main, same method and bands: Zeb's pick is the book's move at 56% vs a 43% random floor (0.24); sides with 3, weak on 9, no relation on 2, between on 3, against none]

**Updated:** [[book-study-2026-10-12]] § The book's rules as the book means them (fidelity, prices, carriers, reading; summary verdicts in place); [[w42]], [[silas]], `index-experiments.md`, `CLAUDE.md`. Data: `book/book-reprice-3/` in `jasonyandell/texas-42-zeb-research-2026-10` with a SHA256SUMS manifest.

## [2026-10-13 | scratch/book-h2h | the book player against Zeb: the 18 rules as a Silas stack lose −1.88 marks/game with Zeb's tile where no rule fires; each departure from Zeb rolled out, −0.051 marks, +0.036 over chance, no rule gains]
**Added:** [[book-head-to-head-2026-10-13]] (pre-registered; data at texas-42-zeb-research-2026-10 `book/head-to-head/`).
**Updated:** [[book-study-2026-10-12]] (§ The book at the table), [[scenario-player]] (the book player; marks bids planned as 42), index-experiments.
**Code:** `arena/book_play.py` (book play, `SilasBidder`), `SilasPolicy.bid`/`declare` in `scenario/core`.

## [2026-10-13 | 64b3db69 | the metasplat: Zeb's splat against the book's at every live firing, nine shapes fixed before counting; 44% of departures a make edge (27% dominant, 3% safer tail at a lower mean), 45% even make, 11% ties]

**Added:** [[metasplat-2026-10-13]] (`scenario/metasplat.py`, `reason.explain`, the page's book view). **Updated:** [[book-study-2026-10-12]] § Finer than a price, [[splat-visualizer]] § Book against Zeb, `index-experiments.md`. Data: `book/metasplat/` in `jasonyandell/texas-42-zeb-research-2026-10` with a SHA256SUMS manifest.

## [2026-10-13 | 9f14a106 | searching over splats: what is sound, what is tractable (dominance, admissible heuristics, lump bounds; probe at tricks 2-4)]

**Added:** [[splat-search-bounds]]. **Updated:** [[scenario-player]], [[metasplat-2026-10-13]], [[splat-visualizer]], `index-topics.md`.

## [2026-10-13 | 53294297 | lumps by a hidden tile: 96.5% robust beyond the bar, the 5-5 the tile most worth knowing (0.39 pp of make beyond the null), restricted choice exact in Silas]

**Added:** [[lumps-voi-2026-10-13]] (`scenario/lumps_voi.py`). **Updated:** [[metasplat-2026-10-13]], [[scenario-player]], `index-experiments.md`. Data: `zeb/lumps-voi/` in `jasonyandell/texas-42-zeb-research-2026-10` with a SHA256SUMS manifest.

## [2026-10-13 | 0241f66f | the strategy-fusion fence: every clairvoyant solver fenced by one grep token, renamed to warn, Silas's gated behind a cargo feature and refused in policies, a guard test; information-state solving welcome]

**Added:** [[strategy-fusion-fence]] (the ruling, the inventory, the sanctioned uses). **Updated:** [[silas]], [[the-wall]], [[splat-search-bounds]], [[strategy-fusion]], [[intermediate-ai]], `index-topics.md`, `CLAUDE.md` (Hard rules). Guard: `src/tests/architecture/strategy-fusion-fence.test.ts`.

## [2026-10-14 | 07abdbbf | make, then margin: Zeb's exact ties broken by the plan's margin (#120); marks null, +4.5 points a hand, book agreement 52.2% → 54.3%]

**Added:** [[tie-margin-2026-10-14]] (`Config.tie`, arena `t=margin`, default off). **Updated:** [[scenario-player]], `index-experiments.md`. Data: `zeb/tie-margin/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS.

## [2026-10-14 | 902786f5 | the book against Zeb, investigated: the method holds, 44% of the loss is the encoding, the book loses its own game (points to 250) but wins it as Zeb's tie-break (53%, replicated); readers of plays change nothing]

**Added:** [[book-investigation-2026-10-14]] (pre-registered; data at texas-42-zeb-research-2026-10 `book/investigation/`).
**Updated:** [[book-head-to-head-2026-10-13]] (corrected in place: the chance baseline, the forecast, the per-rule ranking, block c, b-rb's one gaining rule, the concentration list), [[book-study-2026-10-12]] § The book at the table, [[scenario-player]], index-experiments.
**Code:** `arena/engine.py` `points_to_win` and `arena/auction.py` `settle_points` (the book's game), `arena/book_play.py` `ties=union` and `w<eps>`, `SilasPolicy.bid`/`declare` take the match's scoring; the reading Zeb of 3262eea0 merged.
**Issues:** #146 (the encoding's repairs), #147 (a reader by the book's policies).

## [2026-10-14 | 5ee71159 | Zeb reads the other seats' plays: consistent and uniform likelihoods both null in marks, restricted choice +0.10 [−0.15, +0.36]]

**Added:** [[reads-plays-2026-10-13]] (`Config.reading`, `scenario/reads_plays.py`). **Updated:** [[scenario-player]], [[lumps-voi-2026-10-13]], `index-experiments.md`. Data: `zeb/reads-plays/` in `jasonyandell/texas-42-zeb-research-2026-10` with a SHA256SUMS manifest.

## [2026-10-14 | 492fef99 | constellations resurrected as Zeb's late-hand table: a 0.5 µs form in the core, exact under a structural field, not under the net; the late-hand ladder settles by level 3]

**Added:** [[constellations-2026-10-14]]. **Touched pages:** [[scenario-player]] [[endgame-equivalence-census]]. Code: `scenario/core/src/constellation.rs`, `scenario/constellation.py`, `field_train` warm start. Outputs: `jasonyandell/texas-42-zeb-research-2026-10` `zeb/constellations/`.

## [2026-10-14 | e94f857f | Silas ergonomics, round 2: a suit's face order before the declaration, least/most, coverage over a bidding policy's contracts with a stated play model]

**Updated:** [[silas]] (§ Ergonomics, round 2), `silas/README.md`, `silas/GAPS.md`. **Added:** `silas/examples/populations/` (#141's bidders and play model, one command instead of Rust).

## [2026-10-14 | b0e90912 | brainstorm notes ledger: "Results so far" are ours, the +0.111 is not (+0.11 marks/game, CI includes zero); demon labels/critics fenced; criticality pilot; next: an endgame exploiter against Zeb]

**Added:** [[topics/brainstorm-2026-10-14-ledger|brainstorm-2026-10-14-ledger]] (claim-by-claim ledger, assessments of the exploiter and fusion-free AlphaZero, criticality histogram on two pours, one pre-registered recommendation). **Updated:** `index-topics.md`, [[strategy-fusion-fence]] (link). Cross-game lab cited from `~/code/plunge-walt-bridge/lab/`.

## [2026-10-14 | d7db9e36 | an exploiter against Zeb on three-trick endgames (#77): G = +0.50 [+0.42, +0.58] margin, neither sturdy nor shown exploitable; half is lowest-id ties after the contract is decided; +0.004 in contract probability]

**Added:** [[exploiter-endgames-2026-10-14]] (pre-registered at d7db9e36). **Updated:** [[scenario-player]], [[brainstorm-2026-10-14-ledger]], `index-experiments.md`. Code: `scenario/exploiter.py`, `scenario/tests/test_exploiter.py`. Outputs: `jasonyandell/texas-42-zeb-research-2026-10` `zeb/exploiter/`.

## [2026-10-14 | 0dab46ff | the book's encoding repaired (#146): ten rules back inside their headers; block b re-measured −1.41 marks/game (+0.47 [+0.33, +0.62]), 38.4% to 250]

**Updated:** [[book-investigation-2026-10-14]] (§ After the repairs: pre-registration, results), [[silas]] (§ The encoding's repairs), `silas/GAPS.md` (§ The book's silences). Twelve core pins moved (`silas/tests/core_pins.rs`). Data: `book/encoding-repairs/` on the research repo.

## [2026-10-14 | 153a5d0c | the book's own table (#147): opponents who read the book player by the book change nothing for it (−0.04 [−0.27, +0.19] marks/game); plain Zeb beats such a reader +0.50 [+0.26, +0.74]]

**Added:** [[book-reads-by-the-book-2026-10-14]] (pre-registered at 153a5d0c). **Updated:** [[book-investigation-2026-10-14]], [[scenario-player]], `index-experiments.md`. Code: `arena/book_read.py` (`bookread:`), `arena/test_book_read.py`, the batch belief seam in `scenario/compiled.py`. Data: `book/reads-by-the-book/` on the research repo.

## [2026-10-14 | f1ec6d67 | the exploiter against make-then-margin Zeb (#77 × #120): G +0.50 → +0.29 [+0.24, +0.34], paired drop +0.21 [+0.14, +0.28], contract exploit unchanged; two-rung +4.1 points/hand, marks unsettled]

**Updated:** [[exploiter-endgames-2026-10-14]] (§ Cross-check results and pre-registrations), [[tie-margin-2026-10-14]] (§ Recommendation, Caveats). Code: `scenario/exploiter.py` (`--tie`, `compare`). Data: `zeb/exploiter-margin/` on the research repo.

## [2026-10-14 | 7188cd90 | the reading softened (#145): no fallbacks; +0.23 marks/game at a net table, +0.30 / +0.29 against Zeb; restricted choice null]

**Added:** [[reads-plays-soft-2026-10-14]] (`Reading.eps`, `scenario/reads_soft.py`). **Updated:** [[scenario-player]], [[reads-plays-2026-10-13]], [[lumps-voi-2026-10-13]], `index-experiments.md`. Data: `zeb/reads-plays-soft/` in `jasonyandell/texas-42-zeb-research-2026-10`.

## [2026-10-14 | c9852cf6 | the soft reading's replication against Zeb (#145): consistent +0.12 [−0.02, +0.27] fails its registered bar; uniform +0.23 holds; cost ≤1.7× plain]

**Updated:** [[reads-plays-soft-2026-10-14]] (§ Replication: pre-registration, results, ε sweep, cost), [[scenario-player]], [[reads-plays-2026-10-13]], [[lumps-voi-2026-10-13]], `index-experiments.md`. Data: `zeb/reads-plays-soft-rep/` in `jasonyandell/texas-42-zeb-research-2026-10`.

## [2026-10-14 | 16964d90 | silas: functions are numbers (#144): (to-set), (bid), (least-raise) in comparisons; bid-only-enough one rule, lead-sets one sum; equal on all 1,184,040 hands; risk-budget waits on #148]

**Updated:** [[silas]] (§ Functions as numbers), `silas/README.md` (§ Semantics, Short forms, The auction), `silas/GAPS.md` (§ Closed). Thirteen core pins moved (`silas/tests/core_pins.rs`). Tests: `silas/tests/functions.rs`, `silas/tests/bidding.rs`.

## [2026-10-14 | 501a086a | make-then-margin within a near-tie band (#120 follow-up): δ* = 0.01 misses both bars against exact ties (49.1% [47.7, 50.4] to 250; marks +0.02 [−0.050, +0.086]); A/A exact; δ = 0.02 53.4% exploratory]

**Added:** [[tie-band-2026-10-14]] (pre-registered at 501a086a; `Config.tie_band`, `Tie::Margin { band }`, arena `t=margin:<band>`, default 0). **Updated:** [[tie-margin-2026-10-14]], [[scenario-player]], `index-experiments.md`. Data: `zeb/tie-band/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS.

## [2026-10-14 | 78bbad51 | silas: the computed call (#148): (bid (- 42 (risk t))); risk-budget's thirteen levels one rule, equal on all 1,184,040 hands at every least raise; (- a b), number definitions]

**Updated:** [[silas]] (§ The computed call), `silas/README.md` (§ Queries, Semantics, The auction), `silas/GAPS.md` (§ Closed). One core pin moved, `risk` added, `less-at-risk` removed (`silas/tests/core_pins.rs`). Tests: `silas/tests/computed.rs`, `silas/tests/bidding.rs`.

## [2026-10-14 | 9b5f4dd1 | the farmboy field as Zeb's play field (field_eps = 0.2, #108, ledger row A): null, −0.03 [−0.11, +0.06] marks/game vs deployed Zeb over 1,536 games; 49.2% [47.0, 51.4] to 250; A/A exact; no drops]

**Added:** [[field-eps-play-2026-10-14]] (pre-registered at 9b5f4dd1). **Updated:** [[scenario-player]] (§ A stochastic field), [[brainstorm-2026-10-14-ledger]] (row A, runner-up), `index-experiments.md`. Data: `zeb/field-eps-play/` on the research repo.

## [2026-10-14 | 4e98280e | the soft reading's second replication against Zeb (#145): uniform primary +0.37 [+0.24, +0.51] on 318 fresh pairs passes its registered bar; A/A −0.00; games to 250 0.531, null; one batch dropped]

**Updated:** [[reads-plays-soft-2026-10-14]] (§ Replication 2: pre-registration, results, load, winner's curse), [[scenario-player]], `index-experiments.md`. Code: `scenario/reads_soft.py` (`REPLICATION_2`, `replicate --primary`). Data: `zeb/reads-plays-soft-rep2/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS.

## [2026-10-14 | e45238fc | the tie band's registered replication (#120 follow-up): δ = 0.02 against exact-tie margin fails both bars (51.4% [49.9, 52.9] to 250; marks −0.01 [−0.085, +0.075]); A/A exact; no drops; the band is closed]

**Updated:** [[tie-band-2026-10-14]] (§ Replication, pre-registered at e45238fc; § Summary), [[scenario-player]], `index-experiments.md`. Data: `zeb/tie-band-rep/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS.

## [2026-10-14 | 1cbb8417 | the tournament: production Walt, Zeb 0.1.0/0.2.0 and fenced E[Q] n=10 on a Bradley–Terry ladder; append-only records on HF, one commit per faceoff; concurrent writers and kill-resume tested; first round 9 faceoffs]

**Added:** [[tournament]], `tournament/`, the `py-tournament` check suite, dataset `jasonyandell/texas-42-tournament` (+ `-selftest`, the live race). **Updated:** [[scenario-player]] (§ Where it stands, Links), [[strategy-fusion-fence]] (inventory: `tournament/eq_fenced_seat.py`), `index-topics.md`. Follow-ups: #156 (cloud worker, points250, catalogue deals).

## [2026-10-14 | 132878a4 | the Book Authority: the book is the authority, our measurement the suspect; charter, eleven implicit assumptions, completion ledger, the regulars' table (#149) as the next experiment]

**Added:** [[topics/book-authority|book-authority]] (the charter, vocabulary, worked examples), [[topics/book-assumptions|book-assumptions]] (the inventory A1–A11, the ledger, the order, #149's sketch and its ≤1-min pilot). **Updated:** `CLAUDE.md` (the project today; hard rule THE BOOK IS THE AUTHORITY), `AGENTS.md`, [[w42]], [[book-study-2026-10-12]], [[book-head-to-head-2026-10-13]], [[book-investigation-2026-10-14]], [[book-reads-by-the-book-2026-10-14]] (each gains a "what our model leaves out" section; numbers unchanged), [[scenario-player]], [[silas]], [[the-wall]], the indexes. Issues: #149–#155.

## [2026-10-14 | a0656fe2 | zeb 0.3.0 built: soft uniform reading (ε 0.28, `reading: false` to turn off) + make-then-margin as defaults; pre-registered confirmation vs 0.2.0 +0.21 [+0.08, +0.34] marks/game, passes; not yet published]

**Added:** [[zeb-030-confirmation-2026-10-14]] (pre-registered at 91855dc6). **Updated:** [[scenario-player]] (§ Zeb 0.3.0, § Where it stands, the reading and tie paragraphs), `index-experiments.md`. Code: `zeb/` 0.3.0, `scenario/zeb030.py`. Data: `zeb/release-0.3.0/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS.

## [2026-10-14 | d432a216 | the regulars' table (#149): a regular who learns bidding caution within a game; interaction with a varied bidder +0.04 [−0.15, +0.22] marks/game, A/A −0.02; null; the auction in the reading's draw, both engines]

**Added:** [[regulars-table-2026-10-14]] (pre-registered at d432a216; 288 batches, none dropped). **Updated:** [[topics/book-authority|book-authority]], [[topics/book-assumptions|book-assumptions]] (A1 row, #149 result, order), [[scenario-player]], `index-experiments.md`. Code: `Situation.auction` (planner.py + core), `arena/regulars.py`, `VariedBidder`, the engine's `remembers` hook, `scenario/regulars.py`. Data: `book/regulars-table/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS.

## [2026-10-14 | 2bae0410 | the fly connectome as a 42 player: viable as a toy, not as a player; pre-registered reservoir pilot (5-5's seat, exact uniform posterior): real wiring ties or trails rewired/ER nulls, mb +1.7 [+1.0, +2.4] mnat vs rewired]

**Added:** [[topics/fly-connectome-42|fly-connectome-42]] (sources: FlyWire v783, Shiu LIF, Eon's embodied fly, FlyGM; options ranked; pre-registered at 2bae0410), `scenario/flybrain_pilot.py`. **Updated:** [[scenario-player]] (Links), `index-topics.md`, `index.md`. Data: connectome downloaded to `scratch/fly/data/` (MIT code, FlyWire CC BY 4.0), not committed.

## [2026-10-14 | adcc454c | legacy 42 bots surveyed (Win42, texas42 0.46, 42-LX, Palm42, iOS Texas 42, dead GitHub repos); first target Win42 via its author-documented protocol (#157); the GPL texas42 AI seated at the arena in a pilot (854/854 legal plays; a smoke test, not a rating)]

**Added:** [[legacy-42-bots]]. **Updated:** [[tournament]] (§ Participants, Links), `index-topics.md`. Issue: #157. Pilot code and logs in `scratch/legacy-42/` (gitignored; no third-party bytes committed).

## [2026-10-14 | cf89472b | book partners read each other by the book (#150, A2's receiving half): plays by the stack, calls by bid-only-enough; vs deployed Zeb 0.3.0 +0.10 [−0.06, +0.26] marks/game, A/A −0.05; null at this power, every sign positive]

**Added:** [[book-partners-read-2026-10-14]] (pre-registered at `cf89472b`). **Updated:** [[book-assumptions]] (A2 row, opinion, order), [[book-authority]], [[w42]] (frontier, routes, leaves-out), `index-experiments.md`. Code: `arena/book_play.py` (`read=`, shadow), `arena/book_read.py` (`seats`, `calls_weight`), `arena/walt_play.py` (`s<seed>`). Data: `book/partners-read/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS.

## [2026-10-14 | 70e2c569 | the license line: the science (engine, Walt, Silas, wiki, data) CC0, Zeb MIT; SPDX on every live code file, REUSE.toml for the rest, `reuse lint` in scripts/check; planner's mixed files CC0-1.0 AND MIT until #158]

**Added:** [[license-line]], `LICENSE` (rewritten), `REUSE.toml`, `LICENSES/`, `docs/powered-by-walt.svg`. **Updated:** [[scenario-player]] (Links), `index-decisions.md`, `CLAUDE.md` (hard rule), READMEs. Issue: #158.

## [2026-10-14 | b88c5432 | the Demon summoned: a fenced CPU PIMC player (Walt's sampler, Silas's double-dummy solve per world, 100 worlds, margin tiebreak, heuristic bidder) seated as `demon-pimc-n100-b88c5432`; 32 ms a decision; smoke round vs E[Q] n=10 11–9, +0.35 [−0.98, +1.68] marks/game over 10 pairs (close cousins), vs Walt 4–2 and Zeb 0.3.0 1–5 (3 pairs each, a smoke test)]

**Added:** [[the-demon]], `tournament/demon/` (Rust), `tournament/demon_fenced_seat.py`, `tournament/tests/test_demon.py`, the `demon` suite in `scripts/check`. **Updated:** [[strategy-fusion-fence]] (inventory, sanctioned uses, guard), [[tournament]] (participants, seating, cloud worker), [[scenario-player]], `index-topics.md`, the fence guard test (no player may reach the Demon; only its crate turns on `clairvoyant`). Records: 16 faceoffs in `jasonyandell/texas-42-tournament`.

## [2026-10-14 | desks | the standing desks: Mayor, Book, Media, Archive; blob first, link second; the links registry in the feed's db]

**Added:** [[standing-desks]].

## [2026-10-14 | 5807425c | The header audit (#153): the gates are history]

The 21 rows that stayed on a gate are listed in their rule's header or recorded as no rule's; `setter-leads` repaired at Hand 27 (a low tile that calls for a five and no ten goes last); `low-from-a-pair` learns the spare (Hand 29); the three "book against its rule" rows re-read under [[book-authority]]'s presumption, one reconciled. Ledger in [[book-assumptions]] (gate-only 21 → 0); rule table in [[silas]].

## [2026-10-14 | bf16fdfe | The book at small n (#154): the near-tie break is free at 16, 64 and 160 worlds; the book's sets cost a 16-world plan 0.21 [−0.02, 0.44] marks/game and a 160-world plan 1.10 [0.93, 1.27]]

**Added:** [[book-small-n-2026-10-14]] (pre-registered at bf16fdfe, 280 batches through `scripts/cpu-slot`, none dropped; D16 −0.01 [−0.18, +0.17], MDE 0.25; A/A −0.03), `scenario/small_n.py`; data `book/small-n/` in texas-42-zeb-research-2026-10. **Updated:** [[book-assumptions]] (A7 measured to 16 worlds; #161 the reader with no plan). Pre-registered, queued: [[deviant-field-2026-10-14]] (#152, `scenario/deviant_field.py`, 98f5d16c).

## [2026-10-14 | c9a868cb | match-aware bidding: Zeb's bidder in the arena, the 84 priced by match equity wins 53.4% [52.5, 54.3] of games vs the hand-only bidder; 51.4% [50.6, 52.2] vs the same 84 priced score-blind; A/A exact; no drops]

**Added:** [[match-aware-bidding-2026-10-14]] (pre-registered at c9a868cb, model frozen at ee2c95b7), [[match-equity]]. **Updated:** [[scenario-player]] (§ Match-aware bidding), `index-experiments.md`, `index-topics.md`. Code: `arena/zeb_bid.py`, `arena/match_equity.py` (default off). Data: `zeb/match-aware-bidding/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS. Follow-ups: #160.

## [2026-10-14 | archive | recover everything to Hugging Face: the Archive desk's inventory and first batch (five repos, ~8 GB, screened, verified by download)]

## [2026-10-14 | guard-reads | Silas: a guard that reads (#128): a rule acts on a reading of another seat's plays]

**Updated:** [[silas]] (§ the record as evidence; next), `silas/README.md`, `silas/GAPS.md` 1. **Added:** `ReadingPredicate` and `ReadChair` in `silas/src/reading.rs`, `silas/tests/guard_reading.rs` (Hand 31's two readings as guards at every seating). No core pin moved. **Filed:** #162, a reading written in a `.silas` file and registered by the arena.

## [2026-10-14 | 98f5d16c | The named deviant field (#152): the book's bidding costs 0.92 [0.60, 1.22] marks/game against a field that bids its hand and 0.57 [0.22, 0.91] against one 10 points past it; level in the book's game]

**Updated:** [[deviant-field-2026-10-14]] (complete; 192 batches through `scripts/cpu-slot`, none dropped; C10 − C0 +0.35 [−0.02, +0.71], MDE 0.52; S-0114-b seen in the field's own arms), [[book-assumptions]] (A6 measured in one dimension). Data `book/deviant-field/` in texas-42-zeb-research-2026-10. **Filed:** #163, the book's kind of overbidder, powered.

## [2026-10-14 | reading-text | Silas: a reading written in a policy file (#162); the book's crisis as Hand 31 reads it]

**Updated:** [[silas]], `silas/README.md`, `silas/GAPS.md` 1. **Added:** `(reading ...)` in a policy and `PolicyProgram::compile_reading`; the `silas` command finds a reader beside its file; `examples/book/crisis-read.silas` (one new pin, none moved); `silas/tests/reading_text.rs`. The arena's half of #162 (gated) is next.

## [2026-10-14 | 18ac096d | the Demon: exact search-table locality, compact 100- and 400-world tournament challengers]

**Added:** [[demon-search-tables-2026-10-14]], [[18ac096d]]. **Updated:** [[the-demon]], [[tournament]]; the roster retains the original and adds compact-table builds. Parity, resource measurements, the fixed duplicate-match pilot, and public data are on the experiment page.

## [2026-10-14 | archive | the two superseded Zeb pours deleted (every chunk matched by SHA-256 in the 250k pour), and the four unlicensed repos dedicated CC0 with cards]

**Updated:** [[huggingface-assets]] (17 datasets; licenses; mk5-fleet-payload belongs to [[otis-phase-r]], not the February fleet), [[scenario-player]] and [[publish-data-to-huggingface]] (the deleted repos named as history). Cards for mk5-run-evidence, mk5-fleet-payload and zeb-42-examples drafted by a Sonnet agent and checked against the Hub before upload.

## [2026-10-14 | e611a79e | The book over a reader with no plan (#161): the rules are worth +2.47 [2.28, 2.65] marks/game to him, about 61% of a 16-world plan; worth −0.10 inside one]

**Updated:** [[no-plan-2026-10-14]] (complete; 152 batches through `scripts/cpu-slot`, none dropped; A/A −0.04), [[book-assumptions]] (A7), [[book-small-n-2026-10-14]]. Data `book/no-plan/` in texas-42-zeb-research-2026-10.

## [2026-10-14 | f105f56a | The crisis as read joins the book player's stack: the re-price reads +0.01 [−0.02, +0.04] marks/game (MDE 0.04), 12% of game pairs differ]

**Updated:** [[crisis-read-reprice-2026-10-14]] (complete; 48 batches, none dropped), `arena/book_play.py` (lead order: `crisis-read`), `silas/GAPS.md` 1, `crisis-read.silas` header. Data `book/crisis-read-reprice/` in texas-42-zeb-research-2026-10.

## [2026-10-14 | 228812ff | Demon power: smaller exact search; 1,600 worlds do not establish a strength gain]

[[demon-power-2026-10-14]]: exact parity, 13.2% less CPU and 70.4% less peak RSS at 400 worlds; 128 duplicate pairs finish 124–132 at 1,600 versus 100, with no demonstrated gain. Public data, verified pins, and GREEN gates in the study. [[the-demon]] · [[silas]] · [[3cd6ae53]] · [[228812ff]].

## [2026-10-14 | 228812ff | PIMC's remaining knobs: beliefs, bidding and budget allocation]

**Updated:** [[the-demon]] distinguishes exact per-world search, the inconclusive larger-sample trial, untested PIMC improvements and the strategy-fusion limit; links [[silas]]'s inference and the primary literature.

## [2026-10-14 | issues-165-167 | Demon declaration reading and contract forecasts; queued CPU jobs retry promptly]

**Updated:** [[demon-next-form-2026-10-14]] (opt-in candidates; independent confirmations running), [[the-demon]], [[scenario-player]], [[standing-desks]] (50 ms retry, unchanged capacity and limits). Existing tournament pins remain unchanged.

## [2026-10-14 | 4454f603 | The Demon earns a held-out bidding gain at 100 play worlds]

**Completed:** [[demon-next-form-2026-10-14]] (all 1,360 games; independent bidder confirmation 324–188, 63.28% [59.38%, 67.19%]; reader and combination not promoted). **Updated:** [[the-demon]], [[tournament]], [[scenario-player]]; new immutable bidder pin, complete public evidence and verified source parity. **Added:** [[4454f603]]. Wider validation remains #165.

## [2026-10-15 | archive/gpl-home | GPL texas42 gets its own repo]
- [[legacy-42-bots]]: the open question is answered. The GPL sources, shim and seat live in the private `jasonyandell/texas-42-gpl` (upstream tarball verified, tag `upstream-0.46`, headless build, smoke game clean). mk5 stays MIT; it talks to the built seat only over stdin/stdout.

## [2026-10-15 | 1273bc97 | Demon versus Zeb: correct the declaration domain before measuring strength]

**Added:** [[demon-vs-zeb-2026-10-15]] (active; pinned Zeb 0.4.0, whole-seat timing and independent confirmation protocol). **Corrected:** [[demon-next-form-2026-10-14]] (ten-declaration result, not straight 42; promotion withdrawn), [[the-demon]], [[tournament]], [[scenario-player]]. Initial invalid trials preserved publicly; new PIMC identities restrict declarations, workers exclude incompatible records and preserve their pending claims.

## [2026-10-15 | 98552881 | match-aware bidding follow-ups (#160): overcalling an opponent when the mark beats passing's 18% wins 71.0% [69.0, 73.0] of games vs deployed Zeb, 63.4% [61.4, 65.4] vs met; calibrated forecast honest out of sample; A/A exact; no drops]

**Updated:** [[match-aware-bidding-2026-10-14]] (§ Follow-ups; pre-registered at 98552881, calibration frozen at 979124a1), [[match-equity]]. Code: `arena/zeb_bid.py` `over`, `cal` (default off). Data: `zeb/match-aware-bidding-2/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS. Follow-up: #170

## [2026-10-15 | 7e00788a | Demon candidate frozen against native Zeb]

**Touched pages:** [[the-demon]] [[demon-vs-zeb-2026-10-15]] [[7e00788a]]
**Updated:** Completed corrected development, native parity, explicit forecast declarations and confirmation protocol; evidence published, confirmation still running.

## [2026-10-15 | 881197d5 | match-aware bidding #170: against a table that contests back, over keeps +5.6 [+1.7, +9.4] of its +14 points; the frozen bidder wins 43.5% [40.8, 46.2] vs the refit (replicated 43.0%); the refit gives back 3.4 vs a passive table; over,cal without the 84 wins 70.1%; A/A exact; no drops]

**Updated:** [[match-aware-bidding-2026-10-14]] (§ #170; pre-registered at 881197d5, refit frozen at c9ed282e), [[match-equity]]. Data: `zeb/match-aware-bidding-3/` in `jasonyandell/texas-42-zeb-research-2026-10` with SHA256SUMS. No code change.

## [2026-10-15 | demon/attempt-1 | Complete native Zeb confirmation: joint criterion not met]

**Completed:** [[demon-vs-zeb-2026-10-15]]; all 1,024 games and timings published, standard bar clears but match-aware win interval crosses chance. **Added:** [[demon-zeb-attempt-1]]. **Updated:** [[the-demon]] [[scenario-player]]. No candidate promotion; #165 remains open.

## [2026-10-15 | demon/overcalls | Contest opponent-held point bids without more search]

**Added:** [[demon-overcalling-2026-10-15]] and [[2e233d29]]: explicit opponent cutoff, boundary and whole-game checks, three fixed development arms and fresh attempt-2 protocol. **Updated:** [[the-demon]]; attempt 1 remains complete and unpromoted.

## [2026-10-15 | 2e233d29 | Demon overcalling development complete; second confirmation frozen]

**Updated:** [[demon-overcalling-2026-10-15]]: all 192 development games audited and public; fixed rule selects Over 0.50. Exact candidate and 2,048-game fresh confirmation protocol published before play. No promotion; #165 remains open.

## [2026-10-15 | demon/confirmation-2 | Demon beats both pinned native Zeb bidders within the runtime bar]

**Completed:** [[demon-overcalling-2026-10-15]]: all 2,048 games audited and public; both predeclared strength/runtime criteria met. **Added:** [[demon-zeb-attempt-2]] and the exact frozen participant to the roster. **Updated:** [[the-demon]] [[tournament]] [[scenario-player]].

## [2026-10-15 | book/overbidders | The book's own overbidders: its bidding loses less ground against them (#163)]

- [[overbidders-2026-10-14]] complete: X_S = +0.15 [+0.02, +0.28], X_T = +0.23 [+0.03, +0.41] marks/game, the book's prediction; `risk-budget` still trails the control in every field; the ten-count 35 sets itself (+1.30 [1.13, 1.45]).
- [[book-assumptions]] A6 row and reading; [[deviant-field-2026-10-14]] notes that its k = 0 "level to 250" did not replicate on new seeds (byte-identical re-run, so the draw).
- Data: HF `book/overbidders/`.

## [2026-10-15 | book/fallible | The fallible field pre-registered (#151): the book's play against opponents who lose track]

- [[fallible-field-2026-10-15]]: deployed Zeb forgetting a seat's voids with probability p per decision (`void_miss`), p ∈ {0, 0.1, 0.2, 0.4}; primary ΔG(0.4) and p*; 384 batches; `scenario/fallible.py`.

## [2026-10-15 | book/fallible | The fallible field (#151): a field that forgets voids pays, and the book player and Zeb collect it equally]

- [[fallible-field-2026-10-15]] complete: ΔG(0.4) = −0.03 [−0.14, +0.08] marks/game (MDE 0.16), p* beyond the grid; the field's cost of forgetting 0.32 [0.23, 0.41] at p = 0.4.
- [[book-assumptions]] A3 row and reading. The book's ploys lean on losing the count, filed as #172.
- Data: HF `book/fallible/`.

## [2026-10-15 | rematch | Zeb 0.4.1 vs the overcalling Demon: pre-registered before any game]

**Added:** [[rematch-zeb-041-vs-demon-2026-10-15]] (256 duplicate pairs per arm, 0.4.0 match-aware as the equal-deals reference). **Added:** participants `zeb-0.4.1-contested`, `zeb-0.4.0-match` (kind `zeb-native`, roster only). **Result:** 0.4.1 wins 57.03% [53.12, 60.94] vs the Demon, 0.4.0 32.62% [28.91, 36.13] on the same seeds; +24.4 points [+19.5, +29.3]; no drops. Evidence on HF, faceoffs in the store.

## [2026-10-15 | archive | the s100001 field net in layout field-v2, published with its hash (#136)]
- `field_make_d5000_v2` converted once (13 zero bid rows); `31ecd76d` + the converted net and `2577f404` + the original
  both reproduce the published s100001 chunk bit for bit (512 deals, 8,844 positions). The manifest's `31ecd76d` is a
  save-time stamp; the run itself was `2577f404`. `margin_d50k_h128x64` loads as is.
- Touched: [[book-study-2026-10-12]], [[lumps-voi-2026-10-13]], [[metasplat-2026-10-13]]; the pour's card on HF.

## [2026-10-15 | book/count-lapse | The field that loses the count pre-registered (#172)]

- [[count-lapse-2026-10-15]]: `arena/count_lapse.py`, a seat's view with a played and a live tile exchanged (a legal game, sticky for the hand); not a fiber, so the shared record is untouched; primary ΔG(0.2), 384 batches. [[book-assumptions]] A3 scope line.

## [2026-10-15 | silas/cross-game-slice3 | Silas plays a whole hand and compares two policies over deals (#130 slice 3)]

- `silas/src/field.rs`: a field of four Silas players, `play_out` (the auction, the declaration, all 28 plays, each seat at its own frame), `Deals::{Listed, Uniform}`, the paired `Trial::compare` with flips, the chance arm and an empirical-Bernstein interval (exact given the field over a list; never `exact`). Choices in `silas/docs/cross-game.md`, Slice 3 as built; Fiber and Hands deferred. [[silas]]

## [2026-10-15 | mayor | Clean neurons for 42: the "already clean" thesis, written up as an experiment]

- [[clean-neurons-42]]: Cammarata/Goodfire's "Neural Networks Are Already Clean" (linked, summarized in our words, not copied; the essay states no license), why 42's concepts generalize recursively (mastery, count, voids), and a cheap first experiment: audit all 384 poles of Zeb's shipped field net against Silas predicates and the book, then watch them form. [#175](https://github.com/jasonyandell/mk5-main/issues/175)'s GPT is the bigger second step.

## [2026-10-15 | lem/stage1 | The Lem desk opens: the plan page, five epics, the field-net audit pre-registered]

- [[lem-the-teacher]]: the north star, the two claims (a small feature set? a model of others?), the five stages, the budget tiers, the fence, prior work. Epics #176–#180.
- [[lem-field-net-audit-2026-10-15]]: stage 1 pre-registered (concept list sha256 13e4d525…, statistics, Haiku readers, neuron-count curve, four predictions); the probe kit `lem/probe/` and its tests.
- [[lem]] links forward; [[clean-neurons-42]] is absorbed as stage 1.

## [2026-10-15 | 8df99e8b | Recursive generalization as an information-honest concept-learning proposal]

- Added [[recursive-generalization]]: original CC0 research note, ordinary training with checkpoint lineage, Silas transfer/counterexamples, causal tests and separate play-strength gates. No experiment run; constructor dependency is unmerged PR #166.
- Routed from [[suit-algebra]] and the topics catalog.

## [2026-10-16 | lead | The log splits: one file per entry in wiki/log.d/]

**Touched pages:** [[standing-desks]]
**Updated:** `wiki/AGENTS.md` (Log format), `scripts/wiki_log_rotate.py` (stitches fragments, then rotates), `scripts/wiki_lint.py` (fragments count as entries; LG04), `scripts/tests/test_wiki_log_rotate.py`

## [2026-10-16 | lem | The old LEM's code removed; its tombstone and seven lessons on the entity page]

- [[lem]]: code gone at b4a3e5b7 under the no-legacy rule (the Mayor's go); § Tombstone (cd5683c0): dates and commits, every finding with its source and "no interval reported", why [[burl]] superseded it, seven sourced lessons each paired with what [[lem-the-teacher]] does differently, where the adapters, W&B runs and git history live.
- [[lem-the-teacher]] takes the one-pipeline rule for its scaling family; the loss-mask check is filed on #178.

## [2026-10-16 | sweep | Branch rescue: every unmerged branch inventoried and sorted]

- [[branch-rescue-2026-10]]: 23 remote + 19 local unmerged branches, one table; the July Walt/Hoyt stack (ten PRs) is waiting on Jason; verdicts and tombstones are added to the page as each branch is acted on.

## [2026-10-16 | sweep | Branch rescue: nine branches tombstoned under attic/ tags]

- [[branch-rescue-2026-10]] § Tombstones: beads-sync, gascity, mk9, one-hand-per-page, worktree-walt, worktree-fix-jud, worktree-parlor, worktree-parlor-promote, worktree-wiki-overhaul; tags pushed first, branches deleted after.

## [2026-10-16 | sweep | Burl perf wiki pages rescued from the perf/batch and perf/cheap branches]

- Added [[burl-perf-phase1]] (a link that had been dead since the era-6 audit), [[mlx-cohort-bench-discipline]], [[harvest-cohort-abstraction]], all `status: superseded`. The branches' bench JSON stays in the `attic/perf/*` tags. See [[branch-rescue-2026-10]].
- Tombstones for `perf/batch` and `perf/cheap` in [[branch-rescue-2026-10]].

## [2026-10-16 | sweep | Branch rescue: verdicts on every branch]

- [[branch-rescue-2026-10]] § Other verdicts: recursive-generalization merged, table42 sent as `rescue/table42` (fence question), the July stack waits on Jason, live branches untouched.

## [2026-10-16 | lead | cpu-slot admits by busy cores; runs report CPU and instructions beside wall (#173)]

**Touched pages:** [[light-every-core-2026-10-16]] [[standing-desks]] [[tournament]]
**Added:** [[light-every-core-2026-10-16]]: what each job kind keeps busy, who thinks on a clock (only Walt), and the pre-registered drain: 60 batches in 65.9 s instead of 196.1 s, 14.1 busy cores of 18 instead of 3.9, outputs byte-identical, instructions equal to 0.03%.
**Updated:** `scripts/cpu-slot` (load mode, `--threads`, cost line), `arena/cost.py`, book-desk batch metas and tournament records carry CPU and instructions, `noisy_timed` on clocked faceoffs, `scenario/exploiter.py` takes a node budget.

## [2026-10-16 | lem | Lem's population is a league: mixed-partner self-play, partners from the population, Nash-averaged ratings]

- [[lem-the-teacher]]: Jason's direction (educational play, "the meanest nastiest models with lots of diverse competitors"); stage 2 is a league with Silas and LLM seats as the bootstrap, stage 3 trains from the league's games, stage 5 is scored on the payoff matrix with Nash averaging (#182, filed by the Mayor); the overcall's rock and paper as the first cycle. Epics #177, #178, #180 point at #182.

## [2026-10-16 | sweep | table42 lands on main: host, act/wait, the #66 probes, entity and game-night playbook]

- [[table42]] (entity), [[table42-game-night]] (playbook), [[playing-from-the-inside]]; code in `tools/table42/`. Rescued from the `worktree-table42` branch (PR #68, July) by squash; [[jud]] and [[otis]] gain their table42 pointers. See [[branch-rescue-2026-10]].

## [2026-10-16 | sweep | table42 closed out: issues #65 and #66 closed, worktree-table42 tombstoned]

- [[branch-rescue-2026-10]]: table42 landed (`f529d358`, fence ruling `9cebd296`); `attic/worktree-table42` tagged, branch and PR #68 closed.

## [2026-10-16 | book | Silas reads the arena's ledger; the differential check finds no disagreement (#130 slice 4)]

- `silas/src/ledger.rs`: `Ledger::from_json` (outcomes, never utilities; any other key refused), `Paired::from_ledger` replaying and settling every row under Silas's rules, `silas compare --ledger FILE`. `arena/ledger.py`: the fixed-state runner and ledger writer, `SilasSeat`, the chance arm, `overbidding_field(k)`. Choices in `silas/docs/cross-game.md`, Slice 4 as built. [[silas]]
- Round trip: two arena ledgers of a Silas-only field (marks with the straight auction; points from 200-180 with the forced shaker) are Silas's own `play_out` hand for hand, 192 hands, and read to the arena's paired mean exactly (`silas/tests/ledger.rs`, `arena/test_ledger.py`).

## [2026-10-16 | lead | the fair Walt: Walt on a virtual clock anchors the ladder; production Walt withdrawn (#181)]

**Touched pages:** [[fair-walt-2026-10-16]] [[tournament]]
**Added:** [[fair-walt-2026-10-16]]: `walt-plunge-26043bf9-fair`, the identical pinned wasm, book and manifest behind a host whose `now_us` advances 0.839 µs a read (1e6 over production's 1,191,753 reads/s on the pre-registered panel). On a quiet Mac it is production Walt move for move: 48 of 48 panel replies and 6 of 6 played games identical (production's own rerun too); paired 12 duplicate pairs, 13 of 24 games (54%, [35%, 72%] against 50%), +0.29 marks/game [-0.77, +1.35].
**Updated:** `tournament/seat/host.mjs` (virtual clock; the survey's pool race replayed as a virtual-time schedule), `tournament/participants.py` (`FAIR_WALT` is the anchor; `WITHDRAWN`; `deterministic_budget`, `schedulable`), `tournament/seats.py` and `worker.py` (FAIR CLOCKS guards), `tournament/tests/test_fair_clocks.py`. Production Walt keeps its records and its place in the fit; re-anchoring only shifts the scale.

## [2026-10-16 | sweep | Branch rescue: the tombstone count stated once, as 13]

- [[branch-rescue-2026-10]] § Tombstones now opens with the verified count: 13 `attic/` tags, 13 branches deleted.

## [2026-10-16 | book | The field that loses the count: it bleeds 0.71 marks a game, and the book player and Zeb collect it equally (#172)]

- Results on [[count-lapse-2026-10-15]]: 384 of 384 batches, none dropped. Primary ΔG(0.2) = +0.07 [−0.08, +0.22] marks/game, a null at MDE 0.21; p* is beyond the grid. The field's cost of losing the count is Z5 +0.15, Z10 +0.39, Z20 +0.71 [0.60, 0.82], more than twice #151's void lapse at p = 0.4 (0.32). To 250, (PB20 − PZ20) − (PB0 − ½) = −0.5 pts [−6.0, +4.9].
- The A3 row and reading in [[book-assumptions]] now cover two dimensions; what remains unpriced is the aim, a player that models the lapse (#182). Data: HF `book/count-lapse/` (95b3308d, SHA verified).

## [2026-10-16 | demon/ascent | Next Demon trial targets native Zeb 0.4.1 at comparable CPU]

**Added:** [[demon-ascent-2026-10-16]]: fixed seven-arm threshold sweep and independent confirmation rule, public protocol and exact native/package provenance; #184. **Updated:** [[the-demon]] routes the completed 0.4.1 rematch and the new trial.

## [2026-10-16 | Demon | Exact declaration elimination]

[[demon-ascent-2026-10-16]] records the complete first cutoff sweep (no established win), the frozen second development round, and an isolated bidding prototype. Incumbent bounds preserve all 1,934 saved forecast winners/counts while using 0.5210 [0.5124, 0.5295] of full-forecast native CPU. Public source, replay inputs and outputs are linked; this is kernel performance, not whole-player strength or promotion.

## [2026-10-16 | Demon | Exact bidding bounds and preemptive bidding capability]

[[demon-ascent-2026-10-16]] integrates the exact bounded forecast, with all 1,934 original forecast winners/counts preserved, and adds an opt-in highest-supported-point bidder using common-world monotone bisection. Existing participant records remain unchanged; no new roster entry or strength claim. Both completed development rounds and all raw evidence remain public. The next trial tests preemption against pinned native Zeb 0.4.1.

## [2026-10-16 | sweep | Branch rescue: Book's two worktrees merged and gone]

- [[branch-rescue-2026-10]]: `book/count-lapse` and `silas/cross-game-slice4` merged by the Book desk; off the live list.

## [2026-10-16 | Demon | Exact bid support and the failed preemption sweep]

[[demon-ascent-2026-10-16]] records all 384 round-3 games: no tested jump bidder establishes a win; the minimum-raise reference remains selected. An exact support predicate matches all 1,934 saved forecasts at native CPU ratio 0.4754 [0.4652, 0.4853] against the already-pruned best forecast. The opt-in adapter and experimental early-opening bidder are implemented; no participant is promoted. Generated evidence is public, and the study retains every negative result.

## [2026-10-16 | lem | The field-net audit (Lem stage 1): clean neurons, play that is not sparse]

- [[lem-field-net-audit-2026-10-15]] complete: 222 of 372 live poles clean, 0.597 [0.581, 0.608], shuffled chance 0.000; 122 by a Silas concept, 100 by a raw feature of which 43 are declaration detectors (a concept the list lacked); Haiku readers detect 0.758 of poles vs 0.124 under the shifted null; greedy curve knee at k = 165 of 192 (prediction 40–120 wrong); 12 dead layer-2 neurons. Evidence on HF `lem/field-net-audit-2026-10-15/`.
- [[lem-the-teacher]] and [[clean-neurons-42]] carry the result line; `lem/probe/ablate.py` scores candidates incrementally (same statistic, by test).

## [2026-10-16 | Demon | Early-opening sweep is cheaper but has no established win]

[[demon-ascent-2026-10-16]] records all 512 round-4 games and the unchanged source: selected bait875play400 wins 46.9% [34.4%, 59.4%] against native Zeb 0.4.1 at CPU ratio 0.407 [0.384, 0.429]. No promotion or confirmation starts. All raw evidence is public; fresh verification resumed after a resolver-rate limit without rerunning games or uploading again. Source-policy and settled-contract audits are published separately.

## [2026-10-16 | Demon | Higher early opening bids]

[[demon-ascent-2026-10-16]] records the fifth fixed sweep: selected 33/64, no established win, all evidence public. The fenced bidder accepts explicit early openings 30–40 with default records preserved; a source audit motivates testing 40 against pinned Zeb 0.4.1. The margin-band replay remains a parked prototype. No participant promotion.

## [2026-10-16 | Demon | Early forty selected for independent confirmation]

[[demon-ascent-2026-10-16]] publishes all 576 round-6 games and audits. The fixed selection wins 59/64 at 0.139 times pinned Zeb 0.4.1 CPU; this is development. Its exact source/config is frozen for 512 fresh duplicate pairs, with a predeclared joint win/CPU criterion. No participant promotion yet.

## [2026-10-16 | Demon | Early-forty Demon confirmed against Zeb 0.4.1]

[[demon-ascent-2026-10-16]] completes 512 fresh duplicate pairs: 911/1,024 wins, 88.96% [86.72, 91.11], at 0.13584 [0.13355, 0.13818] times total seat CPU (97.5% intervals). The opponent-specific early-40 form passes both criteria, all 9,759 hands audit, and the exact frozen participant is registered and rostered with prior records unchanged. All raw evidence is public.

## [2026-10-16 | book | The auction read, pre-registered: does reading a bid by a known method pay by itself? (#117)]

- [[auction-read-2026-10-16]]: the #149 reader alone, under the field's true bidding method (K) and an unknown one (U), against plain deployed Zeb, with a re-seeded A/A (Za). Primary K; 576 pairs per marks arm and 192 to 250; 176 batches. `scenario/auction_read.py`.

## [2026-10-16 | book | Silas cross-game loose ends: one unit check, samples that name their stream, net seats named by hash (#183)]

- `Trial::compare` now refuses a utility whose unit is not its table's scoring, through the same `field::check` the ledger uses. The rule found one test of its own that read a marks table as points.
- `Sample` carries its `Stream`. A ledger's deals are `Sample::arena`, labelled `sampled(n, seed, arena)`, and a trial refuses an arena sample. `Authority::drawn(sample)` joins `sampled(n, seed)`.
- `arena.ledger.play_name` names a play seat with its seed and each field net with its SHA-256. A deployed Zeb seat sits in the chair in `arena/test_ledger.py`. Choices in `silas/docs/cross-game.md` § Slice 4 as built, items 3, 5 and 6. [[silas]]

## [2026-10-16 | Demon | Exact root reuse under FAIR CLOCKS]

[[demon-instructions-2026-10-16]] completes #186: all 18,125 native requests from
128 fixed confirmation games preserve every semantic reply. Cached immutable
rules plus equivalent root values save 3.36% [2.82%, 3.98%] of complete native
process instructions on M5 Max, and beat caching alone. CPU/wall are descriptive.
The same early-40 configuration is registered and rostered at source [[d48909c4]];
all earlier participant bytes remain unchanged. #187 is the coordinated registry
heads-up. Public protocol, raw responses, cost reports and build receipts are
linked from the experiment. No new strength or Zeb instruction-cost claim.

## [2026-10-16 | book | The full declaration menu at the arena: doubles as trumps and no trump, opt-in and provisional (#155)]

- **Substrate.** The arena engine plays whole doubles-trump and no-trump hands by the rules, checked against the rules written out independently of `forge.oracle.tables`. Zeb's plan on the random field decides under both, with the compiled core equal to the Python referee at every decision of a whole hand (`arena/test_declarations.py`). Deployed Zeb's field net plays pip trumps only and refuses decls 7–9. At a menu table a net seat is `DTNT=random` (`arena.walt_play.MenuWalt`): its random-field twin plays those hands, and it is the net byte for byte under a pip trump. Every Ch. 9 number from it is provisional until a net covers them (#177). The engine refuses a table where a bidder may declare what a seat cannot play (`arena.play.check_menu`).
- **The bidder.** `MenuBidder` (opt-in, `menu` in the CLI) is `HeuristicBidder` below four doubles. From four it declares doubles when the best suit leaves a high off and no trump when the hand lacks the double-six and every high off and no trump prices better (catalog rows W42-p075-b, W42-p078-b, W42-p079-a, W42-p080-a). It declares Hands 23–25 as the book does and keeps the book's suit on its other hands of four doubles. It changes the bid or the declaration on 0.8% of hands. `HeuristicBidder` is pinned byte-identical by digest.
- **Silas.** `bidding/menu.silas` is `MenuBidder`, one digest on all 51,108 hands of four doubles. `risk-budget` declares doubles or no trump where the table offers them, and is unchanged where only pip trumps are offered. [[book-assumptions]] A10, [[scenario-player]]
- **All desks:** stale venvs must rebuild scenario_core, because lib/bidding.silas is embedded in it. `scripts/check` builds its own; a local `scratch/venv` fails `arena/test_book_play` until its core is rebuilt.

## [2026-10-16 | lem | The audit read against Zeb's earlier nets (exploratory): concepts rise with data, the play stays dense]

- [[lem-field-net-audit-2026-10-15]] § Exploratory: clean share 0.297 → 0.519 → 0.597 across the 5k, 50k and 250k nets (one net per size, chance 0.000 each), declaration detectors flat (68, 71, 69), knee 176 → 170 → 165; every "master" pole is a trump master; the trick-position poles are conjunctions. Read-outs in `audit/reads.md`, series on HF.

## [2026-10-16 | demon | Repository extraction preparation]

- Added [[demon-repository-prep-2026-10-16]]: native export, dependency/license audit and complete-player cutover gates; routed from [[the-demon]].
- Follow-up [#188](https://github.com/jasonyandell/mk5-main/issues/188); no new repository or production cutover.

## [2026-10-16 | book | The auction read: +0.17 marks a game by the known method, but the A/A moved too (#117)]

- Results on [[auction-read-2026-10-16]]: 176 of 176 batches, none dropped. Primary K = +0.17 [+0.06, +0.29] marks/game clears its bar. The A/A (plain Zeb at seed 1) also clears, +0.12 [+0.02, +0.23], so K − Za = +0.05 [−0.09, +0.19]. The read does not cost, and its gain is not separable from planner-seed scatter. U +0.07, K − U +0.10 (both nulls); to 250, PK 53.4%. The A4 row is updated. #190 files seed-varied fields. Data: HF `book/auction-read/` (7877cd92, SHA verified).

## [2026-10-16 | lem | Pour A pre-registered: positions on all nine playable declarations, the book's menu declaring, a labelled forced share]

- [[lem-pour-a-2026-10-16]]: 250,000 deals in 50 slot-sized chunks on the Mac (Jason: "the Mac is available for a pour"); the book's menu (#155) declares, one pip deal in eight forced to doubles or no trump and listed in the manifests; pips over the shipped net, doubles/no-trump over the one-rung Walt; `lem/pour/a.py`.
- [[lem-the-teacher]] stage 2 links it. The field-v3 canon (branch `lem/field-v3-r2`) is with the Mayor; the first v3 net trains on this pour.

## [2026-10-16 | book | Seed-varied Zeb seats, and #117 re-registered against a seed-varied field (#190)]

- `arena.seed_varied.SeedVaried`: a Zeb seat that plays each hand at a planner seed picked from a pool by the deal (keyed as a set of hands; FNV plus splitmix64's mixer, because FNV's low bits alone reached 4 of 16 seeds). It plays the same seed in every arm and both halves, and at a pool of one it is the plain player byte for byte. Its `.walt` is a pooled planner, so RegularsPlay and BookPlay get the deal's seed too.
- [[seed-varied-2026-10-16]] is pre-registered: #117's K, U and Za against a seed-varied field, primary K read against an honest A/A; 352 batches.

## [2026-10-16 | book | Seed-scatter caveats on single-arm margins against a one-seed field (#190)]

- One line each on [[rematch-zeb-041-vs-demon-2026-10-15]], [[fallible-field-2026-10-15]] and [[count-lapse-2026-10-15]]: their single-arm margins exclude planner-seed scatter of about ±0.1 marks/game, and the paired differences on shared seeds are unaffected. Results whose ends lie inside the scatter: the rematch's +0.330 [+0.055, …] marks, #151's Z10 and Z20, and #172's Z5. The Mayor asked for this.

## [2026-10-16 | book | Silas: a seat's hand law; the losing 31 and the 35's two offs as queries (#134)]

- [[silas]] gains `Belief::hand_law` (and `--law ROLE`): a read seat's whole hand as a belief of its own, held to brute force; `silas/GAPS.md` § 4 narrowed a third time.
- W42-p054-a: a 35 in fours read as `risk-budget` is two offs 1,587/1,751 (77/646 unread); a 36 in blanks, one off certainly (Hands 33 and 32).
- W42-p054-b: a losing 31 lifts "a double" to 24,033/24,989 as `bid-only-enough` reads it, to 1 as `risk-budget` (the deal of Hand 33, our auction).
- **All desks:** stale venvs must rebuild scenario_core, which embeds silas: the evaluator now orders clauses at compile time. `scripts/check` builds its own.

## [2026-10-16 | lem | The paper: a living draft and its Gaps list as the desk's work order]

- `lem/paper/README.md` (CC0): "Interpreting a distilled imperfect-information player against an inspectable teacher"; the lab, the teacher, the students, the concept audit, belief probes [gap], concept formation across data size, the feature-count curve, models of others [gap], honest limits; nine gaps G1–G9. [[lem-the-teacher]] § The paper links it.

## [2026-10-16 | lem | G1 pre-registered: belief probes from the field net to the teacher's exact ownership posterior]

- [[lem-belief-probe-2026-10-16]]: targets P(seat holds tile) exact under shown voids minus the counting prior; ridge probes from raw inputs and both hidden layers; deal-disjoint 20k/20k; shuffled chance; four predictions (the inputs state most of it; the hidden layers add nothing beyond them). `lem/probe/belief.py`.

## [2026-10-16 | lem | G1 result: the teacher's belief is in the field net's inputs, not its hidden layers]

- [[lem-belief-probe-2026-10-16]] complete: R² on the void-moved posterior entries, raw inputs 0.791, first hidden layer 0.241, second 0.035, shuffled ≈ 0 (deal-disjoint 20k/20k); the field net plays without a readable belief over who holds what. Predictions: inputs-state-most just under (0.79 vs ≥ 0.8), a1-near-x wrong, a2-below-a1 right, no-layer-beats-x right.
- The paper's § 5 and G1 carry it; evidence on HF `lem/belief-probe-2026-10-16/`.

## [2026-10-16 | lem | G7 pre-registered: where the field net's regret under the teacher's plan sits]

- [[lem-fidelity-by-concept-2026-10-16]]: regret by the audit's 48 concepts, legal-move count and the teacher's best-minus-second gap, deal-clustered bootstrap; three predictions (regret concentrated in the top decile; highest with can-take-it and count-on-trick; rising with legal moves). `lem/probe/fidelity.py`.

## [2026-10-16 | lem | G7 result: the field net strays on lead and near the contract, holds where the trick is decided]

- [[lem-fidelity-by-concept-2026-10-16]] complete: mean regret 0.0084 [0.0083, 0.0086] (434,535 rows), top decile carries 0.825; highest with masters-2plus, lead, to-make-le-10, is-bidder, holds-five; lowest where the trick is decided; regret 0.0008 at teacher ties, 0.0214 at gaps > 0.1. Prediction 1 held, 2 wrong (lead is high, not low), 3 half right. Paper § 4b and G7.

## [2026-10-16 | book | The seed-varied re-run: the A/A missed again, the other way, and seed scatter is not why (#190 → #191)]

- Results on [[seed-varied-2026-10-16]]: 352 of 352 batches, none dropped. The A/A read Za −0.14 [−0.25, −0.03] marks/game, and PZa won 53.9% of games, so K = +0.12 [+0.00, +0.23] is reported, not claimed. Post-hoc checks found no per-seed effect (per-position spread below noise) and no batch correlation, so planner-seed scatter is not the mechanism. #191 calibrates the estimator directly.
- The caveats on [[rematch-zeb-041-vs-demon-2026-10-15]], [[fallible-field-2026-10-15]] and [[count-lapse-2026-10-15]] are restated as estimator caveats: an extra ±0.15 marks/game and ±4 points of share on single-arm margins. A4 is updated. Data: HF `book/seed-varied/` (c62bf021, SHA verified).

## [2026-10-16 | book | Calibrating the estimator, pre-registered: forty A/A replicates (#191)]

- [[estimator-calibration-2026-10-16]]: twenty replicates of seed 1 against seed 0 on disjoint deals (does the house interval cover the fixed δ(1,0)?) and twenty of fresh seed pairs (the seed-to-seed spread), 288 game pairs each; 960 batches. Deployed Zeb's choices proved independent of batch composition first (40 states, 0 differences). `scenario/calibration.py`.

## [2026-10-16 | lem | Split-half A/A of the audit's intervals: row Wilson 1.17× too narrow, the clean share replicates (#191)]

Inez (#191) asked how Lem's intervals are made and whether an A/A exists; the Mayor ruled the audit's
0.597 [0.581, 0.608] provisional because its Wilson intervals are over rows, not deals. Registered and
ran the A/A the same afternoon ([[lem-field-net-audit-2026-10-15]] § Split-half A/A): deals halved,
the audit rerun per half, 372 live poles. The row Wilson SEs are about **1.17× too narrow**
(|z| > 1.96 on 0.093 of non-degenerate poles vs 0.05), not the several-fold the desk predicted; a
deal-clustered bootstrap barely helps (1.12×) because a top set of 2,174 rows spans 1,730 deals.
The noise the row interval misses is the top set's own selection. The clean share replicates at
0.594 / 0.599 and is no longer provisional. The belief probes' R² now carry deal-clustered bands
(±0.004, ±0.007, ±0.003) and agree in both split directions ([[lem-belief-probe-2026-10-16]]).
Code `lem/probe/aa.py`; evidence `lem/aa-2026-10-16/` in the research repo (3eafdc57).

## [2026-10-16 | book | The tournament's pair bootstrap is calibrated: an A/A covers at n = 64 (#191 part 2)]

- [[estimator-calibration-2026-10-16]] Part 2: Zeb 0.4.1 contested against itself is an exact mirror (its host always sends seed 0), so the A/A is seed 1 against the ladder's seed 0 through a seed shim. Twelve replicates of 64 duplicate pairs on disjoint faceoff seeds, 1,536 games: R_F 0.85 in share and 1.02 in marks (calibrated range [0.59, 1.41]), 0 of 24 intervals missed the pooled mean, δ(1,0) −0.05 [−0.21, +0.12] marks/game, per-pair excess kurtosis −0.15, 25.4% of pairs at |margin| ≥ 6. The ±0.15 / ±4 allowance does not apply to the tournament's intervals for equal players; [[rematch-zeb-041-vs-demon-2026-10-15]] notes it. `tournament/calibration.py`; data HF `book/calibration-tournament/` (1ee36c0d, SHA verified).

## [2026-10-17 | book | The estimator is calibrated: both A/A misses were chance (#191)]

- [[estimator-calibration-2026-10-16]], part 1: 960 of 960 batches. R_F = 1.06, 2 of 20 misses, δ(1,0) = −0.004 [−0.040, +0.031] marks/game, σ_seed = 0. The Book arena's intervals cover as they say, so #117's and #190's A/A misses were chance. With part 2 (the tournament, calibrated) and part 3 (Lem, 1.17× narrow from top-set selection), the ±0.15 / ±4-point allowance is withdrawn for the Book arena and the tournament.
- The caveats on #151 and #172 are replaced; A4 is updated; the #117 and #190 pages carry the resolution. *Exploratory:* the auction read pooled over both studies is +0.14 [+0.06, +0.22] marks/game. Data: HF `book/calibration/` (b1286005, SHA verified).

## [2026-10-17 | book | A reporting rule: calibrate before you chase an A/A miss (#191)]

- [[book-authority]] § How to report a book result, rule 6: replicate an A/A that misses before explaining it, because the miss that starts a search is chosen for having missed and is no evidence for what the search finds. #117 → #190 → #191 is the worked case. The Mayor asked for this rule.

## [2026-10-17 | book | The book's Ch. 9 at the table, registered (#189), provisional (random field for 7–9)]

- [[ch9-at-the-table-2026-10-17]]: the chair's full menu (`MenuBidder`) against pip trumps only, on deals where it holds four doubles or more, every seat `MenuWalt`; primary a − b in marks per hand, the book predicts > 0; 288 batches, 23,040 deals, MDE about 0.026 on the changed deals. `scenario/ch9.py`.
- The arena's ledger gains a deal filter (`keep`, default unchanged, fixtures byte-identical) and writes all nine declarations in `offered` at a menu table; Silas replays a menu ledger's doubles and no-trump rows (`silas/tests/data/ledger-menu.json`).

## [2026-10-17 | lem | The squeeze: narrow field nets are cleaner, not mixed (G2 width pilot)]

Jason's pilot idea (undersized nets, look for coarse features), from Cammarata's "Already Clean"
squeeze. Seven nets retrained from scratch on the 250k pour; clean share 0.610 at 192 neurons, 0.833
at 24 (seeds 0.65–0.83); broadening within families, chiefly "late in the trick"; 24 neurons close
0.684 of the random-to-teacher gap vs 0.804. Predictions graded, the main one backwards.
[[lem-squeeze-2026-10-16]]; evidence `lem/squeeze-2026-10-16/` (cbb42932).

## [2026-10-17 | lem | Pour A published; the first field-v3 net plays all ten declarations as cleanly as the pip net]

[[lem-pour-a-2026-10-16]]: 250,000 deals, 4,349,960 positions, on `jasonyandell/texas-42-lem-pour-a`
(CC0); coverage predictions held (book doubles/no trump 0.56%, forced 12.49%).
[[lem-field-v3-audit-2026-10-16]] (G4): validation regret 0.0087 (pip 0.0082, doubles/no trump
0.0120), clean share 0.628 (halves 0.633/0.625) vs the shipped net's 0.602; concept list v2 renames
clean units rather than adding them; the declaration itself is barely named. Evidence
`lem/field-v3-audit-2026-10-16/` (3936f450).

## [2026-10-17 | book | Ch. 9 at the table, provisional: our random-field player cannot carry a doubles hand (#189)]

- Results on [[ch9-at-the-table-2026-10-17]]: 288 of 288 batches. The menu costs −0.045 [−0.065, −0.025] marks/hand on the 4,234 deals where it changes the declaration: doubles trump −0.106 [−0.142, −0.070], no trump −0.009 [−0.033, +0.015]. Every seat plays doubles and no trump on the random field, so this is the scope of our player, not a reading of the book's declaration. The A10 row is updated. Next is the re-run on Lem's field-v3 net (decls 7 and 9). Data: HF `book/ch9-provisional/` (97769d4e, SHA verified).

## [2026-10-17 | book | Ch. 9 re-run on Lem's field-v3 net, pre-registered (#189)]

- [[ch9-at-the-table-2026-10-17]]: two arms on the same 4,800 changed four-double deals. v3dt plays doubles and no trump on field-v3 and pips on the deployed net; v3all plays every declaration on field-v3, so both declarations have one player. `MenuWalt` takes a `twin`, and `WaltPlay.plays` asks its net (field-v3 covers 7 and 9). The net is pinned by SHA-256. 120 batches.

## [2026-10-17 | book | Ch. 9 on field-v3: no trump turns the book's way, doubles trump still costs our planner (#189)]

- [[ch9-at-the-table-2026-10-17]], re-run on Lem's field-v3: 120 of 120 batches. Where the menu changes the declaration it is level overall, −0.010 [−0.028, +0.008] marks/hand. No trump reads +0.024 [+0.002, +0.045], the book's sign. Doubles trump is still −0.067 [−0.100, −0.034], and −0.072 with one player for both declarations, where field-v3 is weakest. The provisional cost was mostly the random field's. A10 is updated, and #201 is the doubles follow-up. Data: HF `book/ch9-field-v3/` (55dd9418, SHA verified).

## [2026-10-17 | lem | Formation (#194): units keep their concept family as they form; an untrained net is the honest floor]

[[lem-formation-2026-10-17]]: six runs (16×8 and 128×64, three seeds), 15 in-run checkpoints each.
0.82 of the wide net's clean units end in the family they first became clean in (null 0.28).
Position and trick units form first, and count and mastery later. Untrained nets already score
0.15–0.28 clean, a floor the shuffled-label chance (0.000) misses. Late-in-the-trick units form
coarse first. Two predictions held, one held pooled, one was wrong, one was ill-posed. Evidence
`lem/formation-2026-10-17/` (9c16180e).

## [2026-10-17 | lem | The width tree (#195): narrow units' counterparts share their family, along one concept's facets]

[[lem-width-tree-2026-10-17]]: each squeezed unit matched to units of wider nets trained from
scratch. Own family in the 3 best matches at 2.4–2.9× random families, for every narrow net against
128×64. The coarse "late in the trick" unit spreads into many wide `last` units, not into the two
seats. The split regression was unfair to the family (pool sizes), and that goes to #200. One of four
predictions held. Evidence `lem/width-tree-2026-10-17/` (27c87534).

## [2026-10-17 | lem | the scope clause: what we learned from this model, not all of 42 (#202)]

After a re-read of the essay on both sides of a compact, Jason added a scope clause to the already-clean test. Our tools and vocabulary may be unable to express what the net finds, and our inputs miss concepts such as player-behaviour history, so every result is scoped to this net, these inputs and this vocabulary. The clause is in [[clean-neurons-42]] and the inventory of what is missing is #202.

## [2026-10-17 | book | the book-interp skill; the clean card carries our position]

- [[clean-neurons-42]]: Jason's position heads the reloaded section (the lessons fit 42 unusually
  well; for 42, superposition is not the right null; no claim about interpretability at large),
  with the book rhyme and the guardrails a compact summary lost (the Tokyo warning first).
- New `.claude/skills/book-interp`: the book charter and the essay as one discipline; fixes major
  problems at once, logs the rest, rolls three logs into a rewrite. The compact hook names it.

## [2026-10-17 | lem | the drop-out order (#196): cleaner to 12 neurons over three seeds; the last words are the trick position]

[[lem-dropout-order-2026-10-17]]: 21 trained and 21 untrained nets at seven widths. Narrower is
cleaner down to 12 neurons (0.633 at 192 → 0.759 at 24 → 0.735 at 12, floors 0.17–0.23). The
drop-out order: `lead` and `late` last, then the trick in front of the mover and the mover's
trump, then count and trump on the table; mastery outside trump needs 136 neurons. Predictions
held 3 of 5: two neurons close 0.28, not 0.40, and two of three 4×2 nets failed to learn and fell
to the floor. Scope: this net, these inputs, list v1. The first two friction logs on the
clean-neuron skill came from this grade.

## [2026-10-17 | lem | naming the narrow nets (#197): 201 of 210 units named; the floor rises with the list]

[[lem-naming-2026-10-17]]: list v2 and Haiku readers name 201 of the 210 live units of the 12- and
24-neuron nets. Readers detect 0.80–0.87 of the units the list can't name, against a null of 0.13.
Of the nine left, seven of the eight that got a reader description are conjunctions of who is
winning the trick and where the mover sits, a vocabulary gap rather than a history gap (#202). The untrained floor is 0.11–0.23 under v1 and 0.28–0.39
under v2, while trained nets barely move, so each share goes against its own list's floor. Three
of five predictions held. Scope: this net, these inputs, these vocabularies. The clean-neuron
skill's third friction log came from this grade.

## [2026-10-17 | lem | causal (#198): switching off a named unit hurts the play where its name says]

[[lem-causal-2026-10-17]]: on three 24-neuron nets, ablating a named unit raises the teacher's
regret where its concept holds for 45 of 45. Among rows where the unit fires, the move changes
more inside the concept for 39 of 45, and the unit's own concept beats a random one for 33 of 40.
This is the first evidence of use rather than correlation. Steering failed: a 99th-percentile
clamp changes 46% of all moves. That is a tools rung, and a dose-response clamp is next. Four of
five predictions held. The clean-neuron skill's fourth friction log came from this result.

## [2026-10-17 | lem | steering is unresolved (#198 closed, #205); the clean-neuron skill folds its first five lessons]

[[lem-causal-2026-10-17]] addendum: adding a matched dose k·σ to named units barely separates
inside from outside their concept. `+` poles hold at the threshold (0.60–0.64), `−` poles were
wrong (0.35–0.44), and the dose-response is monotone for 108 of 108 units. The cost comparison
mixes rows of different difficulty, so matched-row steering moves to #205, and the ablation
result stands. The clean-neuron skill reached its fifth friction log and folded all five in:
- the third rung covers learning, and every share reports its net's gap closed;
- the audit's `mixed` kind is now `unnamed`;
- the floor belongs to its list;
- steering uses matched doses;
- causal rows are named and matched.

## [2026-10-17 | lem-nanogpt | foundations for small history-aware models (#203)]

**Touched pages:** [[lem-nanogpt-foundations]] [[lem-the-teacher]]
**Added:** nanoGPT pin, pour/source audit, lawful observation contract and proposed population-history controls.
**Updated:** Lem's stage-3 route; clean-neuron friction on sequence scope and calibration.
**Questions opened:** first objective, encounter history and population, value semantics and improvement algorithm; no training result claimed.

## [2026-10-17 | lem-observer | a first tiny GPT and a worked hand (#203, #204)]

**Touched pages:** [[lem-observer-2026-10-17]] [[lem-nanogpt-foundations]]
**Built:** `lem/observer/`: a 107,392-parameter nanoGPT-style causal observer, whole-deal splits, checkpointed training and a standalone worked-hand lesson with attention and native MLP traces.
**Measured:** 39.56% next-tile accuracy [39.01, 40.15] on 503 unseen deals; initial twin 3.34%, visible-uniform baseline 29.32% expected. Raw impossible mass remains 17.44%; log loss is about even with visible-uniform guessing. Three registered predictions held; no playing-strength or neuron-meaning claim.
**Evidence:** [frozen run](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-10/tree/242f07beededcd8d1750c6cdda54e72d5449cee9/lem/observer-2026-10-17); checkpoint download hash verified. Full repository check GREEN; browser replay and inspection controls exercised.

## [2026-10-17 | lem-observer | live W&B formation run launched]

**Touched pages:** [[lem-observer-overbake-2026-10-17]] [[lem-nanogpt-foundations]]
**Built:** optional W&B tracking, exact continuation into a new experiment, equivalent-epoch charts, fixed training-probe metrics, sparse formation snapshots and separate final/best test reports.
**Launched:** the same 107k-parameter hatchling from step 2,000 to a fixed 200,000-update target, constant learning rate, no early stop. [Live run](https://forge.coreweave.com/wandb/jasonyandell-forge42/lem-observer/runs/q61r1lm5). Three learning predictions registered; no neuron-meaning result claimed.
**Verified:** 31 Lem tests and affected repository checks GREEN; remote W&B history and formation artifact present. The job is detached and the original lesson remains unchanged.

## [2026-10-17 | 3770c0f8 | Lem observer handoff and next data experiment]

**Touched pages:** [[lem-observer-overbake-2026-10-17]] [[lem-observer-data-scale-2026-10-17]] [[lem-nanogpt-foundations]]
**Updated:** Closed the 200,000-update run, graded its predictions and linked the verified checkpoint archive and interp handoff.
**Added:** Completed the registered 50,000-deal run; paired fresh-deal comparison gained 9.92 points [9.72, 10.11] accuracy at equal updates. Both predictions held; artifacts verified on HF. Interp handoff: #207.

## [2026-10-17 | docs | The two recursions and the observer]

**Added:** [[two-recursions-and-transformers]] traces forward information and backward planning to the Texas-42 math, compares the actual attention and autoregressive equations, and scopes the predictive-coordinate connection.
**Updated:** [[lem-nanogpt-foundations]] routes the synthesis; no new training or Nello implementation.

## [2026-10-17 | docs | A splat prediction target for the observer]

**Updated:** [[lem-nanogpt-foundations]] records the candidate splat input/output contract, uniform worlds versus modeled behavior, and the make-pour random-finish qualification; [[two-recursions-and-transformers]] links the proposed consequence target.

## [2026-10-17 | docs | Keep the splat predictor's input unchanged]

**Updated:** [[lem-nanogpt-foundations]] fixes the selected input boundary: existing viewer-visible tokens only, candidate tiles on the output axis; [[two-recursions-and-transformers]] carries the same decision. Implementation and training remain pending.

## [2026-10-17 | docs | Pretraining and the existing Nello teacher]

**Updated:** [[lem-nanogpt-foundations]] distinguishes completed self-supervised play prediction from planned splat distillation, records the merged Nello-capable Walt, and identifies the remaining training adapter and outcome-contract work.

## [2026-10-17 | pending | Half a million games for the tiny observer]

**Added:** [[lem-observer-corpus-squeeze-2026-10-17]] registers ordinary exposure to the full lawful pours at fixed model capacity.
**Updated:** [[lem-nanogpt-foundations]] routes the run; unchanged inputs and next-tile objective, native formation checkpoints retained.

## [2026-10-17 | pending | Full-corpus observer trained and archived]

**Updated:** [[lem-observer-corpus-squeeze-2026-10-17]] closes the fixed budget, grades prediction results and preserves the formation trajectory; native-unit hypothesis remains ungraded.
**Updated:** [[lem-nanogpt-foundations]] explains why log loss and exact next-tile accuracy can move differently.

## [2026-10-17 | pending | Seat the observer for its first head-to-head games]

**Added:** [[lem-observer-first-h2h-2026-10-17]] registers paired games, an unchanged-input adapter and physical-deal/replay audits.
**Updated:** [[lem-nanogpt-foundations]] connects the first matchup to reward learning and population self-play.

## [2026-10-17 | pending | First observer head-to-head results]

**Completed:** [[lem-observer-first-h2h-2026-10-17]] grades all registered predictions; replay, source-deal exclusion and paired neutral checks pass; frozen games published.
**Updated:** [[lem-nanogpt-foundations]] records the playing baseline for later reward learning.

## [2026-10-17 | pending | Smoke first and reuse Zeb's evaluation methods]

**Updated:** [[lem-nanogpt-foundations]] adopts one-pair H2H smokes and routes Zeb's parity, batch-independence, regret and estimator-calibration methods.
**Changed:** observer H2H defaults to two games; field artifact identity and seat-rotation checks complement the existing information-boundary tests.

## [2026-10-18 | Gus | Canonical sync and frozen exposure protocol]

The completed [[gus-fixed-field-curriculum-2026-10-18]] and
[[gus-staged-outcomes-2026-10-18]] now have canonical tournament records published
and freshly verified in one batch, without rerunning games. The active
[[gus-exposure-budget-2026-10-18]] has a publicly pinned evaluation/replay protocol
before confirmation; training continues with the fixed field and registered budget.

## [2026-10-18 | Gus | Fixed-field exact curriculum construction]

- [[gus-fixed-field-curriculum-2026-10-18]] adds exact rational short-endgame outcomes under pinned G0/Zeb continuation policies, with explicit uniform-root approximation and full independently replayed witnesses.
- Reserved physical roots and deterministic collection batches feed resumable immutable units. Clean training rows are checked against those witnesses; signals, duplicate requests and byte rechecks preserve completed work.
- The existing exact-success trainer gains a matched rehearsal-only control and complete observer-source resume pins. No trained curriculum result or player promotion is claimed by this implementation commit.

## [2026-10-18 | Gus | Fixed-field exact gains and full-hand transfer limits]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-fixed-field-curriculum-2026-10-18]] completes three paired exact-success/rehearsal seeds under unchanged G0/Zeb policies. Fresh finite-model regret improves with retention; fresh full-hand confirmation does not promote a player. Immutable source/counterfactual witnesses, six formation histories/native captures, selected Hub specimens and replayed fixed-competitor games are published. Canonical tournament synchronization awaits its recorded service deadline. [[gus-success-probability-planning]] routes the staged full-hand follow-up; `gus-training` carries the completed result.

## [2026-10-18 | Codex | Gus frozen games and native representation benchmark]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-frozen-benchmark-2026-10-18]] freezes 18 duplicate pairs, 36 games and
11,116 clean actor decisions, with 471 exact finite-model endgames and all 234
potential scheduled deals reserved from future training. Four checkpoint
captures preserve logits, residuals, MLP activations and attention; scoring takes
2.9–4.4 seconds on one CPU thread. G0 reproduces every recorded G0 decision and
both games of its repeated anchor exactly. Runtime/asset hashes prevent silent
H2H protocol changes. Static regression, conditional exact regret and actual
game outcomes retain separate scopes.

The public CC0 HF study is pinned at `df8277f60d2c95ce16dfca9473b8eed58a696c40`:
119 files, 410,609,771 bytes, all freshly downloaded anonymously and hash
verified. `gus-training` now carries the fixed-panel workflow, exclusions,
matched policy-head comparisons and the `clean-neuron` representation handoff.
The affected-suite gate passes all 102 Lem tests plus wiki, license and conflict
checks. Implementation: `cbc47a83`; results and immutable links live on the
experiment page.

## [2026-10-18 | 1ab5d586 | Gus full-hand RLVR and immutable replay]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-full-hand-outcomes-2026-10-18]] completes two matched full-hand GRPO/rehearsal
iterations from the joint splat parent, with fixed G0 partner and Zeb opponents.
The selected follow-up wins 58/128 fresh greedy hands versus 56 parent and 55
control, missing the registered promotion rule; sampled play does not improve.
All 2,048 training hands and the short G0/Zeb/Demon tournament were independently
replayed. Lazy confirmation retains 768 immutable units; 12 reverse-order rechecks
match canonical bytes. The tuple/list false-drift check is repaired and tested.
Full formation/native captures, recovery state, plans and evidence are public;
`gus-training` and [[gus-success-probability-planning]] route the current procedure.

## [2026-10-18 | f87d6edb | Gus: independent deals per outcome update]

- [[gus-independent-root-batches-2026-10-18]] completes a registered four/eight-deal GRPO comparison with a matched rehearsal control. More deals reduce entirely uniform batches from 6/32 to 1/32; fresh greedy wins remain 202/512 versus parent 201/512, without promotion.
- `lem.weights.state_identity` permits lazy evidence reuse only for exact inference tensors and metadata under the same execution recipe; checkpoint-history identity remains separate. Eight targeted tests and actual-game byte rechecks cover the boundary.
- Full recovery, formation, native frozen captures, model releases and all training/confirmation/game replays are preserved publicly. Canonical tournament synchronization remains deferred by its existing shared commit quota; [#223](https://github.com/jasonyandell/mk5-main/issues/223) tracks follow-up.
- The `gus-training` skill records gradient diagnosis, independent-deal cost, inference-state reuse and completion-status authority; installed instructions are synchronized and validated.

## [2026-10-18 | ecd610b7 | Joint Gus releases and pinned Demon evaluation seats]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[tournament]] supports a separately pinned joint tile/splat Gus adapter and
registration command, plus unchanged 100-world root-reuse Demon cardplay under
the common bid30 auction. Existing tile-only source pins and the ordinary roster
remain unchanged. [[gus-tiny-gpt]] now records the autonomous full-trajectory
outcome-training goal; the Demon is an evaluation competitor, never a source of
clairvoyant learning targets. Coordinated dispatch heads-up: issue #221.

## [2026-10-18 | ba31124a | Gus probability reward and lazy frozen continuations]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-success-probability-planning]] now selects direct verified expected
success plus the existing KL/rehearsal recipe; search and future-splat auxiliary
training are deferred. The trainer pins the reward choice and preserves complete
signal/resume state. Frozen anchor supplements append deterministic row/sample
continuations with unchanged nonlearner seating, full recipe identities, atomic
records, replay verification and immutable snapshots. `gus-training` documents
append, resume, recheck and the next matched probability-versus-correctness test.

[[gus-lazy-rlvr-smoke-2026-10-18]] records byte-identical lazy reconstruction,
paired fixed-seat continuations and an eight-round trainer smoke. Evidence is
published at the immutable Hub revision linked there; no strength claim or
model promotion. All 116 Lem tests and the required repository gates passed.

## [2026-10-18 | Lem | Register Gus reward population and depth campaign]

Jason authorized [[gus-population-depth-2026-10-18]] (#213): execute the
[[gus-population-iteration]] protocol to an operational plateau, then add blocks
through 757,184 parameters. The collector, policy-only PPO, replay validation,
block resume, recent-five pool, identity-preserving growth and release loop are
implemented. A fixed 256-hand G0/Zeb development panel drives stopping; a separate
512-hand confirmation panel is reserved. Four-game H2H remains a smoke. This
entry is registration; no learning outcome is claimed.

## [2026-10-18 | ecd610b7 | Gus probability-reward comparison and fixed competitors]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-probability-reward-v3-2026-10-18]] completes six matched runs and fresh
512-deal confirmation. Probability reward does not improve on the binary-reward
control; both improve finite-model regret over the splat parent with retention.
Both scoped specimens and full formation are verified on Hugging Face. Nine
fixed G0/Zeb/Demon faceoffs complete in under60s each, all199 hands independently
replayed; the15 immutable records are published and verified in the canonical
tournament store. No general-player promotion. Issue #222 continues the broader
autonomous goal through full-hand verified-outcome training. `gus-training` and
[[gus-success-probability-planning]] now route to that stage.

## [2026-10-18 | 7747f5c2 | Gus public-terminal reward credit]

- [[gus-public-terminal-credit-2026-10-18]] completes three matched full-hand arms: full credit, unsettled credit and rehearsal. All select initialization; no promotion. The loss-only mask preserves clean inputs and the seven-turn normalization.
- All3072 training hands and2048 confirmation trajectories independently replay;16 reversed-order units reproduce identical bytes. Three final models and the2816-member research bundle are freshly download/hash-verified.
- Twelve fixed G0/Zeb/Demon smoke faceoffs stay below6s. Canonical tournament sync is pending its shared Hub commit quota; complete records remain in the public archive.
- `gus-training` now documents explicit horizons and bundle verification. Further training-signal diagnosis remains in#223.

## [2026-10-18 | Lem | Gus named, published, and its next iteration charted]

Jason named the 500k-deal tiny GPT **[[gus-tiny-gpt|Gus]]**. Published
[jasonyandell/gus](https://huggingface.co/jasonyandell/gus) at `pretrained-v0`
(`37881325748671214bcedddf3953615958eeaaf7`), with safetensors, an adapter-ready
checkpoint, input/output schema, pinned loading example, provenance and scoped
metrics. Anonymous fresh-download hashes and exact tensor/forward parity passed.
The April oracle-era [[gus]] page routes explicitly to this separate lineage.

[[gus-population-iteration]] records the requested latest-five active window and
permanent pinned Zeb. Proposed pilot: 4,096 fresh hands, mixed partners/opponents,
unchanged tokens, policy-only PPO from team outcomes, four-game H2H smoke. The
collector/trainer remain unimplemented; no reward training or new games ran.
Full formation archives are retained, and a smoke cannot promote the incumbent.
Release heads-up: #212; implementation continues under #178/#182/#203.

## [2026-10-18 | 3a6a4af6 | Gus: bounded retention and capacity iterations]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-retention-iterations-2026-10-18]] completes three registered iterations: five short arms, original-task rehearsal, exact finite reward and one-block capacity control. Fresh confirmation supports the small model's scoped endgame gain; extra depth earns no gain, full-game strength remains unestablished. Full formation and native traces are public and anonymously verified. Signal/resume tests and the updated `gus-training` skill preserve the reproducible workflow; no training remains active.

## [2026-10-18 | Gus | Separate initial policy from the outcome reference]

[[gus-staged-outcomes-2026-10-18]] prepares the endgame-to-full-hand comparison. Explicit initial/reference weights keep the KL and retention anchor common, with identity checks, initial-feasibility rejection and tested signal/crash recovery. Older studies retain their published source. No staged model result is claimed yet.

## [2026-10-18 | Gus | Register common-reference staged outcome training]

[[gus-staged-outcomes-2026-10-18]] publishes the four-arm plan before training: three GRPO initializations and a supervised-only continuation, with common original KL/retention reference. All 896 reserved roots exclude 599,687 prior deals. Budgets, selection and fresh confirmation are fixed; the evidence remains a running study, not a promoted player.

## [2026-10-18 | Gus | Staged results and exposure comparison]

Completed [[gus-staged-outcomes-2026-10-18]]: four common-reference arms, no
reward-specific full-hand gain or promotion, full replay and byte-checked lazy
evidence, verified models/archive, and twelve bounded competitor faceoffs.
Training diagnostics motivate [[gus-exposure-budget-2026-10-18]], a preregistered
fourfold exposure test with continuous short-prefix and rehearsal controls.
The `gus-training` skill now carries the path-diversity and prefix-selection
lessons. Canonical tournament synchronization awaits its recorded service window;
verified records are public in the research archive. #223 remains open.

## [2026-10-18 | 14298336 | Gus: outcome update scale and exact-field feasibility]

- [[gus-update-scale-2026-10-18]] completes matched 3e-5/1e-4 GRPO plus a higher-rate rehearsal control. Larger policy movement does not improve the selected player: all arms retain initialization. Every training and unique confirmation hand independently replays; equal selected networks reuse one lazy evidence store.
- A separate training-only probe enumerates rational short-endgame outcomes under the same G0/Zeb continuation policies. It is a proposed new curriculum with an explicit uniform-root approximation, not a trained player or search inside Gus. [[gus-success-probability-planning]] and `gus-training` record the distinction.
- Full-hand completion now updates both live status and report; actual-signal recovery tests preserve completed checkpoint and JSON bytes. Verified model/evidence releases and bounded fixed-competitor games are linked from the experiment; no promotion.
- Previously deferred canonical tournament records from v2–v4 are published together after the service retry window, with exact-byte conflict checks and fresh anonymous verification. No games rerun; prior archive receipts remain intact.

## [2026-10-18 | b8f1e432 | Gus success probability and future-splat planning]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-success-probability-planning]] records Jason's selected reward objective and proposed future prediction/search direction. It separates teacher forecasts from continuation win rates, external search from learned planning, and post-training components; issue #220 tracks the missing fixed-opponent evaluation supplement and bounded pilot.

## [2026-10-18 | 036dc68e | Gus RLVR leads under fixed opponents]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-retention-iterations-2026-10-18]] separates established results from proposed reward-magnitude, data-breadth, replication/retention and earlier-decision tests. It records why two-answer GRPO normalization cancels reward-gap magnitude. Opponent behavior remains fixed; no new runs started.

## [2026-10-18 | G1 | First Gus population generation]

**Updated:** [[gus-population-depth-2026-10-18]] records G1's complete 4,096-hand iteration, 50.00% development score against G0's 51.95%, verified public formation archive, and measured collection/update costs. The registered depth campaign continues; confirmation remains reserved.

## [2026-10-18 | release-test | Selected Gus release round trip]

**Updated:** [[gus-population-depth-2026-10-18]] records the offline selected-versus-latest publication test, exact exported weight/logit parity and completion guard. All 57 Lem tests pass.

## [2026-10-18 | G2 | Second Gus population generation]

**Updated:** [[gus-population-depth-2026-10-18]] records G2's 50.00% development score and verified public model/formation evidence. Two non-improving generations leave G0 as the retained best; training continues under the registered four-generation rule.

## [2026-10-18 | G4 | Gus first plateau and verified growth]

**Updated:** [[gus-population-depth-2026-10-18]] records the depth-two plateau, G3's retained 52.73% development score and G5's 207,360-parameter identity-preserving growth.
**Added:** Independent audit of all 114,688 learner inputs/outputs through G4, public receipts, and a semantic-corruption regression test; final publication requires the complete archive audit.

## [2026-10-18 | G5 | First four-block Gus result]

**Updated:** [[gus-population-depth-2026-10-18]] records G5's completed 207,360-parameter iteration, unchanged 52.73% development score and verified public weights/formation. Depth-four training continues.

## [2026-10-18 | G6 | Gus fixed-panel behavior audit]

**Updated:** [[gus-population-depth-2026-10-18]] records G6's 51.17% development score, verified archive and continued depth-four training.
**Added:** Independent evaluation replay and frozen-player consistency checks; G5 changed 184 hands, trading 14 newly won outcomes for 12 newly lost ones. Audit evidence through G5 is public; all 59 Lem tests pass.

## [2026-10-18 | G9 | Gus grows to eight layers]

**Updated:** [[gus-population-depth-2026-10-18]] records the depth-four plateau, exact 407,296-parameter growth and G9's 52.34% development result.
**Added:** Public verification of all 229,376 learner decisions through G8 and unchanged frozen-player behavior before learner divergence. The best retained development function remains G3's 52.73% specimen; training continues at depth eight.

## [2026-10-18 | G12 | Gus grows to twelve layers]

**Updated:** [[gus-population-depth-2026-10-18]] records the depth-eight plateau, G10's retained 53.13% development score and verified growth to 607,232 parameters.
**Added:** Public progress chart, exact chart values and audit of all 344,064 learner decisions through G12. Chart rendering uses a separate environment; final publication requires a refreshed confirmation chart.

## [2026-10-18 | runtime | Gus campaign execution provenance]

**Updated:** [[gus-population-depth-2026-10-18]] records source hashes per bounded work unit and archives baseline replay/cost evidence. W&B run identifiers use standard UUIDs independently of SDK helper availability.
**Added:** Final-selection publication requires the final-depth plateau and reserved confirmation, preserves the versioned candidates, and verifies the selected public release anonymously.

## [2026-10-18 | 94107270 | Gus iteration costs and twelve-layer progress]

**Touched pages:** [[gus-population-depth-2026-10-18]]
**Updated:** G13–G15 results and public receipts; measured collection, optimizer, panel and smoke costs, separated from queueing and publication.

## [2026-10-18 | a414740b | Gus reaches the final 757k architecture]

**Touched pages:** [[gus-population-depth-2026-10-18]] [[gus-tiny-gpt]] [[gus-population-iteration]]
**Updated:** Fourth operational plateau, exact identity growth to 15 layers, and public audit of 65,536 hands and 458,752 learner decisions. Final-depth training and reserved confirmation remain in progress.

## [2026-10-18 | 55c51eea | Explain identity-grown selections in Gus releases]

**Touched pages:** [[gus-population-depth-2026-10-18]]
**Updated:** Final publication explains whether added depth was trained in the selected specimen and separately links the last fully trained final-depth candidate.

## [2026-10-18 | a9cf6c5c | Complete Gus depth campaign and reserved confirmation]

**Touched pages:** [[gus-population-depth-2026-10-18]] [[gus-tiny-gpt]] [[gus-population-iteration]] [[gus-depth-campaign-evidence-2026-10-18]]
**Added:** Immutable source digest for final model, formation, confirmation and independent verification receipts.
**Updated:** Completed twenty generations through 757k parameters, final selection versus trained specimens, fresh confirmation and audited publication; no playing-strength gain established.

## [2026-10-18 | 507637ba | Gus fixed-contract tournament pilot]

**Added:** [[gus-tournament-pilot-2026-10-18]]: 21 model participant records, a pinned common-bidder Zeb anchor, and 15 duplicate faceoffs / 30 games, each under 60 seconds. All 326 hands replayed; no timeouts or excluded-deal overlap. The existing research archive holds the complete evidence; canonical tournament Hub synchronization is quota-blocked after five participant appends.
**Updated:** [[tournament]] documents the separate bid-30 ladder, immutable source checks, contract restrictions and resume filtering. Full applicable gate GREEN; 112 tournament and 59 Lem tests.

## [2026-10-18 | b3c80377 | Gus training method and independent review]

**Added:** Versioned and locally installed `gus-training` skill, explicitly paired with `clean-neuron`; operations guidance from the completed campaign and an independent forward review.
**Touched pages:** [[gus-training-review-2026-10-18]] [[gus-tiny-gpt]].
**Finding:** Replay of G1/G10/G20 identifies discretionary choices after public make/set settlement; proposed reward-advantage ablation remains unrun. All 160 blocks completed four PPO passes. Script, exact counts and input hashes published and anonymously verified.

## [2026-10-18 | gus | Splat forecasts with the same clean inputs]

Implemented joint tile/weighted-outcome pretraining in `lem/observer/splat/`,
completed the fixed 500k-deal, 200k-update trajectory, and preserved 84 formation
checkpoints. Paired diagnostics favor G0 over the first splat policy; the bounded
16-game smoke offers no promotion evidence. Exact inputs, labels, trajectory,
diagnostics and replayed games are public CC0. [[gus-splat-pretraining-2026-10-18]]
is the completed result; [[gus-tiny-gpt]] and [[lem-nanogpt-foundations]] route it.
The `gus-training` skill now documents this workflow and its `clean-neuron`
companion. No further optimizer updates follow the evaluations.

The separate `splat-v1-20261018` model release passed fresh anonymous verification
of all 11 files and exact parity of both output heads. The old tournament pilot's
canonical synchronization remains pending in #216 after another quota response;
its already published research archive and games are unchanged.

## [2026-10-18 | e8a4566d | Gus exact RLVR and recoverable learning]

**Touched pages:** [[gus-tiny-gpt]] [[gus-rlvr-silas-2026-10-18]] [[gus-modern-learning-recovery-2026-10-18]]
**Added:** Exact rational Silas curriculum, matched GRPO/SFT, real worked update, retention/probe and bounded transfer evidence.
**Updated:** Gus training skill; complete-article attribution; graceful stop and exact resume contracts.

## [2026-10-18 | math-publication | Compact 42 and Walt mathematical notes]

<!-- SPDX-FileCopyrightText: 2026 Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

**Added:** [[mathematical-notes]] — two short source-pinned papers and introduction, with reviewed proof boundaries.
**Updated:** [[suit-algebra-spec]] [[play-phase-algebra]] [[texas-42]] [[strategy-fusion]] [[belief-policy-value-algebra]] [[endgame-equivalence-census]] [[match-equity]] — corrected scope of mathematical claims.

## [2026-10-18 | 5f658043 | Keep the Gus opponent dimension fixed]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-tiny-gpt]] records Jason's fixed-opponent control for the learner/recipe series. [[gus-retention-iterations-2026-10-18]] and `gus-training` keep broader decision coverage under the same behavioral law; evolving populations and the proposed distillation arena are separate future work.

## [2026-10-18 | 77e0dc44 | Gus exposure comparison completed]

**Touched pages:** [[gus-exposure-budget-2026-10-18]] [[gus-success-probability-planning]] [[gus-tiny-gpt]]
**Added:** Verified selected models, full evidence and canonical fixed-competitor records; disclosed one-line audit container correction.
**Updated:** No confirmed gain from fourfold exposure; proposed clean-input value-baseline diagnostic and Gus skill recovery guidance.
**Questions opened:** Can an outcome-trained value baseline improve sequential credit assignment under the fixed field?

## [2026-10-18 | codex-gus | Gus value diagnostic and PPO baseline]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-value-baseline-2026-10-18]] completes the registered frozen-feature
diagnostic: held-out terminal-success prediction improves over fitted priors
and matched random features, without an actor update. Public evidence includes
all chunks, fits, independent audit and actual-signal recovery. The next estimator
in [[gus-success-probability-planning]] is PPO with a separate linear value
baseline, complete returns and unchanged clean inputs/fixed other seats.
Actor and critic recover exactly in CPU interruption tests; the real MPS smoke
preserves trajectories but fails strict actor-weight identity at a small numeric
delta. The training skill records the distinction. No playing promotion.

## [2026-10-18 | codex-gus | Gus book, Silas and Lem tool routes]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

**Added:** [[gus-book-silas-tools]] routes executable verifiers, book assumptions
and native interpretation tools. Separates branch-only construction and the
missing transformer audit bridge from capabilities available on main.
**Updated:** [[gus-tiny-gpt]] routes the synthesis; the fixed-opponent comparison
in [[gus-success-probability-planning]] remains the selected next experiment.

## [2026-10-19 | Gus | Learning charter and partner-awareness questions]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
Jason clarifies the [[gus-tiny-gpt]] charter: learn42 and understand transformers
hands-on; stronger play remains a measurable hoped-for consequence.
[[gus-success-probability-planning]] separates proposed partner-awareness and
whole-game directions from current fixed controls. Skill updated; no new run or
population selected, and completed outcome criteria remain unchanged.

## [2026-10-19 | Gus | Leave-one-out outcome baseline]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
- 2026-10-19: Prepared [[gus-leave-one-out-2026-10-19]] after failed independent sampled confirmation. Trainer v6 adds leave-one-out success advantages inside the existing clipped actor, with analytic estimator and recovery tests. No improved-player claim; registration precedes training.

## [2026-10-19 | Gus | Native cooldown microscope]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

Fresh full Cammarata reread redirects the next bounded step to saved native
mechanisms. [[gus-native-cooldown-2026-10-19]] inspects eight preselected MLP
coordinates across original/constant/cosine formation and an untrained twin,
with pre/post-GELU cards and independently audited small local interventions.
A blank-suit response candidate already exists before cooldown; no global
cleanliness or stronger-play claim. No new games or training. Evidence publicly
verified before this wiki result; the skill preserves the instrument distinctions.

## [2026-10-19 | Gus | Partner-history attention instrument]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-partner-history-2026-10-19]] prepares a fixed-table attention-path diagnostic
following Jason's learning-first steering. Temporary edge attenuation preserves
literal inputs and ordinary inference. Instrument tests cover sham parity,
information-path isolation, cleanup and independent weight renormalization.
Fresh data require verified public registration before execution. No strength claim.

## [2026-10-19 | Gus | Earlier partner-tile paths matter]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-partner-history-2026-10-19]] completed its registered diagnostic on256
fresh fixed-table reference hands. Partner-path sensitivity replicated;
confirmation total variation .09663 [.08514,.10887], with matched seat, half-dose,
last-layer-only, exact sham and untrained controls. All256 hands and629 eligible
outputs audited; public9-file/290-member archive freshly verified. Includes a
literal worked hand. No training, partner-style understanding or strength gain
is claimed. `gus-training` routes to the instrument and its interpretation limits.

## [2026-10-19 | Gus | Public-score readout instrument]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-public-score-probe-2026-10-19]] prepares a bounded fixed-table probe of
already-public score in frozen Gus features. Exact prefix replay supplies
labels; phase/role, orderless tile, untrained and shuffled-label controls remain
separate from the actor. Public registration must precede fresh collection.

## [2026-10-19 | Gus | Public-score probe prediction failed]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-public-score-probe-2026-10-19]] completed896 fresh fixed-table hands and
fitted small readouts with Gus frozen. The predicted final-representation
advantage failed both panels: confirmation margin RMSE14.51 points, metadata
14.10, random controls14.03. No endpoint/layer reselection or playing claim.
All6272 rows/score labels/features audited; independent least squares reproduced
predictions to8.21e-12 points. Public10-file/946-member archive freshly verified.
The wiki and `gus-training` separate accessibility from absent information,
causal use, future-success forecasting and a possible auxiliary learning test.

## [2026-10-19 | Gus | Leave-one-out comparison complete]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
Completed [[gus-leave-one-out-2026-10-19]]:227/512 greedy wins versus parent224,
GRPO228 and rehearsal226. Neither registered criterion passed; no promotion.
All10240 training/confirmation hands audited,96 formation checkpoints preserved,
selected/final exports and batched integration records published and freshly
verified. Skill updated; next study awaits the readout steering window.

## [2026-10-19 | Gus | Fresh blank-lead association test]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-blank-lead-2026-10-19]] tests the microscope's selected layer1/unit65
hypothesis on512 fresh fixed-G0/Zeb hands. Adjusted double-blank lead response
replicates strongly; the broader blank-suit criterion remains inconclusive
because one panel has only5positive/9negative non-double blank-trump roots.
No extra sampling, endpoint change, training or stronger-player claim.
All3584prefixes and10752manual model rows audited exactly; four full units
reverse-byte replayed. Registration06b1f628 and evidence259f8940 publicly
verified in batches. Future training excludes607306roots. Wiki/skill now retain
rare-context support and target-identification limits explicitly.

## [2026-10-19 | codex-gus | Recenter the Gus research loop]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

**Updated:** `gus-training` adds periodic collaborator progress and verified
capability checks, with [[gus-book-silas-tools]] as the route. Pending requests
are read before another outreach; the fixed inputs and other seats remain controls.

## [2026-10-19 | codex-gus | Register matched Gus PPO value comparison]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

**Added:** [[gus-ppo-value-2026-10-19]] fixes three short outcome-training arms,
development selection, fresh confirmation and capability boundaries before training.
**Updated:** [[gus-tiny-gpt]] and [[gus-success-probability-planning]] route the
registered experiment. Other seats and original model inputs remain fixed.

## [2026-10-19 | Gus PPO comparison | Complete fixed-field PPO/value comparison]

**Touched pages:** [[gus-ppo-value-2026-10-19]] [[gus-tiny-gpt]] [[gus-success-probability-planning]] [[gus-value-baseline-2026-10-18]] [[gus-book-silas-tools]]
**Updated:** No fresh playing gain; online critic forecasts worse than prior before fitting. Verified public recovery, native captures, model specimens and canonical smoke records; skill carries the fitting and numerical-audit lessons.

## [2026-10-19 | Gus objective | Recenter post-training on winning]

**Touched pages:** [[gus-tiny-gpt]] [[gus-success-probability-planning]]
**Updated:** Jason's winning objective governs the research loop; imitation and critic scores remain supporting evidence. Future registrations must justify rehearsal, reference KL and retention gates against outcome gains; existing experiments stay intact.

## [2026-10-19 | Gus continuation | Distinguish policy drift from teacher splat retention]

**Touched pages:** [[gus-success-probability-planning]]
**Updated:** Current training already repeats complete hands; verified outcomes train the actor while splat rehearsal retains teacher targets. Current-policy forecast drift, action-conditioned continuation sampling and eventual match training are distinct questions.

## [2026-10-19 | Gus trainer | Enable explicit outcome-only selection and zero imitation]

**Touched pages:** [[gus-success-probability-planning]]
**Updated:** Full-hand v5 declares selection semantics and supports reward training without imitation gradients; frozen-parent KL is independently optional. Recovery and teacher-independence tests cover the unanchored recipe; no new strength finding.

## [2026-10-19 | Gus unanchored | Register outcome learning without teacher anchoring]

**Touched pages:** [[gus-unanchored-outcomes-2026-10-19]] [[gus-tiny-gpt]] [[gus-success-probability-planning]] [[gus-book-silas-tools]]
**Added:** Publicly verified three-arm loss-package comparison; outcome-only selection, fixed inputs/other seats, bounded recovery and untouched confirmation.

## [2026-10-19 | Gus outcome learning | Read out teacher-anchor comparison]

**Touched pages:** [[gus-unanchored-outcomes-2026-10-19]] [[gus-tiny-gpt]] [[gus-success-probability-planning]] [[gus-book-silas-tools]]
**Updated:** Outcome-only selection and loss-anchor removal evaluated on fresh paired hands; no greedy promotion, secondary sampled-policy signal. Verified recovery, native captures and exports. Canonical integration upload waits for the service quota; raw records and its pending receipt are in the verified archive. Skill distinguishes arm identity from optimizer mode.

## [2026-10-19 | Tournament | Batch Hub publication]

**Touched pages:** [[tournament]]
**Updated:** Durable local outbox with immediate local ratings, shared five-minute publication cadence, parent-guarded immutable batches and persisted service cooldowns. Worker chunks and explicit sync use the same queue. No game or policy changes; #224.

## [2026-10-19 | Gus | Resume after publication batching]

**Touched pages:** [[gus-success-probability-planning]]
**Updated:** Jason authorized continuing the loop. Prepared independent sampled-policy confirmation of frozen checkpoints with fresh deals, repeated draws and physical-root uncertainty; no experiment started before the outstanding canonical delivery. Lem/Book requests remain unanswered; Silas #166 remains open. Live ladder workers now acknowledge local queued records and share the publication cooldown.

## [2026-10-19 | Gus | Canonical delivery complete]

**Touched pages:** [[gus-unanchored-outcomes-2026-10-19]], [[gus-tiny-gpt]], [[gus-book-silas-tools]]
**Updated:** The15 immutable tournament records are published in one batch and freshly verified at b2d54393002a549fb1407380852706aaca3a1ddc. No rerun, reselection or promotion. Original service failures remain archived; study and skill now record completed delivery.

## [2026-10-19 | Gus | Independent sampled-policy confirmation]

**Touched pages:** [[gus-sampled-confirmation-2026-10-19]], [[gus-tiny-gpt]], [[gus-success-probability-planning]]
**Created:** Frozen-checkpoint confirmation on512 fresh physical deals, four sampled and one greedy draw each. Public16-file registration verified before execution; bounded resumable evaluation and replay, no training or reselection. Prior canonical delivery and completion addendum verified.

## [2026-10-19 | Gus | Sampled-policy replication did not pass]

**Touched pages:** [[gus-sampled-confirmation-2026-10-19]], [[gus-tiny-gpt]], [[gus-success-probability-planning]], [[gus-book-silas-tools]]
**Updated:**512 fresh deals,10,240 hands:unanchored sampled39.111% versus parent38.965%,+0.146pp95%[-0.732,+1.025]. Neither registered criterion passes; no promotion or endpoint switch. All hands replayed and16 CPU units byte-rechecked. Compact14-file evidence verified at8045ce8d; original directory failure retained.

## [2026-10-19 | First Look | Gus current-lead routing diagnostic]

**Touched pages:** [[gus-first-look-2026-10-19]] [[gus-book-silas-tools]] [[index-experiments]]
**Added:** Verified reused-row circuit result: layer-0 attention drives the measured U65 preactivation response; no exclusive semantics, unit-specific output mediation, or playing gain.

## [2026-10-20 | Gus route/rescue | Final actor-query path and native scalar restoration]

**Touched pages:** [[gus-route-rescue-2026-10-20]] [[gus-book-silas-tools]] [[index-experiments]]

**Added:** Preregistered actor-query versus earlier-query routing and baseline scalar-restoration diagnostic on 48 reused prefixes. The U65 preactivation effect is concentrated in layer-0's second head at the final actor query in both panels. The U65-versus-U193 raw-TV restoration prediction does not hold across both panels; patches differ in magnitude and projection direction. Full audit and immutable evidence are anonymously verified. No new semantics, mediation, training gain or playing result.

## [2026-10-20 | sweep | The July Walt/Hoyt stack shelved: nine branches in attic/ tags, eleven pages kept]

- [[branch-rescue-2026-10]] § The July stack, shelved: Jason's word, "Keep the wiki pages, shelve the code in attic/ tags".
- Rescued to main: [[atlas]], [[hoyt]], [[metal-hoyt]], [[cfr-primer]], [[forty-two-native-object]], [[full-metal-hoyt]], [[fundamental-factorization]], [[hoyt-perf-primer]], [[perf-log]], [[perf]], [[role-threat-tensor]].

## [2026-10-20 | Gus value-versus-routing | Instrument stopped before primary comparison]

**Touched pages:** [[gus-value-routing-2026-10-20]] [[gus-book-silas-tools]] [[index-experiments]]

**Added:** The registered value/routing study is terminally complete as a stopped instrument audit after a numeric/nonfinite assertion and 42 original-parent row/model records (840 intervention cases plus 42 baselines). Failure row is identified from run order as `292:6`; exact condition, error magnitude and failed audit conjunct were not saved. Cosine-final was never measured, so the primary prediction remains unevaluated. The anonymously verified partial archive is linked from the experiment page. No scientific or playing conclusion follows. A separate one-row numerical diagnostic is being prepared under its own registration; it is not a resume of this study.

## [2026-10-20 | Gus value-numerics | Fixed-row diagnostic preparation]

**Touched pages:** [[gus-value-numerics-2026-10-20]] [[gus-value-routing-2026-10-20]] [[gus-book-silas-tools]] [[index-experiments]]
**Added:** A separately scoped fixed-row float32/float64 forward-path diagnostic is in preparation for the row where the prior instrument stopped. No trained response or result is available; the wrapper's raw-shape capture gap must be fixed and independently reviewed before registration or execution.

## [2026-10-20 | Gus value-numerics | Fixed-row precision diagnostic]

**Touched pages:** [[gus-value-numerics-2026-10-20]] [[gus-value-routing-2026-10-20]] [[gus-book-silas-tools]] [[index-experiments]]
**Added:** The separately registered 90-call fixed-row diagnostic found one finite float32 crossing of the unchanged `2e-5` audit at logit 19 (`2.002716064453125e-5`); same-case float64 discrepancy was `2.6645352591003757e-14`. The verified archive and independent saved-array review support local precision/order sensitivity only. The original factorial remains stopped, with its cause and primary prediction unresolved.

## [2026-10-20 | book | #201: the doubles cost lives in thin top doubles; ch9 data republished whole]

- [[ch9-at-the-table-2026-10-17]] follow-up: with ≤1 of 6-6/5-5/4-4 the declared-doubles cost is
  −0.17 to −0.47; with ≥2 it is level. Exploratory, to register; the book's Hand 23 is in a costly
  cell, so the reading is play. HF `book/ch9-field-v3/analysis/`.
- Both ch9 HF datasets had been flattened to one batch; every batch now published, summaries unchanged.

## [2026-10-20 | book | `scenario.hf verify`: count and name every published file, not just one checksum]

- [[publish-data-to-huggingface]] Verify: the Hub must hold exactly the staged files; `scenario.hf
  publish` checks after uploading, and study folders run `scenario.hf verify` (Mayor-approved).
- Why: the ch9 datasets had published one batch each and passed the one-file checksum (#201).

## [2026-10-20 | lem | the first transformer audit (Gus): its untrained units read position for free; training builds declaration and contract units that keep their family]

[[lem-gus-formation-2026-10-20]]: an all-neuron audit of Gus `pretrained-v0`, read-only on Codex's
checkpoints (#203), over 15 checkpoints and three untrained floors, with list v2:
- Untrained Gus units are 0.91–0.94 clean, nearly all by the mover's seat in the trick, because a
  transformer's decision token reads position. Trained Gus (0.517) reads below that floor. This is
  a tools rung, and a position-conditioned audit is filed.
- Training dissolves the free units (0.29 by step 5,000) and builds units named by the
  declaration, the contract and the count. They keep their family, 0.825 against 0.291.
- 3 of 5 predictions held.

The clean-neuron skill's first new friction log since the fold came from this run.

## [2026-10-20 | lem | the conditioned audit (#226): position out, both architectures clean above a near-zero floor; Gus's units keep their family 0.981]

[[lem-conditioned-audit-2026-10-20]]: each unit is z-scored within each play count before its top
1%.
- The untrained floors fall to near zero: Gus 0.014, field net 0.077.
- Trained Gus reads 0.275 and the 128×64 field net 0.406, on different rows.
- Gus's conditioned curve rises from about 0.01 to 0.28 with no U-shape. Its units keep their
  family as they form, 0.981 against 0.266.
- The field net carried position too, about a third of its unconditioned share, so that
  prediction was wrong. Earlier comparisons stand, but earlier absolute shares overstated what
  units name beyond position.
- 4 of 5 predictions held.

## [2026-10-20 | lem | the squeeze holds with position out (#227): 24 neurons 0.549 against 192 neurons 0.406]

[[lem-squeeze-conditioned-2026-10-20]]: the 42 drop-out nets re-read conditioned on the play count.
- The field net at 24 neurons is still cleaner than at 192: 0.549 against 0.406 over three seeds,
  with floors of 0.014 and 0.077. Every width from 12 neurons up is 0.33–0.53 above its floor.
- Below 12 neurons the units do the play count's own job, the mover's place in the trick. A
  conditioned read cannot credit that by construction; unconditioned they are far above their
  floor.
- The last words beyond position are the mover's trump: `holds-boss-trump` and `no-trump-held`.
- 4 of 4 predictions held.

CLAUDE.md's sentence goes to the Mayor with the conditioned numbers.

## [2026-10-20 | lem | matched-row steering (#205): no unit-specific signal; ablation stays the evidence of use]

[[lem-matched-steering-2026-10-20]]: steering cost was compared within each play count and against
five random units on the same rows. It shows no signal specific to a named unit:
- `+` poles: 0.41–0.46 below the random median (0.6 needed);
- `−` poles: 0.49–0.54 above it;
- pooled median −0.0001.

All three predictions were wrong. The test reads cost, not where the move goes, so a
direction-based steering test is the open question. It will be filed once it has a definition.

## [2026-10-20 | lem | the words need data (#207): a 4k-deal observer plays at 0.53 agreement with no nameable units]

[[lem-overbake-units-2026-10-20]]: the overbake observer was trained on 3,988 deals.
- At its validation best it agrees with the recorded move on 0.53 of held-out decisions, but its
  units stay at the untrained floor, conditioned (0.034 against 0.014).
- Overtraining memorizes: agreement falls to 0.43, and the words never form.
- Gus on 500,000 deals formed them after about 10,000 steps.

This is rung 3, narrow data, not mixing. 1 of 5 predictions held. The 50k point is filed.

## [2026-10-20 | lem | the words come with data (#228): from one start, 4k deals 0.019, 50k 0.173, 500k 0.237]

[[lem-words-need-data-2026-10-20]]: the 50,000-deal observer is the middle point between the
overbake run and Gus, from the same seed-42 initialization.
- At step 20,000 the conditioned share is 0.019 on 4k deals, 0.173 on 50k and 0.237 on 500k.
- The 50k run forms words from step 2,000, and they keep their family (0.978 against 0.233).
- 4 of 4 predictions held. More data adds words without mixing them.

## [2026-10-20 | lem | the squeeze on pour A (#199): narrower is cleaner with every declaration, and doubles trump is the declaration a narrow net keeps]

[[lem-squeeze-pour-a-2026-10-20]]: 12 field-v3 nets on pour A, read conditioned.
- The shares are 0.504 at 192 neurons, 0.626 at 24 and 0.677 at 12, against floors of 0.04–0.14.
- `trump-is-doubles` survives to 12 neurons after every pip trump is gone, which is the opposite of
  my prediction.
- No trump never gets a clean unit.
- 3 of 4 predictions held.

## [2026-10-20 | lem | the sharper family statistic (#200) fails its calibration: permuted-family nulls set the bar too low]

[[lem-family-statistic-2026-10-20]]: corrected for base rates, family size and lumpiness, the
coarse-versus-mixed statistic scores 0.583 on untrained nets and 0.425 on shuffled labels, not 0.5.
Trained nets are no higher than their untrained twins (16×8: 0.518 against 0.601). Concepts of one
family co-occur, so a null that permutes family labels sets the bar too low. The squeeze's and the
width tree's family claims are now "not yet shown against untrained twins" (#229), and both pages
carry a correction. The clean shares and narrower-is-cleaner are unaffected. 0 of 4 predictions
held.

## [2026-10-20 | book | #201 registered after a fresh framing review]

The #201 thin-top-doubles confirmation is sealed on [[ch9-at-the-table-2026-10-17]] (v3dt, fresh seeds 5261–5380). A fresh Opus reader read the book's Ch. 9 first and found thin/deep is our cut and the menu prices doubles without trump losers (#230); the registration gained book-native secondaries (the 6-6; the 6-6 and 5-5) and an honest meaning paragraph. The book-interp skill now carries the review step.

## [2026-10-20 | mayor | interp experiments get a fresh read of the source before they're sealed]

- [[standing-desks]] house rule (Jason): after the proposal is written, one Opus subagent reads
  Cammarata's article itself (not [[clean-neurons-42]]) and reviews the proposal against its
  framing. The desk adjusts, then seals. This is allowed even on a usage diet.

## [2026-10-20 | lem | coarse or mixed (#229): void by its own rule; the planted controls did not separate]

[[lem-coarse-or-mixed-2026-10-20]], the first registration reviewed against the essay before
sealing. It used planted folds (two units merged in a trained net's weights) as positive controls
for mixed and coarse, and read routes in and uses out. The controls overlapped:
- routes in cannot tell a merge of mutually exclusive values (`lead` + `last`) from a fold of
  unrelated ones, which is the essay's own-route point;
- uses out separated only partly.

So the instrument is void and nothing is concluded. A uses-out instrument is filed.

## [2026-10-20 | lem | read by origin, narrow nets' broadened units are mostly grown; two candidates await observer checks (#231)]

[[lem-unit-origin-2026-10-20]]: across six formation runs, each broadened unit's own checkpoints
show how its second concept arrived.
- At 16×8, 16 of 21 resolved units sprouted it or were born coarse, and 24 of 27 have a layer-2
  reader of the union. At 128×64, 248 of 271 did.
- The 16×8 non-local share (0.238, prediction wrong) is mostly the mover's seat values, which can
  have no bridge rows.
- Two units pass parts 1–3 of the sealed refutation clause, and their observer checks are filed.
- 3 of 4 predictions held. The registration was reviewed twice against the essay's full text.

## [2026-10-20 | mayor | six small fixes from a fresh read of Anthropic's model and Claude Code guides]

- CLAUDE.md imports AGENTS.md (Claude Code reads AGENTS.md only when there is no CLAUDE.md), adds
  "When compacting" (what a summary must keep), and allows in-session checklists.
- [[standing-desks]]: restarts include compactions; documents get no filler; one message per handoff,
  no acks, since each message wakes an idle desk.

## [2026-10-20 | mayor | tidy: seven off-topic skills and a stale subagent retired]

- Retired from `.claude/skills` and `.agents/skills`: ecological, volcano-plots, survival-forest,
  minirocket, word2vec, pymc, umap (generic data-science packs, unused here). Also retired
  `.claude/agents/analytics-engineer.md`, which pointed at a WSL path. Every listed skill costs
  context on every turn. They can be restored from the tag `attic/skills-2026-10-20`.

## [2026-10-20 | book | #201 confirmation: thin top doubles cost more, the book's two-high cut does as well]

On fresh seeds (120 batches, [[ch9-at-the-table-2026-10-17]]) the menu's doubles-trump cost is larger in thin hands: thin − deep −0.119 [−0.196, −0.042] (hit), but deep hands cost too (miss), the book's 6-6 and 5-5 split did as well (−0.124, registered blind), and the 6-6 alone did not separate. The arm's no-trump read at the book's sign did not replicate. Our menu omits trump losers (#230), so not a verdict on the book. Data: HF `book/ch9-201-confirm/`.

## [2026-10-20 | lem | the two mixed-unit candidates are artifacts of the conditioned instrument (#232), and the instrument needs a fix]

[[lem-lead-units-2026-10-20]]: read upstream and downstream, both lead-plus-trick-state candidates
come out unresolved, not mixed. Their "lead" halves barely fire in raw terms (0.00014 and 0.127 of
max). Conditioning z-scores each play count separately, so noise in strata where a unit is nearly
silent fills its top set. That flaw reaches every conditioned read, the CLAUDE.md headline
included. Its size is unmeasured, and the fix plus a re-run of #227 is filed. 2 of 4 predictions
held.

## [2026-10-20 | lem | the headline re-read raw (#233): 24 neurons 0.695 vs 192 neurons 0.542 against list v2, one seed pair reversed]

[[lem-fixed-conditioning-2026-10-20]]: read raw with a play-count baseline in the labeller (which
replaces conditioning), against list v2.
- The field net at 24 neurons averages 0.695 clean against 0.542 at 192. One of three seed pairs
  reverses, and the floors are 0.375 against 0.276.
- Gus is 0.312 against a floor of 0.014.
- The pooled conditioning still leaves near-silent top rows in 21% of 128×64 units, so it is
  retired.
- 2 of 5 predictions held. The headline now says what it measures: fit to our list, not "coarser,
  not mixed".

## [2026-10-20 | claude | lem: the after-compact hook reloads the essay's words, and the card leads with the work]

- Diagnosis (Jason, 2026-10-20: after one compact, models drop the article's words, revert to
  priors and test off-path): the essay postdates every model's training, so what a compaction
  summary drops is refilled from the superposition literature. The hook reloaded only our card's
  guardrails, about 1,650 words with no sentence of the essay and 19 uses of the prior's terms.
- `.claude/hooks/after-compact.sh` now reloads six method sections from the local verbatim copy
  (Cars and Animals, Recursive Generalization, How I Think About Neurons, What I Mean by Clean,
  Motifs Over Monosemanticity, What a Solution Might Look Like), checks it against SOURCE.txt's
  sha256, and says plainly when the copy is missing. The copy stays local and uncommitted.
- [[clean-neurons-42]] gains "The work": the essay's loop (label, circuit, motif, formation,
  steering, look harder) and the unit paper as the artifact. The hook reloads that section; the
  guardrails stay on the card.
- CLAUDE.md: Lem sessions hand off and restart rather than compact.

## [2026-10-20 | claude | lem: unit paper 1, the 16×8 s0 net's unit 5, is an "I play last" dial, not a partner-winning detector (#235, #236)]

- The first unit paper ([[lem-unit-partner-has-it-2026-10-20]]), registered, reviewed against the
  essay's full text, sealed, then run. It is a calibration unit for the loop. `lem.probe unit` is
  new: a seat × winner table, the circuit in and out, formation, steering read by where play goes
  (take and smear), and an input flip.
- Read R labels the unit `partner-winning` at 1.000. Read raw, it fires at last seat for every
  winner (0.91 / 1.00 / 0.74) and is shut at third seat even with partner winning (0.002). It is a
  dial: partner > LHO > RHO. The play-count baseline can never grant `last`, so read R named the
  dial's peak (#236).
- Steering by where play goes: at k = 1, Δtake −0.149 [−0.151, −0.147] and Δsmear +0.126. But the
  15 other units nearly match, so the measure needs a layer-mean null. The unit carries 0.80 of an
  input flip's take shift and 0.15 of its smear shift. 4 of 9 predictions held.
- A correction on [[lem-unit-origin-2026-10-20]]: list v1's `late` is "fifth trick or later", not
  third ∪ last, so the seat-union units there are open.

## [2026-10-20 | Gus | Fixed-checkpoint transfer registered]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-contingent-transfer-2026-10-20]] registers parent/masked-final512/CE-final512 on128 fresh finite roots after near-complete known-example acquisition in [[gus-contingent-maskfit-2026-10-20]]. No training, checkpoint selection, full-hand stage or promotion. One4096 source pool; pooled128 sole gate, two64 cohorts descriptive. Seven synthetic tests and independent source review cleared; public registration80d9993c2a7efa181f9b916fe2cb3b952578d52d verified11files/53members before launch. All624843 reservations remain exclusions. Earlier held-out gate stays failed. Capability refresh found no required field/verifier change.

## [2026-10-20 | Gus | Fixed transfer criterion failed]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-contingent-transfer-2026-10-20]] completed128fresh finite roots. Masked-final51236.5188%, parent35.9649%, CE-final51235.9172%; paired improvement intervals cross zero against both. No training/selection/fullhands/promotion. Twelve collection and one evaluation segments closed normally;1,670,510independent saved-data checks passed. Verified evidence28d0d8ed3b6d736f3d1323014749f4201c261e34 preserves97,477new members; no native student/transition replay claimed. All624843reserved deals excluded. Known TRAIN lessons remain acquired; reliable fresh transfer is unestablished. Partner play/table talk is a proposed source of concrete decision-node questions, not current evidence.

## [2026-10-20 | Gus | Masked teaching breadth preparation recovery]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

Selected a prospective64-to128 TRAIN-root comparison at the same maskedCE512-update budget after [[gus-contingent-transfer-2026-10-20]]. No new scientific result or public registration. Ten synthetic tests passed, but real metadata preparation rejected a reused parent value absent from the immediate archive: maskfit intentionally references its earlier byte-identical source. Its transitive provenance chain must be checked explicitly before retrying. Preserved source/log/inspection at `scratch/lem/gus-contingent-maskbreadth-v1/preparation-v3`; recovery instructions in RECOVERY.md. No new pools or controller; existing624843 reservations unchanged. Independent full source review remains unfinished after collaborator usage-limit errors. Updated gus-training live routing; completed studies and the published Site remain unchanged.

A prospective repair now validates the full original-archive chain rather than requiring duplicate publication. Eleven synthetic tests and a read-only check of32 actual parent-value chains pass; no preparation retry or scientific run. Full independent source review remains required.

Independent review then cleared the repaired source, and metadata preparation succeeded. An additional fresh-process import-order failure was caught and repaired before launch; preserved in preparation-v4. [[gus-contingent-maskbreadth-2026-10-20]] is now publicly registered, sources frozen, with630987 reservations. No scientific result yet.

## [2026-10-20 | Lem | Gus U65 formation trajectory]

**Touched pages:** [[gus-u65-formation-2026-10-20]] [[gus-book-silas-tools]]
**Added:** registered checkpoint-trajectory result; endpoint direction supported in both reused panels; immutable result archive freshly verified
**Updated:** experiment catalog and Gus/Book/Silas route

## [2026-10-20 | Lem | Gus: resume with an offline contingent teacher]

Jason selected continuation-based discovery of better contingent decisions,
followed by direct Gus policy training. The loop is active again. Preparation
targets a small bid30 two-decision endgame under fixed G0/Zeb, with exact
information-cell planning and independent complete-policy replay. No new
teacher or training result yet; no auxiliary forecasting detour.
See [[gus-success-probability-planning]] and the `gus-training` skill.

The earlier [[gus-u65-formation-2026-10-20]] report now has an interactive saved
training trajectory on the same owner-private Site. Scientific data were reused;
all new controls and the phone layout were checked.

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## [2026-10-20 | claude | lem: unit paper 2, the net's messiest pole is the open side of a clean gate whose silence plays the double (#235)]

- [[lem-unit-big-double-2026-10-20]]: 16×8 s0 unit 13 (L1+013 `void-in-led` 0.766 partial;
  L1−013 `x:hand:14` 1.000). Registered after a raw read, reviewed against the essay's full text,
  sealed, then run. `run_gate` adds a layer-mean null, near misses and a raw-bit floor.
- The unit is off exactly when I hold canonical tile 14 and open otherwise. It reads the slot, not
  the tile (gap ratio 5-5 : 4-4 = 1.005), and other doubles don't move it (≤ 0.038 of the gap).
- Steering it up where I hold the double drops playing it by 0.332, own − layer −0.318
  [−0.321, −0.315], and leading it by 0.651. That is the first steering result clearly specific to
  a unit. The walker reading lost: an open gate favours the double's suit.
- 2 of 5 predictions held. Formation: it nearly died, returned as the gate between steps 3k and 10k,
  and was briefly a seat unit on its open side.

## [2026-10-20 | Lem | Gus: better contingent teacher, transfer still open]

[[gus-contingent-teacher-2026-10-20]] completed in ten capped segments.
The exact information-cell teacher improves 15/32 fresh test root policies;
development selects teacher-arm initialization, so no learned improvement or
full-hand run follows. A worked hand shares the parent's first 3-1 play but
corrects a later 4-1 to 5-3 choice after observed play. Independent saved-data
audit reconstructs selection and the failed finite gate.

The TRAIN-only signal review finds 87.6984% of sampling mass on all-action-Q
ties and 4.2379% on strict parent corrections. This motivates a separately
registered expected-Q-regret versus teacher-label-CE comparison, with fresh
evaluation deals, unchanged clean inputs and fixed G0/Zeb. Dilution is a
hypothesis, not an established cause. The loop is active; no wait for replies.

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## [2026-10-20 | Lem | Gus: cost-sensitive contingent-policy comparison]

[[gus-contingent-cost-2026-10-20]] prepares a separately reviewed successor using only the original32 TRAIN roots and622 exact-Q rows. Cost loss is compared with teacher-label CE; fresh development/test deals and full-policy success remain the judge. The original teacher pilot remains complete with no learned-player gain.

## [2026-10-20 | Lem | Gus cost comparison stops before transfer test]

[[gus-contingent-cost-2026-10-20]] completed64updates in both arms and fresh development selection, then exhausted512reserved test deals at24eligible roots against a32-root quota. All8segments closed. The finite transfer endpoint remains UNEVALUATED: no pool extension, smaller substitute test, full hands or promotion. Saved-evidence audit reconstructs selection,622reused Q rows and all512screen receipts, with raw/canonical hash conventions and auditor construction failures preserved.

The next selected preparation asks whether five fixed saved policies learned their TRAIN corrections at all. It uses existing exact supports and field caches, no new training or testdata. Lem/Book/Silas refresh found no new capability needed; Book request remains pending. Keep the prize: discover better contingent decisions, then train Gus on them.

## [2026-10-20 | claude | lem: unit paper 3, one gate for two tiles that writes opposite things about them (#235)]

- [[lem-unit-lead-brake-2026-10-20]]: 16×8 s0 unit 0, shut when I hold the 6-5 or the slot-14
  double. Steered up it brakes the 6-5 (own − layer −0.378 on leads) and lifts the double (+0.431).
- It is the counter-route of paper 2's bit (route share +0.183, the largest positive). Units 0 and
  13 feed layer-2 unit 3 with opposite signs, which is why flipping `x:hand:14` barely moves play.
- 0 of 5 predictions held. The draft's guess (counter-route) was right. The review caught a
  contradiction and the fix kept the wrong premise. Lesson: when two predictions contradict,
  suspect their shared premise.
- `route` (share, alone, margin, pair interaction) is in `lem/probe/unit.py`. Next: reader 3.

## [2026-10-20 | Lem | Gus TRAIN acquisition diagnostic]

[[gus-contingent-cost-2026-10-20]] is stopped and fully delivered; transfer is unevaluated. [[gus-contingent-fit-2026-10-20]] publicly registered five fixed saved policies, 32 original TRAIN roots and exact continuation regret before launch. No new training, field calls or replacement held-out test. Independent review and five synthetic tests passed; two capped resumable segments. No player promotion.

## [2026-10-20 | Lem | Gus learns TRAIN corrections with collateral errors]

[[gus-contingent-fit-2026-10-20]] completes all 3110 native captures and 160 exact TRAIN policy/root values in one short segment. Both final students repair 14/18 strict errors; cost introduces four new non-flat errors and CE one. TRAIN success reaches 37.6558% for CE final versus parent 36.1636% and teacher 38.6310%. Independent saved-data audit passes 187637 checks; public evidence verifies 9 files/6565 members. No training or new field calls, no held-out claim, checkpoint reselection or promotion. The stopped cost transfer remains unevaluated.

## [2026-10-20 | Lem | Register broader contingent teaching]

**Added:** [[gus-contingent-breadth-2026-10-20]] — fixed-budget32versus64rootCE, immutable narrow control and fresh evaluation; publicly registered before launch.
**Updated:** [[gus-tiny-gpt]] and gus-training route to the running comparison; completed acquisition and prior transfer stop remain separate.

## [2026-10-20 | Lem | Broader contingent teaching does not establish transfer]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-contingent-breadth-2026-10-20]] completed eleven registered scientific segments. Development retained wide step0; fresh32-root exact finite success matches parent38.6768%, versus narrow39.1109%. Wide−narrow−.4340pp, paired95[−2.4657,+1.0069]. Gate failed; no full-hand run, reselection or promotion. The independent saved-data audit passed557955checks; four inspected auditor schema failures remain archived. All613323reserved deals stay excluded. Updated[[gus-tiny-gpt]] and the gus-training skill with results and saved-cache lifecycle guidance. More roots at fixed updates also reduces repetition per root; this result does not establish a capacity limit or refute broader teaching.

## [2026-10-20 | claude | lem: unit paper 4, the switch the net's off-double leads run through (#235)]

- [[lem-unit-lead-doubles-2026-10-20]]: 16×8 s0 layer-2 unit 3, the reader where papers 2 and 3
  meet. `run_reader` is the layer-2 unit loop. Its down arm ablates the unit where it is on, ranked
  against every other unit ablated where *it* is on.
- Ablating it cuts off-double leads by 0.686 (base 0.757). No other layer-2 unit moves them by more
  than 0.147.
- Trump length dims the gate (R² +0.359 within trick number; doubles held +0.065). Wherever it is
  on, it carries 0.88–1.00 of the doubles' leads. Short in trump with no double, it still fires
  (0.975).
- 3 of 5 held. Its doubles' leads go mostly to other off tiles, not trump (0.297). "When" and
  "what" were born together between steps 300 and 1k.

## [2026-10-20 | gus | More practice on discovered contingent decisions]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
**Added:** [[gus-contingent-practice-2026-10-20]] — prospective longer optimization on the same exact teacher lessons.
**Updated:** [[gus-tiny-gpt]] routes the new comparison; completed breadth remains closed.

## [2026-10-20 | gus | Preserve practice startup failure and collected evidence]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
**Updated:** [[gus-contingent-practice-2026-10-20]] — stopped before new updates; collection and original failure independently audited and published.
**Updated:** [[gus-tiny-gpt]] — transfer remains unevaluated; separate inspected recovery preserves the original experiment budget.

## [2026-10-20 | gus | Register minimal practice recovery without resetting budget]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
**Created:** [[gus-contingent-practice-recovery-2026-10-20]] — exact saved collection reused; full serialized startup tested; failed attempt still consumes budget.
**Updated:** [[gus-tiny-gpt]] — original failure preserved, separately registered continuation launched after independent review.

## [2026-10-20 | gus | Finish the registered longer-practice comparison]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
**Updated:** [[gus-contingent-practice-recovery-2026-10-20]], [[gus-tiny-gpt]] — 448 new updates completed, long selected step0; no primary improvement or promotion. Short control secondary finite-model lead requires confirmation. Independent saved-data audit passed 1,249,974 checks; new evidence freshly verified; same owner-private report updated. Original failed attempt retained. Skill routes completed receipts and an unselected flat-mask candidate.

## [2026-10-20 | claude | lem: unit paper 5, a trump counter that opens trumping in (#235)]

- [[lem-unit-no-trump-yet-2026-10-20]]: 16×8 s0 unit 7, the doubles switch's largest input.
  `run_trick` builds the concept list v2 lacks ("trumps on the open trick") from the record.
- On-rate falls in a staircase: 0.954 with no trump on the trick, 0.361 with one partner trump,
  0.231 with one opponent trump, ≤ 0.009 with two. Opponents' trumps weigh about twice as much.
- Where I can trump in, ablating it cuts trumping in by 0.411 (base 0.797), the largest of the 16
  units, each ablated on the same rows.
- 1 of 5 held. The label predictions assumed a bit and missed narrowly. Read R's `trump-led` names
  the deepest rows, not the none-vs-one boundary where the job lives (#236, #202).

## [2026-10-20 | gus | Teach consequential preferences without flat-action targets]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->
**Created:** [[gus-contingent-flatmask-2026-10-20]] — Jason selected exact flat-row CE masking. Same TRAIN lessons and full512 batch stream; ordinary CE reused; fresh development/test; no outcome yet.
**Updated:** [[gus-tiny-gpt]] and gus-training skill route the registered controller. Nine synthetic tests, exact public reuse and source review passed; original pre-registration helper failure retained. Lem/Book/Silas capability refresh found no changed prerequisite. Registration publicly verified before launch.

## [2026-10-20 | Gus | Flat-row masking has favorable estimates but fails the improvement gate]

<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-contingent-flatmask-2026-10-20]] complete. Fresh64finite success masked42.3121%, ordinary CE40.3714%, parent39.5703%; both paired improvement intervals cross zero, registered gate failed, no full-hand test or promotion. Twelve closed segments and1,041,834saved-data audit checks; new evidence1630bd6b59ba6933d720b9c6fb1b8233b9fa7c8f freshly verified. All620747reserved deals excluded. Same owner-private First Look report updated; no next experiment selected.

## [2026-10-20 | claude | lem: unit paper 6, keep your count off their trick (#235)]

- [[lem-unit-theirs-2026-10-20]]: 16×8 s0 unit 14, #232's C1, read whole with `run_winner`.
  Two additive terms: an opponent's off double on the trick (+15k) and partner winning (−21k).
  Partner's term wins when both apply (mean z −2,475 when partner has trumped the double).
- Its use: where an opponent's double wins and nothing of mine can, ablating it raises count given
  away from 0.044 to 0.426, rank 1 of 16. In trumping in it ranks fourth; unit 7 leads there.
- 3 of 5 held. The double term was in the random initial weights; the partner shut-off grew last
  (epoch 10), the reverse of the registered order.

## [2026-10-20 | Gus | Known contingent corrections acquired]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

[[gus-contingent-maskfit-2026-10-20]] completed and independently saved-data audited: masked final512 repairs71/72 known corrections with one new other-nonflat error; exact TRAIN43.0605%, teacher43.1126%. Occupancy locates both errors on reached paths. No new training or roots; prior held-out gate stays failed, no reselection/promotion. Verified compact evidence and owner-private report published.

## [2026-10-20 | claude | lem: the six unit papers, filed back to the card (#235)]

- [[clean-neurons-42]] Status gains a table of the six unit papers on the 16×8 s0 net (L1 5, 13,
  0, 7, 14; L2 3): each one's verb, use and score.
- Also five lessons that carried across them: read steering by where play goes against the layer;
  the pole is not the job; layer-1 units are graded sums; growth was never a merge; when
  predictions contradict, suspect the shared premise.

## [2026-10-20 | claude | lem: the audit reports what the baseline excluded and the on/off match (#236)]

- `lem/probe/audit.py` adds two report-only columns per pole, beside the label (never used to
  classify):
  - the best concept the play-count baseline excluded;
  - the concept, or its negation, that best agrees with the unit's on/off, against the agreement
    of a constant.
- On 16×8 s0 the labels are unchanged, and the columns recover the unit papers' hand findings:
  - L1+005 `last` (excluded 1.00; on/off 0.971 against chance 0.800);
  - L2+003 `lead` (0.96; 0.911 against 0.605);
  - L1±014 `¬partner-winning` (0.831);
  - L1±007 `¬trump-led` (0.925), where list v2 lacks the true boundary (#202).
- Reproduce with `python -u -m lem.probe audit SAMPLE LABELS OUT --net NET --baseline n_plays --shuffles 0`.

## [2026-10-20 | claude | mayor: desks are background sessions after the reboot; the Lem frame is gated by session id]

- The machine rebooted at 18:17 CDT and took the tmux server, every desk, the ladder and the
  watcher with it. The desks came back as `claude --bg --resume <id>` sessions; the ladder and
  watcher were restarted by the Mayor.
- `.claude/hooks/after-compact.sh` gated the Lem essay reload on a tmux session name, which a
  background session doesn't have, so every desk would have paid for the ~4,300-word frame at
  each compaction. It now reloads the frame only for a session whose id is listed in
  `scratch/lem/sessions` (local, gitignored), or a tmux `desk-lem`; everyone else gets one line.
- [[standing-desks]] records the new launch form and the session list.

## [2026-10-20 | archive | the Gus bid-30 pilot synced to the canonical tournament store (#216)]

- 31 missing records added in one commit (`9d02d5a3`): 17 participants (G5–G20) and 15 faceoffs in
  `faceoffs/marks7-bid30/20261018/`. All 37 checked anonymously against the manifest. The table
  built from the published bytes matches the pilot's exactly.
- Touched: [[gus-tournament-pilot-2026-10-18]].

## [2026-10-20 | book | the book's surface count for doubles trump, encoded and unread (#230 A)]

`arena.hand_metrics.ch9_doubles_loss` counts what a doubles-trump hand can lose the way Ch. 9 does: trump losers, each open off's worst count (its own included), a point per trick. It matches the book's tallies on Hands 23–25 (checked privately; the tests use synthetic hands). No player reads it, so every ledger is unchanged. [[book-assumptions]] A10 now says the menu's ceilings omit these terms, and that the no-trump read at the book's sign did not replicate (#201).

## [2026-10-20 | claude | lem: unit paper 7 registered: 16×8 s0 unit 8, the deepest list-v2 gap (#235, #202)]

- [[lem-unit-pull-trump-2026-10-20]] is registered and sealed after a fresh-context Opus review of
  the essay's full text. The review moved the label from trump length alone to two candidate verbs:
  a brake on leading trump, or "trump is still contested".
- The instrument is `run_lead` in `lem/probe/unit.py`, run with `python -m lem.probe unit … --lead`.
- Disclosed on the page: a smoke test exposed seed 0's formation, so formation is read off, not
  graded.

## [2026-10-20 | claude | lem: unit paper 7 graded: 16×8 s0 unit 8 is a dial on trump still out against me (#235, #202)]

- Predictions 1, 3 and 5 held. Prediction 2 held on sign and missed on rank: unit 2 is the larger
  brake on leading trump. Prediction 4 missed on followers: 4+ trumps in hand shut the unit
  0.12–0.25 of the time.
- Its graded variable is the trumps neither mine nor played: R² 0.525 on leads, and held + gone
  0.793. The lead subtracts. Forced on, the net leads trump 0.330 less and leads off doubles and
  count instead.
- The #202 κ 0.02 gap is vocabulary: list v2 has no count of trumps out. The candidate is
  `trumps-out-count`.
- Evidence is on HF at `lem/unit-pull-trump-2026-10-20/`, in [[lem-unit-pull-trump-2026-10-20]].

## [2026-10-20 | f9d9fe1 | Gus historical choice teaching wish]

**Touched pages:** [[topics/gus-historical-choice-wish|gus-historical-choice-wish]] [[topics/gus-continuation-teaching-tools|gus-continuation-teaching-tools]]
**Added:** IDEATED history-conditioned choice-value and consequential-fork teaching wish; explicitly not built and no training restarted.
**Updated:** [[topics/gus-continuation-teaching-tools|gus-continuation-teaching-tools]] routes to the wish.

## [2026-10-21 | Gus | Broader contingent teaching result]
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

**Updated:** [[gus-contingent-maskbreadth-2026-10-20]] completed; fresh narrow contrast favorable, parent uncertainty keeps combined gate failed. [[gus-tiny-gpt]] and training skill route to verified evidence; no full-hand test or promotion.

## [2026-10-21 | pending | Gus continuation teaching tools]

**Added:** [[gus-continuation-teaching-tools]] — native solver, generation and pour inventory; Rust counted-belief extraction is the preferred bridge candidate, not an integrated G0/Zeb teacher.
**Updated:** [[gus-tiny-gpt]], [[gus-book-silas-tools]] — stopped loop and current capability route; Silas constructors remain on open PR #166.
**Questions opened:** whether richer four-tile lessons transfer; no new experiment or training launched.

## [2026-10-21 | claude | lem: unit paper 8 registered and sealed: 16×8 s0 layer-2 unit 4, a dial on feeding the trick (#235, #202)]

- Raw read: on 0.987; its off tail is RHO holding a trump lead (third seat 0.37–0.48 off). While on
  it is a dial on who holds the trick (R² 0.62 on follows). Its canonical push holds the boss trump
  back and lays slots that carry count only under declarations 0–4.
- Six graded predictions, among them the rank of its feeding vote under 1–4, a division by
  declaration, and `can-take-it` separating "count welcome" (A) from "feed, don't take" (B).
- Reviewed against the essay's full text by a fresh Opus, which found two row-set bugs and two
  predictions that couldn't lose, all fixed. [[lem-unit-count-on-it-2026-10-21]], `run_count`.

## [2026-10-21 | claude | lem: unit paper 8 graded: 16×8 s0 layer-2 unit 4 is the net's "feed partner's trick" unit under ones–fours (#235, #202)]

- Predictions 1, 2, 3 and 5 held. Under declarations 1–4, ablated where partner holds the trick,
  count played falls 0.669 → 0.086 (−0.583 [−0.589, −0.575]), rank 1 of 8. L2 2 does the same job
  under 5–6.
- 4 missed narrowly: partner's trump lowers the dial 0.265 of an opponent's trump-lead dip, against
  a bar of 0.25. 6 missed: verb B ("feed, don't take") lost to A. The dip holds where I cannot take
  the trick back (0.894).
- The #202 κ 0.00 is a 1.3% tail of a dial. The v3 word is `trick-holder-kind` × seat (R² 0.640).
- The card's synthesis now has papers 7 and 8. Evidence is on HF at
  `lem/unit-count-on-it-2026-10-21/`, in [[lem-unit-count-on-it-2026-10-21]].

## [2026-10-21 | claude | lem: unit paper 9 registered and sealed: 16×8 s0 layer-2 unit 1, leading the top off double under fives and sixes (#235, #202)]

- Raw read: on 0.201, at 0.96–0.99 of leads under fives and sixes and about 0.05 elsewhere. Its gate
  is "slot 14 holds no ten" (L1 15, `x:count:14`). Its canonical push leads slot 20, the top off
  double (the 6-6, or the 5-5 under sixes), over slot 14 and trump: the correction of paper 4's L2 3.
- Graded: the joint ablation with L2 3 (composition), a causal A/B on sixes follows with the 5-5
  legal (cash it vs lay it on partner's trick), and a formation order (the follow job as a later
  branch).
- Reviewed against the essay's full text by a fresh Opus. It found three of four first predictions
  already settled by what was seen, and prediction 3 mixing feeding with taking. Both were fixed.
  [[lem-unit-top-double-2026-10-21]], `run_double`.

## [2026-10-21 | f811360 | Gus decision quotient of the contingent course]

**Touched pages:** [[experiments/gus-decision-quotient-2026-10-21|gus-decision-quotient-2026-10-21]] [[gus-tiny-gpt]] [[gus-historical-choice-wish]]
**Added:** exact decision quotient (coarsest right congruence of the menu/maximizing-set interface) over the 256 eligible maskbreadth roots: 8,257 raw states, fresh roots never repeat a raw state, 139 fork structures; `lem/quotient.py` with tests; a measurement on saved data, no training.
**Updated:** [[gus-tiny-gpt]] routes to it; [[gus-historical-choice-wish]] names it as the first measurement of the adopted formulation.

## [2026-10-21 | claude | lem: unit paper 9 graded: 16×8 s0 layer-2 unit 1 leads the top off double under fives and sixes (#235, #202)]

- Ablated on leads where I hold the top double (the 6-6, or the 5-5 under sixes), that lead falls
  0.633 → 0.197, rank 1 of 8. Its gate is "slot 14 holds no ten" (κ 0.786 against 0.437 for the
  best v2 concept), so it corrects the layer's slot-14 vote: L2 0, 3 and 4 each zero slot 14 when
  ablated.
- Graded 3 of 3 held:
  - with L2 3 jointly ablated, slot 14 falls 0.771 → 0.040;
  - on sixes follows with the 5-5 legal, B beat A: laying it on partner's trick −0.571 against
    following fives −0.279;
  - the follow job grew after the lead job (step 152,700 against 30,540, after a death and rebirth).
- One confirmatory missed: with both doubles in hand, the net leads the 4-4 first (0.447 against
  0.244).
- Evidence on HF `lem/unit-top-double-2026-10-21/`. [[lem-unit-top-double-2026-10-21]], card
  synthesis updated.

## [2026-10-21 | claude | lem: unit paper 10 graded: 16×8 s0 layer-1 unit 1 saves the doubles (#235, #202)]

- L1 1 keeps the doubles back and spends singles and lesser trumps. Ablated on trump-led follows
  with the trump double legal, the double played rises +0.427 [0.417, 0.436], rank 1 of 16. On
  discards the low doubles rise +0.051 [0.047, 0.055].
- Registered between verbs A ("take with trump") and B ("keep the doubles back"). Prediction 1
  missed toward B, and that miss is the finding. The lead null the arithmetic implied before
  sealing was a dose: forced on at a follow dose, it holds doubles back on no-trump leads too
  (−0.154).
- 4 of 5 graded held:
  - rank 3 of the trump-in votes;
  - L-27 +0.020;
  - the trump-lead job before the kill (−0.193 at step 30,540);
  - the kill's reason, "let the trump double cover": where the gate is missing, ablating raises
    the double +0.242 [0.199, 0.285].
- v3 boundary κ 0.554 vs 0.447 for v2. Evidence on HF `lem/unit-hold-trump-2026-10-21/`.
  [[lem-unit-hold-trump-2026-10-21]], card synthesis updated. This was the last unit of the #202
  queue.

## [2026-10-22 | mayor | Desks become agent files; The 42 Ladder page]

- Four desks now (Mayor, Media, Book, Lem), each an agent file in `.claude/agents/` with its
  model and effort, run as short sessions that start from the latest handoff in
  `~/code/mk5-main/scratch/desks/<desk>/` and end by writing the next one. Archive and Sweep fold
  into the Mayor as subagents; the Mayor's watch is a Haiku session (`mayor-loop`). Playbook:
  [[standing-desks]].
- The tournament ladder's loop moved from a job's temp folder to `scripts/ladder-loop` (180 s
  chunk budget, so the last faceoff ends inside cpu-slot's 300 s cap), and its standings export to
  `scripts/ladder_export.py`. The page: [The 42 Ladder](https://claude.ai/artifact/TJYRL2ac7afwMookxGPdhp),
  18,247 faceoffs and 37,514 games as of 2026-10-22. Zeb 0.4.1 (contested) leads at 1812
  [1797, 1826]; the Demon with the c102 straight bidder is next at 1787 [1773, 1802], intervals
  overlapping. See [[tournament]].

## [2026-10-22 | claude | night-math: the minimal comparison algebra in Lean, the decision quotient in Silas]

- Lean (`scenario/lean/Stab/Hexagon.lean`, `Residual.lean`, `Mixing.lean`): 22 theorems on the
  three standard axioms, no sorry. They cover:
  - the note's two numbers per decision and the hexagon;
  - the 13 sign patterns as the sequential classes;
  - the coarsest output-keeping right congruence, attained by the quotient machine;
  - refinement exact after n − 1 blocks;
  - convex mixing forcing equality at the 1/5 boundary.
- Two brief claims proved false. The root Q triple has 4 weak orders, not 13, and one block is
  not enough (a three-tile witness needs two). [[gus-decision-quotient-2026-10-21]]'s "every
  ladder stabilizes after one block" is corrected: shape needs two.
- Silas `quotient.rs` and `silas quotient --course FILE` (fed by `lem/quotient.py --export`)
  reproduce `gus-decision-quotient-v1/report.json` in every count: 8,257 raw, 477 shape and 144
  fork states, 0 differences.
- Gate call: these Lean files are additive proofs in `scenario/lean`, as the brief placed them,
  with no Walt code touched, so they merged ungated (precedent cb95168e). Silas changes avoid
  core pins, physics and frame. [[comparison-algebra-2026-10-21]].

## [2026-10-22 | claude | night-math: the whole ending in Silas; good play meets only the knots]

- Silas rebuilds the note's 560-deal no-trump ending on its own rules (`silas/src/family.rs`,
  `silas/tests/controller.rs`) and reproduces every number:
  - 14 thresholds and 31 classes;
  - the 767-state controller, root ladder 1, 18, 31, 31;
  - 302 states with 2-1 committed.
- It derives the gap (5p − 1)/(1 + 18p) that Lean had taken as given.
- New: the root optimum has five affine pieces, so five fixed plans suffice and are needed
  (`scenario/lean/Stab/Plans.lean`, two lemmas).
- Along good play only the four knots of the optimum move the best play. The path controller
  has 132 states; the other ten thresholds are counterfactual.
- The comparison dimension (`silas/src/comparison.rs`) is 2 at the note's local history and
  168 at the root.
- Page: [[comparison-algebra-2026-10-21]].

## [2026-10-22 | claude | lem: Night-Probe — the decision class in Gus, and tile-free routing labels (#239, #240)]

- Gus does not linearly carry the decision class or the Q contrasts at the query token on fresh
  roots (three-way: 107 fitting rows for 13 classes, underpowered). Pretraining put two-way
  flatness there: parent layer-2 AUC 0.767, +0.157 [+0.048, +0.281] over untrained twins. The
  masked lessons wore it down (wide −0.085 [−0.156, −0.017]) and moved the net's own three-way
  choice instead (+0.129 [+0.016, +0.258]). [[gus-decision-class-probe-2026-10-21]]
- No label in an eight-fact tile-free family routes the decision quotient, and none sees more than
  7 of 128 fresh roots (fork: 56). Under the finest label, 47 roots keep a decision collision whose
  blocks agree in every fact: the identity of a hidden tile decides the next choice.
  [[gus-observation-labels-2026-10-21]]
- `lem/probe/decision.py`; `lem/quotient.py --labels`, default report byte-identical. Evidence on
  HF `lem/gus-decision-class-probe-2026-10-21/`, `lem/gus-observation-labels-2026-10-21/`.

## [2026-10-22 | claude | lem: Night-Probe-2 — posterior-statistic labels and the decision-only audit (#239)]

- Six posterior facts per observed play (unseen trumps and count, voids and exhausted suits per
  seat, unseen tiles outranking the play, unseen tiles still following) plus a likelihood bucket.
  The finest lawful label leaves 7 roots with a decision collision (hand-relative: 47) but sees 0
  of 128 fresh roots; no label routes better than `seat` without seeing fewer. The 11 surviving
  groups differ in nothing the family states: the joint placement of hidden tiles decides them.
  [[gus-posterior-labels-2026-10-22]]
- Decision-only (the subset construction) fails at exactly the decision-collision roots in every
  row. Every label's quotient refines fork, so 56 of 128 bounds fresh roots seen; the solved label,
  the next decision's answer (four symbols at a root), reaches it and covers 95 decision-only.
- `lem/quotient.py --labels`, default report byte-identical (14fde1ac…). Evidence on HF
  `lem/gus-posterior-labels-2026-10-22/`; the research card now maps the night's three label dirs.

## [2026-10-22 | book | the book's Ch. 9 lines played out on Hands 23–25 (#230 step C)]

- Step B withdrawn: the book's surface count says pass on all three worked doubles hands, so a
  chair bidding by it tests "never bid doubles", not the book's method.
- Step C registered and sealed (bc68aa03) after a fresh Opus review of Ch. 9 read whole. The
  primaries are the book's own claims. The general book stack leaves the book's line on Hands
  23 and 24, so the line was scripted.
- [[book-line-play-out-2026-10-22]]: every registered primary missed, and each miss is partly our
  instrument. The faults: a no-help partner that hoards count, a classifier narrower than the
  book's words, our declarer ducking sure tricks, setters' blind count throws.
- Scoped reads:
  - Hand 24's line makes 30 in 0.945 [0.938, 0.952]; its key move is worth +0.27.
  - Hand 25's named run is all but the only way to be set (post hoc, 0.015 other), yet it comes
    in 0.186 of deals against the book's own defence.
  - Hand 23 makes 0.571; the book's own pounce onto the 5-5 exceeds its trick-one budget.
- Stack repairs filed as #245. Data: `book/book-line-230c/` on HF.

## [2026-10-22 | claude | night-math: the note's message counts checked; five policies are the note's]

- Correction to the previous entry: the five fixed policies are the note's own result
  ("Less demanding tasks"). `scenario/lean/Stab/Plans.lean` formalizes its argument.
- Silas now checks all six of the note's message counts: 1, 5, 11, 15, 23, 31. Each threshold
  has a witness whose only interior switch it is (`silas/tests/controller.rs`).
- New from the night: only the envelope's knots move the best play on the plan's path, and
  the path controllers have 142 and 132 states.
- Page: [[comparison-algebra-2026-10-21]].

## [2026-10-22 | claude | lem: Night-Probe-3 — joint-support labels route every decision; what routes is the observation up to relabeling (#241)]

- `--labels --joint`: per play, the support of the unseen tiles (consistent-world pairs under
  voids and hand sizes) on the pip graph up to relabeling, with a seat-erased control, a
  block-end control and a tile-naming diagnostic. With the posterior facts the label leaves 0
  roots with a decision collision (posterior family: 7) and 13 with a domain collision, and sees
  0 of 128 fresh roots [0, 2.8%] at 8,425 states, more than the raw interface.
  [[gus-joint-labels-2026-10-22]]
- The seat-erased control gives the same row, and the block-end control leaves 96 roots with a
  decision collision. So what routes is the per-play observation up to pip relabeling, not the
  posterior. The four collisions that survive the joint support alone are pip order: the suit
  led and the rank in a suit.
- Default and `--labels` reports byte-identical (14fde1ac…, 66f4333b…). Evidence on HF
  `lem/gus-joint-labels-2026-10-22/` (b754e4f5, verified); card row added.

## [2026-10-22 | claude | night-math-2: the Walt endgame probe (#244)]

- Filed the comparison algebra's three feasibility items as #242, #243 and #244 ([[comparison-algebra-2026-10-21]]).
- #244 is done. On 27,118 real endgame decisions with two or three tricks left (Zeb's arena form and the champion),
  Walt's tile was checked against the exact information-state optimum of its own model. The belief is uniform on
  the whole fiber, and the others are played by Walt's own model of them.
  - Silas (`silas family --courses`, new) and a Python Fraction reference agree at every decision.
  - Wherever Walt enumerates, its tile is in the exact set: 24,179 of 24,179.
  - Where it samples (three left, fiber > 512), it misses 5.7% [4.7, 6.7] (Zeb) and 5.6% [4.2, 7.1] (champion),
    against chance at about 33%. The regret is 0.00077 [0.00058, 0.00098] and 0.00052 [0.00036, 0.00070] success
    probability, under the pre-registered 0.001 bar.
  - For Zeb, the floor is about half the endgame regret.
- Enumerating up to 1,680 worlds closes the gap exactly. Filed as #246 (gated, low priority).
- Tool: `lem/endgame.py`. Data: HF `texas-42-zeb-research-2026-10/zeb/walt-endgame-probe-2026-10-22`.
- Page: [[walt-endgame-probe-2026-10-22]].

## [2026-10-22 | 998a154 | The comparison algebra night, as a trail]

**Touched pages:** [[trails/comparison-algebra-night|comparison-algebra-night]] [[gus-historical-choice-wish]]
**Added:** a trail through the night's seven pages (quotient, Lean and Silas, the class probe, three label families, the Walt endgame probe), what they establish together, and the open issues #240–#246.
**Updated:** [[gus-historical-choice-wish]] routes to the trail.

## [2026-10-22 | claude | book: #245 — an off's guard is the double or the top tile left in its suit]

- **Re-scoped from the policy log.** Of #245's four suspected faults, one was a real encoding gap: Hand 23's 6-5, which the book saves for next-to-last as the 6-1's double (W42 p. 77). Two were book silences (the bidder's duck, the low-trump first lead), and one was retracted: the "blind throws" are the book's own pounce.
- **Repair.** `stands-for-the-double` replaces the literal double in `bare-off` and in the two rules that play an off the bid-of-marks way. Four core pins moved on purpose. A new surface test checks that the double's own case is unchanged on every frame. For the bidder, `bare-off` changes on 13 random frames and none of the book's narrated ones.
- **Measured on step C's deals.** Hand 23's stack arm makes 0.575 [0.560, 0.591], up from 0.394: paired +0.181 [+0.168, +0.195]. The line − stack gap closes to −0.005. Hands 24 and 25 are unchanged.
- **Reproducing earlier numbers.** The thirteen studies that seat the book stack name the pre-#245 commit `64ecc6cf`. Re-runs follow on #245.
- Pages: [[book-line-play-out-2026-10-22]].

## [2026-10-22 | claude | exact-1: the exact player lands in Silas (S0 pre-registered)]

**Touched pages:** [[exact-player-s0-2026-10-22]]
**Added:** `silas/src/player/` (counted posterior over world × type, information-state solve for every p via `family.rs`, `play_hand`, the second construction `recount`), `silas exact`, `silas/tests/player.rs` (G1 second construction, G2 Bayes+Bellman, G4 the 767 rebuilt, G6). Python checks banned on the track (Jason, 07:55).
**Questions opened:** S0's measured batch (PREREG-S0 in the desk folder).

## [2026-10-22 | claude | exact-gpu: the field epoch, M3 and the trick-1 ladder on Metal]

**Touched pages:** [[exact-gpu-2026-10-22]], [[silas]], [[strategy-fusion-fence]]
**Added:** `silas-metal/`, a standalone crate. It holds the Metal field epoch (= CPU mirror = Silas reference), the M3 h8 gate (all four roots, H and C equal texas-42's AUDIT) and the trick-1 ladder gather, whose bytes are Exact-T1's `Gathered` (k = 0, 1 and 2 byte parity). Per-root-tile gathers, SHA-256 receipts, and refusals for leaves, free memory and B2.
**Questions opened:** #248 ([gated] a silas-metal suite in scripts/check); the rate PREREG (`PREREG-GPU-RATE.md` in the desk folder).

## [2026-10-22 | mayor | cpu-slot caps the whole job, not just its wrapper (#249)]

`scripts/cpu-slot` now starts the job in its own process group. The timeout ends the whole
group, and an interrupt or hangup to cpu-slot is passed on to it. Before this, a wrapper such as
`/usr/bin/time -l` exited on the cap and left the runner going outside any slot. One trick-1
rung ran 18 minutes at 21 GB after "timed out". Two new tests fail on the old script and pass on
the new one. The cost line still counts only the direct child, so a wrapper goes outside
cpu-slot, not inside it (documented in the script). The night's pause file for the ladder
(`scratch/ladder/PAUSED`, 988ded87) is in the same playbook spirit: a stop must outlive a respawn.

## [2026-10-22 | claude | exact-t1: the trick-1 ladder, how far the bidder's lead is from exact]

**Touched pages:** [[trick1-ladder-2026-10-22]] (new), [[silas]], [[strategy-fusion-fence]] (inventory row for `silas/src/player/trick1.rs`), index-experiments.
**Added:** `silas/src/player/trick1.rs` (counted belief, the focal-horizon sandwich with a lawful lower bound and a refuting upper bound, Γ certified, budget in plays; gathers as bytes that merge by shard and join by root tile), `silas/tests/trick1.rs`, `silas/examples/trick1_roots.rs`. The seven leads: Γ falls every rung; at k = 2, 75–295‰ on five, deal 1 proved, deal 12 past B2. Strictly settled 0/7, proved 1/7. Jason's settling half not met, his modelling half met on 6/7 (as a guarantee gain; the law's tile survives on 7/7). The orchestrator's met on 6/7. Exact-T1's "no lead settles" fails by deal 1. The 21 follow roots, reported apart and partial at Jason's stop: 8 forced, 3 proved (deal 2), 2 settled with a choice (k = 3, 4), 1 ended past 1e12, 6 still open, 1 not measured; the law's tile is refuted at three. Data on HF at texas-42-zeb-research-2026-10 exact/trick1-2026-10-22/.
**Questions opened:** #250 (reduce as you go: the leaf map is the wall past k = 2), #251 (a family of types at trick 1; the record refutes one), #252 (how much of Γ is the clairvoyant upper side), #249 (cpu-slot's timeout misses a wrapped runner).

## [2026-10-22 | claude | exact-gpu: follow roots climbed on Metal; the depth-2 split; the leafless count; stopped]

**Touched pages:** [[exact-gpu-2026-10-22]]
**Added:** Nine follow roots from Exact-T1 were climbed from the rung its CPU reached. Two settled, d12 v3 at k = 3 (6-3) and d15 v2 at k = 4 (5-0, Γ 6.4‰); the rest remain unsettled at k = 3–4. Two new splits: by reply, and by the play after it (`Piece`). The viewer's node folds by max, with every piece holding all its worlds, and another seat's node sums; tested at both kinds of node. `fold` builds a root's rung from its triples lines. Fixed a hang: at k = 4 one command could fill the 2^25-slot leaf table, after which every insert probed every slot. The count now touches no table and stops partway through a tile past its budget, a command's worlds follow the leaves it claims, and an insert refuses after 4,096 probes. All pins hold. Deal 1's k = 2 bytes (33 GB) were deleted on Exact-T1's release; their digests stay in `k2-triples.txt`.
**Questions opened:** the open climbs at the stop, queued but never run: d5 v2 k = 5 (depth-2 split), and d0 v2, d1 v2, d5 v3 and d39 v3 at k = 4; d39 v1 never started. Hugging Face publication rests with Exact-T1. Issue #248 (the silas-metal suite in `scripts/check`) waits on the Mayor.

## [2026-10-22 | claude | exact-1: S0 and S1 measured; T4 stopped partial on Jason's instruction]

**Touched pages:** [[exact-player-s0-2026-10-22]], [[exact-player-s1-2026-10-22]]
**S0:**
- G1 exact at all 11,336 decisions; G2 on all 4,000 hands; G6 identical.
- G7 passes, leaning optimistic. As run, it reads the uniform kernel's misfit to Walt's records,
  not the construction.
- Three own tiles, undecided: median 4.7×10³ choices and 4.5×10⁸ instructions; plan controller
  median 57 states.

**S1 (lean-low/lean-high mixture, every p):**
- P: 6,064 of 6,065 exact, with G1 and G6 holding. For 7 decisions in 8 at three tricks left, the
  act is the same at every p.
- Median wall 0.9–3.2× Walt's live rung (data only).
- T4 is partial, stopped on Jason's instruction: 41 of the 76 zeb positions attempted were solved
  exactly; 23 were refused on the read budget, 10 on the wall cap and 2 on memory. The champion
  pour was not reached.

**Fixed:**
- The drivers' dead throttle: `jobs -r` ran in a subshell.
- `exact_report`: `--walt`, pooled instructions, Walt's zero times.
- The Hub file count now follows pagination.

**Questions opened:** #253 (cpu-slot orphans a wrapped solver at the cap). S1's G6 on T4 was not run. Trick 4's memory per course choice (about 1.2 KB)
bounds the fibers that fit. The pure calibration gate (worlds drawn from the posterior) is still to
be built.

## [2026-10-22 | claude | exact-gpu: k = 2 for the seven trick-1 leads; the rate]

**Touched pages:** [[exact-gpu-2026-10-22]]
**Added:** k = 2 rungs for six leads (d12 refused at B2 = 3e12, 3.33e12 plays), every bound nested inside k = 1. Five tiles over the 1.2e8 leaf cap were split by the next seat's reply, 15 pieces each, with masses adding to 399,072,960 per tile. PREREG-GPU-RATE: 14/14 pieces byte-equal; Metal 10–11× the wall of 12 CPU threads, host instructions 1,027–2,347× fewer (GPU instructions not counted).
**Questions opened:** whether deal 12's k = 2 rung is worth a raised B2 (Exact-T1's ruling); Hugging Face publication of the k = 2 triples and SHA-256 receipts (Exact-T1).

## [2026-11-02 | codex | Zeb weight-space audit]

**Added:** [[zeb-weight-space-2026-11-02]] — shipped weight identity, untrained bid inputs, one direct edit and a reproduced regression; candidate not promoted.
**Updated:** [[scenario-player]] routes to the audit; evidence archived on Hugging Face.

## [2026-11-02 | claude | Walt bids: the honest plan's root splat as a live bidder, piloted]

**Touched pages:** [[walt-bidder-2026-11-02]], [[scenario-player]], [[arena]]
**Added:** `arena/walt_bid.py`, spec `waltbid[:<walt play options>][,c<cutoff>]`: Zeb's bidder (`ZebBidder`) holding Walt's own planner, so Walt's honest forecast (floor 16) is read as a bid curve the way Zeb's is. A clock-sized pilot against the heuristic bidder with Walt play on both sides wins 34/48 games, +1.25 marks/game [+0.35, +2.12]; Walt bids 25% of hands at a mean of 32.7 and makes 88.8% against a mean forecast of 0.840 at the call, the heuristic 55.4% at 30.4; 48 games, 3.04e13 instructions. Data: `walt-bidder/` in [texas-42-zeb-research-2026-11](https://huggingface.co/datasets/jasonyandell/texas-42-zeb-research-2026-11). Follow-ups filed as #254.
**Questions opened:** whether the forecast at the chosen call is honest at power (the max over seven declarations and thirteen targets); a Walt mode for the package so Plunge can bid live with Walt's play.

## [2026-11-02 | codex | Zeb's trump and partner signals]

**Updated:** [[zeb-weight-space-2026-11-02]] — raw weights and fresh activations support two earlier labels; ablations measure their contribution, twelve dormant units remain off, and twos/threes share canonical rules.
**Evidence:** reproducible descriptive follow-up on Hugging Face; original weights unchanged.

## [2026-11-02 | codex | Bourne-0: a field net written from scratch]

Jason requested a fresh field net after the weight-space programming article.
`zeb/scripts/written_field.py` writes a 343→111→108→28 integer ReLU network from
zero, with 1,990 nonzero parameters and no training or checkpoint input. The
frozen first version matches a symbolic policy on 27,017 legal scores, native
Rust on 599 positions, and passes a 28-position planner smoke test. In 1,008
paired deals per opponent, it wins 68.90% [67.31%, 70.49%] against random legal
play and 41.27% [39.88%, 42.66%] against the trained standalone field. Fixed bid
30, no auction; this is not full-player strength. Model and replay ledger are
archived on Hugging Face; Plunge and the shipped net are unchanged.
[[bourne-written-field-2026-11-02]] has the protocol, named circuits and receipts.

## [2026-11-02 | claude | Lem: a field net written by hand, graded]

**Touched pages:** [[lem-hand-written-field-net-2026-11-02]], [[clean-neurons-42]], [[index-experiments]]

`lem/handnet.py` writes Zeb's field net (field-v2) rule by rule: 150 × 124 boolean units, every weight
chosen, no gradient. Held-out regret 0.0143 [0.0141, 0.0145] (the zero-forward-pass arm 0.0170;
shipped 0.0084; random 0.0413). In the arena, hand-field Zeb scores −0.55 marks/game [−0.76, −0.34]
against shipped-field Zeb (384 games). The audit reads the all-rules net at 0.360 clean, below a random
conjunction net's 0.378, and calls an unrelated-OR decoy clean: the instrument's blind spots, measured.
Exploratory: zeroing the shipped net's void block changes 12.8% of its moves where a void is shown.
Page: [[lem-hand-written-field-net-2026-11-02]]; data on the Hub.

## [2026-11-03 | lem | Lem: a blind weight read of the shipped field net, graded on real rows]

**Touched pages:** [[lem-blind-read-2026-11-03]] [[clean-neurons-42]] [[index-experiments]]
**Added:** the blind-read experiment, sealed after a fresh Opus essay review. Of 14 unseen predictions, 8 held, 3 in part, 3 missed.
**Updated:** the clean-neurons card (L1 39 holds back the 6-5; three units shut trump leads; the net keeps feeding count where Walt stops). Data on the Hub at 37e3bacc.

## [2026-11-02 | claude (Fable, shaker-variants) | Zeb 0.5.0 plays follow-me with the doubles a suit; the survey of Shaker's refused variants]

**Touched pages:** [[shaker-variants]], [[scenario-player]], [[followme-doubles-suit-2026-11-02]]
**Added:** Jason's family app (Shaker, `~/code/plunge-next`) refuses twelve rule variants because Walt and Zeb cannot truthfully play them. The survey ([[shaker-variants]]) maps them onto the core's rules tables: Shaker's "follow me: doubles a suit" is declaration 8, already derived in the core and held equal to `forge.oracle.tables`, refused by the package only because nello shares the algebra. Zeb 0.5.0 (merged 2026-12-27, not on npm) accepts 8 in `forecast`/`play`/`analyze` and plans it as 9; four parity positions under 8 join the fixtures, the 38 old ones byte-identical; 16 native and 16 JS tests green. The Shaker-side interface (declaration mapping, forecast `declarations`, split `capabilities`) is written out there. Declaration 10 (follow-me, doubles low) was built in a sibling worktree, merged, and adopted by the package the same hour: forge's tables and the core gain the table with 0..9 unchanged. The calibration of the forecasts under 8 and 10 against all-Zeb play-outs, with 9 as the reference, is [[followme-doubles-suit-2026-11-02]]: skill over the base rate for all three, the two table rules' forecasts hot by six or seven points overall where no-trump's is hot by two.
**Questions opened:** why the two table rules' forecasts run hot in the low bins where no-trump's does not (the modeled rung at the forecast against the full plan in play?); the conditioned fiber for Plunge and Splash declaring (the bidder holds ≥ 4 or ≥ 3 doubles); whether Walt's phone wasm can take a table id under `contract: 'nello'` for the three Nel-O doubles variants.

## [2026-11-09 | bench | Tournament: the 42 Bench builds rated against walt-wasm on the bid30 ladder]

**Touched pages:** [[42-bench-ladder-2026-11-09]] [[tournament]] [[index-experiments]]
**Added:** kind `walt1-binary`, `add-walt1`, `--anchor`, `work --exclude`; claim-race fix. Every build is below Walt; the control is level; none passes ±50.
**Flag:** scheduler starves few-cluster players (#261); bench store published to jasonyandell/texas-42-bench.

## [2026-11-09 | bench | 42 Bench round 2: Zeb rates above Walt (budgets not matched); the tie-refining builds reach Walt strength]

**Touched pages:** [[42-bench-ladder-2026-11-09]] [[index-experiments]]
**Added:** Zeb 0.4.1 1586 [1552, 1621] vs walt-ref 1500 (+1.03 marks/game); v1-sol 1486 [1464, 1508] at 68 ms/decision and v1-haiku 1491 [1460, 1522], both inside ±50; tierefine inside too. Fix: per-participant lock in `materialize`. Round-2 games on jasonyandell/texas-42-bench.
**Flag:** #262. The canonical bid30 anchor fails closed on main (`arena/hand_metrics.py` pin). The v1 verdicts were read at repeated looks; confirmation is pending.

## [2026-11-15 | claude | walt1: Walt built from WALT.md alone, packaged for npm as @jasonyandell/walt]

**Added:** `walt1/`, a Rust build of the `walt1 play` request written from the spec, with a wasm package shaped like Zeb's (`play` takes the same request, returns the same move), its tests, a `walt1` suite in `scripts/check` and a `publish-walt.yml` workflow for `walt-v*` tags. CC0. Conformance and speed are in `walt1/README.md`. Not published yet; the first publish goes out by hand.

## [2026-11-17 | Demon | Adaptive counter-40]

- [[demon-counter40-2026-11-17]] tests the second-seat raise against Zeb 0.4.1 and the adaptive bidder against the incumbent [[the-demon]]. Work in #264, roster heads-up in #265.

## [2026-11-17 | Demon | Public-play inference wins the drop-30 rematch]

[[demon-drop30-2026-11-17]] records 1,075 wins in 2,048 holdout games against the 100-world Demon with the same fixed bidder, at 79.3% of its whole-seat instructions. [[the-demon]] now has a separate 80-draw drop-30 reader and a versioned reference with the incumbent's native pin.

## [2026-12-24 | desks | The desks, second edition]

**Updated:** [[standing-desks]], `AGENTS.md`, `CLAUDE.md`: five desks work in shifts; shared-core changes need a fresh-context review and a full GREEN check, not the Mayor's gate.
**Retired:** the six desk agent files in `.claude/agents/`. Charter, cards and state live in Jason's private `desks` repo.

## [2026-12-25 | #245 | Book desk: the trick the bidder cannot spare]

- [[book-line-play-out-2026-10-22]] § The trick he cannot spare: W42 p. 77 licenses a narrow rule for the bidder's duck; Hand 23 makes 0.637, up from 0.575, paired +0.061 [+0.054, +0.069].
- [[silas]]: `helper-stretch` gains `win-the-trick-that-sets`, the prelude `trick-sets`. The duck with points to spare stays a silence in `silas/GAPS.md`.

## [2026-12-25 | 223f03c0 | Lem: the "missing" contract-decided gate was Walt's tie-break; a make target grows the real one]

**Touched pages:** [[lem-blind-read-2026-11-03]] (P2c corrected) [[clean-neurons-42]] [[index-experiments]]
**Added:** [[lem-decided-gate-2026-12-25]]; a friction log on the `clean-neuron` skill (score a net against its own target before calling a unit missing). #260 item 3.

## [2026-12-25 | players | The 42 Bench ladder lands on main; reviewed source pins (#262)]

**Touched pages:** [[42-bench-ladder-2026-11-09]] [[tournament]] [[scenario-player]] [[index-experiments]]
**Added:** `tournament/pins.py`: exact, reviewed source equivalences. The canonical bid30 anchor and every
Hub bid30 record but one pass their source check on main again; the exception's own adapter changed.
**Changed:** the bench page no longer says Zeb is clearly stronger than Walt: 61 pairs, unmatched
budgets (160 worlds against n 40, n0 8), and a table read as it grew.

## [2026-12-25 | players | cpu-slot: a capped job reports 124 again]

**Touched pages:** none
**Fixed:** on macOS `killpg` answers EPERM when only zombies remain in the group, so cpu-slot died with a
traceback and exit 1 after a timeout: 13 of 18 capped jobs behind a wrapper, 0 of 18 after. The wait after SIGKILL is bounded.
**Changed:** three cpu-slot tests assert that jobs overlap or start, not how fast Python starts.

## [2026-12-26 | 389b7319 | Gus on 200 fresh deals: a reader of the plays passes the belief "ceiling"; the second opinion does not replicate]

**Touched pages:** [[belief-bayes-ceiling]] (rewritten) [[gus]] [[gus-line]] [[gus-qmean-router]] [[gus-belief-co-train]] [[router-reality-check]] [[belief-policy-value-algebra]] [[convention-aware-blueprint-search]] [[partnership-wall-research]] [[huggingface-assets]] (4 datasets added)
**Added:** [[gus-clean-deck-2026-12-26]] (#58, seven registered predictions); `gus/eval/clean_deck.py`; 200 games and every score on the Hub.
**Retired:** the claim that no belief can pass ~40% top-1. It is what the rules alone say; the plays add 3.6 points.

## [2026-12-26 | ce6a6204 | Burl's native Gemma runs of 19 April could not read one tool answer, and said so]

**Touched pages:** [[gemma-tool-response-shape]] (rewritten: the cause, which runs were blind) [[chat-template-fix-validation]] (rewritten: the first runs that could read) [[iter5-e2-candlewax-null]] (rewritten) [[conditional-outcome-structural-nonuse]] (rewritten) [[rules-as-tools]] [[candlewax]] [[consumption-ledger]] [[burl]] [[burl-line]], and every page that quoted a blind score.
**Added:** the runs and their check on the Hub, `burl-native-loop/`; two tests that read the rendered prompt.
**Retired:** "every Burl rollout was blind" (Move 3, Haiku and Opus could read); "rules-as-tools is the one validated win" and "the candlewax fields did not change behaviour" (both runs were blind).

## [2026-12-26 | beea06dd | Burl's run-3c does not play measurably better than base; the −39% paired two harnesses]

**Touched pages:** [[burl-star-run3]] [[burl-harvest-2]] [[commit-discipline-collapse]] (rewritten) [[regret-eval]] [[preserve-thoughts]] [[star]] [[iter-without-regression]] [[batched-eval-resilience]] [[burl]] [[burl-line]]
**Added:** `did_the_adapter_play_better.py` and its output on the Hub, beside the April evals: who chose each move, and what base's second try is worth.
**Retired:** "−39% oracle regret" (−0.13 [−0.62, +0.34] on the matched 560, +0.25 [−0.03, +0.54] over 2,000 decisions each); "keeping thoughts improves play" (28 better, 23 worse); "run-4 repaired commit discipline" (12 turns instead of 8 did).

## [2026-12-26 | corrections | The 42 Bench: the budget gap favored Walt, not Zeb]

**Touched pages:** [[42-bench-ladder-2026-11-09]] [[index-experiments]]
**Corrected:** yesterday's caveat "Zeb thinks over 160 worlds, walt-ref over n 40, and nothing matched their work". The Hub
records (`jasonyandell/texas-42-bench` @ `9ea71974`) hold the CPU of both sides: 2.97 s a game for Zeb, 68.0 s for
walt-ref, over the same 122 games. The lead is +1.03 marks/game, [+0.42, +1.65] with an interval that holds at every look.
**Also corrected:** a sign. The page had Zeb 0.38 marks/game behind tierefine; the records give 91 marks to 85 for Zeb.

## [2026-12-26 | 72678b9d | the two tilts line up on the deals that decide the move]

**Added:** [[two-tilts-2026-12-26]] (six sealed predictions); `scenario/two_tilts.py` and its tests.
**Flag:** `Walt.reading_likelihood` caches without the declaration; the `ess` diagnostics in `reads_plays` and `reads_soft` reuse one reader and were not rechecked.

## [2026-12-26 | f9cd18ae | naming hidden dominoes is not aim]

**Touched:** [[two-tilts-2026-12-26]] § Aim or trivia; `scenario/two_readers.py` and its test.

## [2026-12-26 | d075dc8e | the lamp: better per world, worse by the clock]

**Added:** [[lamp-2026-12-26]] (three sealed stages); `scenario/lamp.py` and its tests.
**Changed:** the planner core indexes a hand's reading factor instead of hashing it (ea99cdfc); identical decisions, 9% faster at 160 worlds.
**Flag:** a small Zeb spends over half its time reading the plays, so equal worlds is not equal time.

## [2026-12-27 | Silas: one row for hidden deal counts]

**Updated:** Physics::count_worlds counts prefixes in descending capacity order with 64 u128 counters (1 KiB maximum). Prepared fibers still retain suffix rows for ranking. The reference tests compare both paths on full hands and every four-tile capacity split with every pattern of called voids.

## [2026-12-27 | 61cfaf34 | Lem field-net paper update]

**Changed:** `lem/paper/README.md` §§7a–7c bring together [[lem-hand-written-field-net-2026-11-02]], [[lem-blind-read-2026-11-03]] and [[lem-decided-gate-2026-12-25]]. Walt breaks ties by tile id. Make-only training produces a silencing gate in three seeds.

## [2026-12-27 | dd6760ed | Silas Metal parity in scripts/check]

**Changed:** [[silas]] now has an Apple silicon suite in `scripts/check` (#248). The runner accepts `--suite silas-metal` alongside its positional syntax.

## [2026-12-27 | silas-construct | Silas constructs query-conditioned worlds and opening families]

**Touched pages:** [[silas]] [[silas-world-constructor-2026-10-14]].
**Added:** Native count/unrank/sample (`WorldSpace`, `OpeningSpace`, `Physics::prepare_worlds`), checked opening fragment, replayable `silas construct` CLI records, `silas/examples/construction/four-fives.silas`, and lesson/record regression checks.
**Review:** the shared count table came out 1.7 times slower than main's (every `Frame::new` counts); refilled row by row, it is level with main, with the same counts and world order on 4,000 random kernels.

## [2026-12-27 | gpt-on-42 | stranded work landed: a proposal, a ruling and 15 bench rows]

**Added:** [[gpt-on-42]], the 2026-10-16 proposal behind #175, never built; backlink from [[strategy-fusion]].
**Changed:** [[strategy-fusion-fence]] gains Jason's 2026-10-16 ruling for learned models: no world in the input. Burl's `perf_ledger.csv` gains 15 rows from 2026-04-28 that were never committed.

## [2026-12-27 | lem | Names that can lose]

**Added:** [[lem-names-that-can-lose-2026-12-27]] and `lem/probe/names.py` (#260 items 1 and 2). A ruler for unit names that passes on the hand-written net (19 of 20 true names hold). On the shipped net 4 of the blind reader's 5 circuits hold, and 8 of 20 names drawn by seed. The 192 names are leads, not labels. [[clean-neurons-42]], [[lem-blind-read-2026-11-03]] and the clean-neuron skill point to it.

## [2026-12-27 | bookstrat | BookStrategyPlayer was built after all; its one result recovered]

**Added:** [[w42-bookstrat-v1-singleton-lead-to-void]]: −0.58 points a hand [−1.43, +0.27], no measurable difference. Code and rows on `pins/book-strategy-player-2026-06`.
**Changed:** [[book-strategy-player]], [[w42]] and [[w42-book-validation-campaign]] no longer say it was never built; [[gus]] and [[zeb]] no longer say the build is pending.

## [2026-12-27 | 898a58f8 | Book: the repaired stack re-run, the reader with no plan]

**Touched pages:** [[no-plan-2026-10-14]] [[book-assumptions]]
**Added:** `scenario/book_rerun.py` re-runs a registered book study on the current stack and pairs it with its published games (#245).
**Updated:** the two p. 77 repairs change K0 by 0.00 [−0.02, +0.03] marks/game, a sealed prediction (above 0) missed; the
rules are still worth +2.47 [+2.28, +2.65] to a reader with no plan. All 16 control batches came back byte for byte.

## [2026-12-27 | cd9ce536 | Zeb stops raising every early 40]

**Added:** [[zeb-early-40-2026-12-27]] (#268): a 41 gets its own price; 6.3% to 65.4% of games against the counter-40 Demon.
**Updated:** [[the-demon]], [[demon-counter40-2026-11-17]].
**Flag:** bids of 38 to 40 still share the pooled price.

## [2026-12-27 | e43f84a3 | Real decisions per player per hand tested on pour40 and pour-a]

**Added:** [[decisions-per-hand-2026-12-27]] (`scripts/decisions_per_hand.py`): 1.22 (pip) and 1.08 (dtnt) >2*SE real decisions per player per hand (85.6% / 89.8% of seat-hands <3).
**Updated:** [[scenario-player]].

## [2026-12-27 | fix | Schedule on Fisher information after duplicate splits]

**Updated:** [[42-bench-ladder-2026-11-09]] (#261). Seven splits still leave a newcomer in the worker's near-best choices. Published intervals retain the sandwich.

## [2026-12-27 | lem | Names by width]

**Added:** [[lem-names-by-width-2026-12-27]]; `Facts.show`, `word("...")` and `mcc` in `lem/probe/names.py`. Names written from a unit's strongest rows gain more over our list on the 192-neuron nets than on the 24-neuron ones (+0.100 [+0.024, +0.179]), borderline with three nets a width. The namer passed on eight control dials. [[clean-neurons-42]] and the clean-neuron skill point to it.

## [2026-12-27 | 4e42bdd8 | Book: the crisis study re-run, and #245's re-run list closed with a bound]

**Touched pages:** [[crisis-read-reprice-2026-10-14]] and the "Stack version" note of the eleven other listed studies
**Updated:** the two p. 77 repairs change both arms by +0.01 [0.00, +0.02] marks/game and leave Q the same in every game pair.
Four control batches with the old rules came back byte for byte.
**Flag:** nine listed studies were not re-run; they carry the bound (within −0.02 to +0.06, pip trumps, Zeb 0.3.0 opposite).

## [2026-12-27 | roster-0085 | Count-flow early-drop census under Zeb/Walt play]

**Added:** [[count-flow-zeb-drop-2026-12-27]], `zeb/examples/count_flow_drop.rs`, `zeb/tests/count_flow_drop.rs` (closes open loop #21): 22 Count Terrain hands (44 hand-trumps, 512 worlds, seed 0); count-flow droppable is a subset of `scenario_core`'s existing exact-points `settled()` cutoff (trick 6: 53.8% CF vs 74.8% exact; 29.5% root / 33.0% mid-hand nodes saved; `max |dq| = 0.0` at root).
**Updated:** [[scenario-player]], [[index-experiments]].

## [2026-12-27 | Silas: mixed seat models in the exact player (#251)]

**Updated:** In `silas/src/player`, use `TableType::new` or `with_seat` to mix compiled policies, custom rational kernels and built-in laws. Read the effective model with `seat_model`. Each policy sees its own dealt hand and the public prefix, including during posterior replay. The endgame solver and recount support these models.

## [2026-12-27 | Lem: "Neurons as an Interpretable Basis", translated into a test design]

**Added:** `wiki/topics/neurons-basis-for-lem.md`: what the paper changes for `lem/probe/names.py`, and a design for counting a unit's jobs by ablation. Nothing has been run. Review found that the hand net's unrelated-OR decoy has no readers, so it must be wired to some before it can calibrate the count.

## [2026-12-27 | claude (Opus 5.6, players desk) | Trick 1 solved exactly, for seats that play by a public order]

**Touched pages:** [[exact-trick1-2026-12-27]], [[trick1-ladder-2026-10-22]], [[silas]]
**Added:** `silas::player::orders`, an exact information-state solver for any decision, trick 1 included, when each other seat ranks its tiles by what the table can see. A play under such an order only crosses holders off tiles, so the posterior is one mask per seat and the whole state between tricks is a 120-bit key. It solves the seven opening leads the horizon ladder left open.
**Questions opened:** the same solve when a seat's choice also reads its own hand (Zeb's field, the book): the posterior is then three lists of hands, not three masks (#251).

## [2026-12-27 | 294b301a | Book: a table that declares doubles, and a hole in our menu]

**Touched pages:** [[book-doubles-table-2026-12-27]] [[book-assumptions]] [[ch9-at-the-table-2026-10-17]]
**Added:** `scenario/doubles_table.py`. The p. 77 repairs are worth +0.006 [+0.004, +0.007] of doubles contracts made. Doubles against
his pip suit: −0.080 [−0.091, −0.069], a registered miss, but +0.055 with both top doubles.
**Flag:** `menu_choice` never calls doubles with five or six of them (#269), so #189 and #201 cover four-double hands only.

## [2026-12-27 | lem | A namer that revises]

**Added:** [[lem-names-loop-2026-12-27]]; `compile_position` takes `trump`, the pip that was trump before renaming, so written positions choose the count tiles. Three rounds of revision lift names from 0.48 to 0.62 on 48 trained units
and beat the best searched pair on 38 of them; testing beats more rows alone by +0.036 [+0.012, +0.062]. **Corrected:** the width gap in [[lem-names-by-width-2026-12-27]] halves with a reader that revises, and is open (+0.043 [−0.041, +0.126]).

## [2026-12-27 | 2866fa00 | Zeb stops raising a 37 to 39 on a hopeless hand]

**Added:** [[zeb-early-39-2026-12-27]]: bids of 38 to 40 get their own price; 14.6% to 52.0% of games against the Demon opening at 39.
**Updated:** [[the-demon]], [[zeb-early-40-2026-12-27]].
**Flag:** the same Demon opening at 36 still beats Zeb 87 to 13; bids of 35 to 37 keep the pooled price.

## [2026-12-27 | players | exact play against seats that read their own hand]

**Added:** [[exact-hands-2026-12-27]], `silas/src/player/hands.rs`, `scenario/core/src/reader.rs`.
**Touched pages:** [[silas]], [[exact-trick1-2026-12-27]], [[index-experiments]]
**Found:** the exact posterior for own-hand policies is three lists of hands with no tile shared. With Zeb's field net in the
other seats, S0's decision is exact from trick 3 in seconds and from trick 2 in about a minute on three of four deals tried.
**Open:** trick 1 (the join, then the number of states); policies that mix.

## [2026-12-27 | sol | Silas splits the remaining tiles at the opening]

**Touched pages:** [[exact-hands-2026-12-27]], [[silas]]
**Found:** 3,432 complementary splits per opening hand give 399,072,960 deals. Every hand survives.
Deal 1 reached the 2,000-state limit after 2.0 s building the belief and 354.4 s searching.
The short-list scan and indexed split agree with explicit triples on small cases.
**Open:** #251, solving the opening against the field net.

## [2026-12-27 | book | Book: doubles called as Chapter 9 calls them]

**Added:** [[book-doubles-gate-2026-12-27]]. `menu_choice` and `menu.silas` weigh doubles from four up with no pip suit of three, or one that leaves a high off, and price them by the book's line played out (#269). Doubles − pip +0.190 [+0.180, +0.200] of contracts made; level at +0.004 [−0.010, +0.019] against a pip suit of three.
**Touched pages:** [[book-assumptions]] [[book-doubles-table-2026-12-27]] [[ch9-at-the-table-2026-10-17]]
**Flag:** a book rule can stop a batch on a zero-mass belief (#270).

## [2026-12-27 | lem | Watching units grow]

**Added:** [[lem-watch-units-grow-2026-12-27]]. New ground is mostly near a unit's old ground through another net's units (unrelated share 0.18 narrow, 0.11 wide), but a step borrowed from another unit is already part of the way there (0.40, 0.27 in layer 1), and on input bits
the two tie. The sealed control, a net trained on random targets, was void because its units died. 2 of 6 predictions held. A reader's shared theme is cheap: 13 of 40 shuffled pairs got a good one.

## [2026-12-27 | book | Book: two trumps, called and played as Hands 26 and 27 do]

**Changed:** `menu_choice` and `menu.silas` call a suit of exactly two trumps, its two highest, when a hand of four doubles or more cannot bid 30 any other way (*Winning 42* pp. 91-95): up to 36 with one off or none (Hand 26), 30 with two (Hand 27). The two agree on all 51,108 hands of four doubles or more. A bidder out of trumps with one still out is now in a crisis: dead doubles that call for count first, then the count doubles, then the other winners, the off last. With one trump left and more out than it can draw, the dead double goes ahead of it. With two high trumps and one off, trumps go first.
**Touched pages:** [[book-assumptions]] [[book-doubles-gate-2026-12-27]] [[silas]]
**Ours, not the book's:** the price of the offs, 36 with no off, and preferring a doubles bid of 30 (the book prefers two trumps on Hand 26). The 84 it allows on Hand 26 when far behind is not in the menu.

## [2026-12-27 | 818bb854 | Zeb passes some early 36s]

**Added:** [[zeb-early-36-2026-12-27]] reports 28 extra wins in 512 games against the 36 opener.
**Updated:** [[the-demon]]. Zeb still raises 98% of early 36s.

## [2026-12-27 | book | Doubles or two trumps, on hands that fit both]

**Added:** [[book-doubles-two-trumps-2026-12-27]]. Doubles − two trumps −0.047 [−0.061, −0.033] of contracts made where doubles price at 30 (primary), −0.060 under, +0.070 over. A record no world agrees with is no reading, so `crisis-read` no longer ends a game (#270).
**Touched pages:** [[book-assumptions]] [[book-doubles-gate-2026-12-27]]
**Flag:** the menu still calls doubles at a price of 30; the repair wants fresh seeds.

## [2026-12-27 | lem | A second, unrelated job]

**Added:** [[lem-unrelated-job-2026-12-27]]. A net that plays 42 and names clothes from photos puts both jobs on the same units when they never meet in one row, with arbitrary pairs. Trained halves glued together cross when narrow and mostly do not when wide. When every row carries both, a wide net
parts them. So "coarser, never mixed" needs conditions. **Changed:** [[clean-neurons-42]], and rung 5 of the clean-neuron skill.

## [2026-12-27 | 3380ca51 | Wait for cpu-slot admission and check the pinned headless shell]

**Updated:** #267 on top of 3380ca51. The tests hold temporary slots until explicit release and observe registration before opening capacity. The e2e check asks the installed Playwright CLI for its headless shell after node setup and reports UNAVAILABLE if that build lacks its installation marker.

## [2026-12-27 | book | Five doubles priced at 30 go to two trumps]

**Added:** [[book-doubles-at-30-2026-12-27]]. On fresh seeds, five-double hands priced at 30 in doubles make 0.093 [0.078, 0.109] more of their contracts on the book's two trumps; four-double hands make 0.056 [0.025, 0.086] more in doubles. `menu_choice` and `menu.silas` follow: 35 hands moved.
**Flag:** those hands may now bid to 36 (31 on six); the games were played for 30, so the higher bid is untested.
**Touched pages:** [[book-assumptions]] [[book-doubles-two-trumps-2026-12-27]]

## [2026-12-27 | neon | Silas counts hidden worlds from three small arrays]

**Touched pages:** [[silas]]
**Found:** Tested our reading of Jason's 2026-10-13 parked idea ("3 uint[3]s") in `silas/src/physics.rs` beside `Allocation::count_only`. With Vandermonde's identity collapsing the third pair-sum into one binomial lookup, `count_three_arrays` matches `count_only` on all 66,969 exhaustive 0–4-tile cases, 20,000 random full-size pools with voids, impossible allocations (0), and the full hand (399,072,960). Release timings (1M iters): opening 6.1 ns vs 1,522.9 ns (250.6×), mid-hand with voids 15.6 ns vs 321.3 ns (20.5×), worst shape 31.1 ns vs 1,337.6 ns (42.9×). `count_worlds` now uses it; `count_only` is the test oracle; `PreparedFiber` is unchanged.
**Open:** Fresh-context review and full `scripts/check` before merging to `main`.

## [2026-12-27 | players | one opening lead against the net, and how often the net answers itself best]

**Added:** [[net-best-reply-2026-12-27]].
**Touched pages:** [[exact-hands-2026-12-27]], [[silas]], [[index-experiments]]
**Found:** deal 0, lead 6-5 against Zeb's field net wins 73,015,568 of 399,072,960 deals (0.1830). At trick 3 on 300 drawn deals the net's own tile
is a best reply in 0.586 [0.509, 0.663] of the 157 live positions; a random legal tile, 0.286.
**Open:** the other six leads of deal 0; policies that mix.

## [2026-12-27 | book | The repaired book is a page]

**Added:** [[repaired-book]] (#121). The book's eighteen rules, each with when it speaks, its reason, Zeb's price and tie share, and a deal to check by hand where another tile wins. Seventeen deals are new, late positions checked by `silas/tests/book_exceptions.rs`; the first lead keeps its two of 2026-10-13. The deals are chosen, not a sample.
**Flag:** the defence of the 84 throws a lone top tile once its double has been played, against p. 69: our encoding's miss (#271). The prices predate the encoding repairs.
**Touched pages:** [[w42]] [[book-study-2026-10-12]]

## [2026-12-27 | neon | First test of "one tiny model per hand" on unseen beliefs]

**Touched pages:** [[one-model-per-hand-2026-12-27]]
**Found:** Added reproducible seeded Rust experiment `walt1/examples/one_model_per_hand.rs` fixing seat 0's sixes-trump bid-30 opening hand (`[6, 11, 17, 20, 22, 25, 27]`), walking 80 reachable non-forced positions (64 seen / 16 unseen), and labeling 3,442 `(position, belief)` pairs across 46 exact void-mask beliefs (28 train, 12 unseen compositional double-voids, 6 unseen novel single-voids) with `walt1` (`N=128`, `n0=8`). On seen positions × unseen beliefs (1,041 pairs, 3,645 moves), a 13.6k-param belief-conditioned MLP cut splat MAE 47.3% vs a 9.5k-param belief-blind baseline (`0.0414` vs `0.0786`, estimated MC error `0.0169`) with predicted-vs-actual shift correlation `r = +0.8397` (`+0.8785` compositional, `+0.7155` novel-void, `+0.8442` on never-seen partner-void-in-trumps). On unseen positions × unseen beliefs, MAE dropped `0.1978 → 0.1681` with `r = +0.5395`, still 4× noisier than seen positions.
**Open:** Test more opening hands and denser position coverage.

## [2026-12-27 | lem | Leading and following, glued]

**Added:** [[lem-lead-follow-2026-12-27]]. Two halves of 42 that never meet in a row, glued. In a 24-neuron net it makes no difference to the finished net whether units keep their meaning when they meet the other job. In a 192-neuron net it triples sharing in layer 1. Bidding and defending, closer kin, do share a reason. One of seven sealed predictions held, one in part.
**Touched pages:** [[clean-neurons-42]]

## [2026-12-27 | book | The defence of the 84 keeps a lone winner]

**Repaired:** `defend-the-84` (#271). Once a suit's double has been played, one tile above a tile still out is a winner (`takes-alone` in the prelude), and the top tile left is kept as long as a live double (`top-tile-left`; that rank is ours, p. 72 does not name it).
**Touched pages:** [[repaired-book]] (a new exception deal for the rule) [[silas]]
**Flag:** the study's prices of this rule are unaffected: the pour has no bid of marks.

## [2026-12-27 | lem | How much weak firing a field net can lose]

**Added:** `lem.probe band`, which zeroes every unit's activations below its own cut, and Step 0 of [[neurons-basis-for-lem]]. To keep 95% of picks, only the weakest 5% (24 units) to 10% (192 units) of firings can go. By value, 192 units lose about 3% of their advantage when the weakest quarter goes. 24 units are less sparse than 192, in three seed pairs of three. Two of six sealed predictions held.
**Touched pages:** [[clean-neurons-42]]
**Flag:** the *strong* cuts in the naming studies (0.3 of the maximum, half the 99.9th percentile) describe what drives a unit hardest. They are not the only part of its firing that matters to play.

## [2026-12-27 | neon | Lone trump in the trump-set rules]

**Touched pages:** [[experiments/lone-trump-set-2026-12-27]], [[index-experiments]]
**Found:** Tested dropping `(own-legal other) (trump-tile other)` from the three ruff rules of `silas/examples/book/trump-set.silas` across six 3,000-deal populations (`random-unbid`, `bid-only-enough`, `risk-budget`, `marginal-30`, `optimist-2`, `optimist-3`). It adds 2, 25, 22, 19, 100, and 240 ruff frames (285 non-forced choice positions). Across those 285 positions, ruffing with a lone trump uniquely sets 71 vs 4 double-dummy (96 vs 1 against low non-count) and raises `draw-trump` paired-playout set rate from 25.2% to 60.1% (+34.8 pp, 176/100/9 by position); under the three non-optimist bidding policies 24 of 28 choices set either way. Removed the second-trump clause from `trump-set.silas` and updated `core-pins.txt`, `book_rules.rs`, and `cli.rs`.
**Open:** The book player (`arena/book_play.py`) reads this file and has not been replayed against Zeb with it.

## [2026-12-27 | players | A long opening lead solves in shares]

**Added:** `Solver::solve_share` in `silas/src/player/orders.rs`; `exact_root --share k/n`.
**Touched pages:** [[exact-trick1-2026-12-27]] (Cost: shares, and a table 250 times smaller costs a fifth more states).
**Open:** the `Table` leads of deals 5, 12, 15 and 39 are running.

## [2026-12-27 | book | The repaired rules priced against Zeb again]

**Result:** all eighteen rules at the 4,343,426 planned positions of the 250,000-deal pour, with the encodings as repaired. Eleven moved, six allow the same tiles everywhere, `defend-the-84` never speaks there. Largest: `partner-plays-the-top-trump` −0.040 → −0.016, `low-from-a-pair` −0.020 → −0.009 (below the noise floor). `follow-with-the-off` moved away from Zeb; the clause that did it is our reading, not the book's.
**New:** `scenario/book_prices.py` (walk and read), with `scenario/tests/test_book_prices.py`. October's table comes out again from October's output.
**Touched pages:** [[repaired-book]] [[book-study-2026-10-12]]

## [2026-12-27 | book | The defence of the 84 keeps the suit with more tiles out]

**Closed:** the last aggregate gap in `defend-the-84` (pp. 66, 70, 72). Between two doubles, or two pairs, the one with fewer tiles to watch for goes; even, either pair may go and between doubles the rule is silent. The count is of tiles the keeper could take (`fewer-watched-for`): `more-out`, which counts every tile of the suit, ties the book's own example.
**Touched pages:** [[repaired-book]] [[silas]]
**Flag:** not measured in play; the pour has no bid of marks.

## [2026-12-27 | lem | Counting a unit's jobs: the calibration gate failed]

**Added:** `lem.probe modes`, which clusters a unit's firings by what drives them and weighs each cluster by ablation damage, and its gate on the hand net in [[neurons-basis-for-lem]]. It calls 11 of 17 one-job units one job (bar: 16). It counts the ways a unit is switched on, which is not the number of its jobs. A reviewer's extra rule, joining alternatives that never meet, would reach that bar, but it was written after the results.
**Touched pages:** [[clean-neurons-42]]
**Flag:** no trained net has been mode-counted, and `N_eff` should not be quoted as a job count.

## [2026-12-27 | lem | Second mode gate failed on its controls]

**Added:** [[neurons-basis-for-lem]] records 119/120 held-out rules with one dominant mode. The three split controls all had a branch below 2% even in the answer key. Reader separation remains untested by this gate.
**Flag:** isolate the votes before trying again.

## [2026-12-27 | book | A clause of ours comes out of follow-with-the-off]

**Result:** the rule no longer refuses an off that nothing left can beat in the suit led (#146's clause, roster 0218). No page states the refusal; pp. 11 and 79 lean against it. Chance-corrected +0.11 → +0.20, price −0.008 → −0.005 (both below the noise floor), at 66,940 positions; the other seventeen rules did not move. Of the 43 census plays it was made for, 35 were count put on the setters' trick, a separate silence (−0.058 where count is all the rule allows).
**Touched pages:** [[repaired-book]]

## [2026-12-27 | players | The exact player for public orders costs about half the CPU]

**Changed:** `silas/src/player/orders.rs`: the last trick is counted directly, one deal left is played out directly, no scratch zeroed per state. Same counts.
**Touched pages:** [[exact-trick1-2026-12-27]] (Cost). Relabelling tiles to merge states was tried and dropped: it merges 2% to 15%.
**Open:** the `Table` leads of deals 12, 15 and 39 are running; deal 5 is solved and goes on the page with them.

## [2026-12-27 | players | Seven opening leads, exact against Zeb's net]

**Result:** deal 0's seven leads are all solved with the field net in the other three seats. Best is 5-4, 81,884,787 of 399,072,960 deals (0.2052); the net's own 6-5 is third (0.1830). Against lowest-tile seats the 6-5 is best, against partner-feeding seats the 4-0: three models, three best leads. One deal, not a rate.
**Touched pages:** [[exact-hands-2026-12-27]], [[silas]]

## [2026-12-27 | 0466d9a4 | Walt bids on fresh deals]

**Added:** [[walt-bidder-registered-2026-12-27]] follows [[walt-bidder-2026-11-02]] with 64 mirrored pairs (#254).

## [2026-12-27 | lem | Leading and following without glue]

**Added:** [[lem-whole-nets-2026-12-27]]. Nets trained whole on two jobs. A unit votes the same when bidding and defending. When leading and following it is shared, but its votes lean weakly the opposite way (40 fresh nets; equally good nets with one job in code do not), which we did not predict. A shared output head forces like votes and, with room, parts the units.
**Corrected:** [[lem-lead-follow-2026-12-27]]: about 0.010 of the 0.011 that readable rows gained in the bidding split is a common input language, not kept meaning.
**Touched pages:** [[clean-neurons-42]]

## [2026-12-27 | players | The exact player against seats that mix their plays]

**Built:** `silas/src/player/mixed.rs` (roster 0247): three weighted lists, every count whole in 128 bits. Equal to the rational player that lists worlds at three or fewer tricks to go, for both readings of the record, and to the plain lists where no seat mixes.
**Cost:** seconds at four tricks to go for seats that play any legal tile alike (8.4 s and 18.7 s on two deals); weighted beliefs almost never meet, so memory hardly helps. Five or more not tried.
**Touched pages:** [[exact-hands-2026-12-27]], [[silas]]

## [2026-12-27 | players | Table leads of deals 5, 12 and 15, exact]

**Result:** the opening leads of deals 5, 12 and 15 are solved exactly with partner-feeding seats (roster 0207). The best lead differs from the one against lowest-tile seats on three of six deals (0, 5, 12), costing up to 8.5 points in a hundred on deal 5. Walt's recorded lead is a best one on five of six; on deal 12 it is fourth.
**Touched pages:** [[exact-trick1-2026-12-27]]
**Open:** deal 39 is running.

## [2026-12-27 | book | Five doubles on two trumps, played at the bid]

**Added:** [[book-two-trumps-at-their-bid-2026-12-27]]. The 35 hands make 0.844 [0.833, 0.855] at their two-trump price, level in marks with doubles at 30. Over a standing bid, going on is worth 0.068 marks less than passing [−0.106, −0.029], so `menu_choice` and `menu.silas` stop them at 30.
**Touched pages:** [[book-doubles-at-30-2026-12-27]] [[index-experiments]]
**Corrected:** 30 of the 35 hands are priced at 36 and 5 at 31, not 29 and 6.

## [2026-12-27 | lem | The borrowed step, sealed]

**Added:** [[lem-borrowed-step-2026-12-27]]. On fresh nets a layer-1 unit's step lands nearer its old ground than a borrowed one (+0.29 at 24 neurons, +0.15 at 192). Through a net with another target it holds at 24 and is not settled at 192. Layer 2 is open once the ground is matched. 3 of 7 sealed predictions held.
**Touched pages:** [[lem-watch-units-grow-2026-12-27]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-27 | book | The bidder keeps count off the setters' trick]

**Result:** `follow-with-the-off` plays a plain bare off, not a five or the 6-4, while a setter is taking the trick, and is silent when the count is the only one (roster 0237). No page names the bidder's choice; the rule carries over his partner's play on p. 111. Chance-corrected +0.20 → +0.41, price −0.005 → −0.003 (below the noise floor), at 63,288 positions; playing the count where the rule is now silent cost 0.061. `trump-set` is re-priced after its own change: +0.06 → +0.11, −0.030 → −0.031.
**Touched pages:** [[repaired-book]]

## [2026-12-27 | players | A drawn sample of opening leads, registered; deal 39 finishes the seven]

**Result:** sixteen drawn deals are registered for exact opening leads under public orders (roster 0266); the solves are running. Deal 39 under partner-feeding seats is solved: 1-0 and 2-1 tie at 0.7198, and Walt's lead is one of them, so his lead is a best one on six of the seven ladder deals there (roster 0207). The solver costs about a quarter less.
**Touched pages:** [[lead-sample-2026-12-27]], [[exact-trick1-2026-12-27]], [[silas]]

## [2026-12-27 | players | Zeb counts Sevens deals]

**Updated:** [[shaker-variants]] C2. The bidder must beat even its partner. Zeb counts the winning deals exactly and exposes the probability and a marks-only bidding entry (#258).

## [2026-12-27 | lem | Why some votes oppose]

**Added:** [[lem-why-votes-oppose-2026-12-27]]. The standing facts a unit reads both when leading and when following ask for opposite votes (−0.15 [−0.17, −0.13], 40 fresh nets), and a split made afterwards puts it in the ruff (−0.40), not in following a trump lead (+0.73). The main prediction about names failed, reversed. 6 of 10 sealed predictions held.
**Touched pages:** [[lem-whole-nets-2026-12-27]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-27 | lem | Do a unit's two positions belong together?]

**Added:** [[lem-belong-2026-12-27]]. A unit's leading and following readings start as one function; training on both jobs loses a good part of that (own reading first for 0.92 of follow-only units, about 0.6 of units trained on both, 0.16 with no shared language). All three sealed predictions on that check held. The names' control gate failed narrowly, so the name results are reported without a verdict.
**Touched pages:** [[lem-why-votes-oppose-2026-12-27]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | book | Hand 26's group at the bid]

**Added:** [[book-two-trumps-under-30-2026-12-27]]. Over a standing bid, going on is worth 0.137 marks less than passing [−0.169, −0.105] against the book's rules, so `menu_choice` and `menu.silas` stop two trumps at 30 (521 hands moved). Field-v3 on the other side does not agree: +0.060 [−0.026, +0.146].
**Touched pages:** [[book-two-trumps-at-their-bid-2026-12-27]] [[book-assumptions]] [[index-experiments]]

## [2026-12-28 | players | Zeb lets more early 36s stand]

**Updated:** [[zeb-standing-37]] (roster 0182, 0292). Pricing 37 by how often it stood over 36 raised wins from 93 to 260 of 512 against that opener. All four gates passed on the registered deals. Head-to-head was 259/512 against the previous bidder.
**Touched pages:** [[zeb-early-36-2026-12-27]]

## [2026-12-28 | lem | What ties a unit's two positions, and what loses the tie?]

**Added:** [[lem-tie-2026-12-28]]. The second job costs tie even with room to spare (+0.16 [0.12, 0.20]); nearly all of that is the "I lead" bit plus less shared use of the count layout. The count layout is the largest single part of the tie that stays. Units keep almost nothing of their untrained selves, and shuffled trick weights give as strong a tie. All thirteen sealed predictions held, most of them already seen on the pilot; the second reviewer overturned four of our readings.
**Touched pages:** [[lem-belong-2026-12-27]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | book | a regular who learns your bidding and answers it]

**Added:** [[book-responding-regular-2026-12-28]]. The first opponent who changes his own bidding by what he learned of yours. Varying your style is worth +0.094 [+0.063, +0.124] marks a game more against him than against one with no memory; he gains 0.059 by learning a fixed style. Count caution, #149's style, taught nothing worth acting on; suit length did.
**Touched pages:** [[book-assumptions]] [[book-authority]] [[index-experiments]]

## [2026-12-28 | lem | A unit that reads "I lead": one name or two?]

**Added:** [[lem-lead-bit-2026-12-28]]. One name for both jobs keeps 0.72 of what two names score in units that read the bit, 0.87 in units that do not (−0.15 [−0.27, −0.03], sealed). The bit explains about a third of the gap in tie. Found afterwards on both batches of nets: first-layer neurons that work only when I follow, shut by that bit. All seven sealed predictions held; the second reviewer changed several readings.
**Touched pages:** [[lem-tie-2026-12-28]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | players | Exact replies behind the seven recorded leads]

**Updated:** [[exact-trick1-2026-12-27]] (roster 0313). All three followers solved under both public orders. On deal 39 the first follower, missing from the October ladder, prefers 5-4 under Lowest and 6-3 under Table.
**Touched pages:** [[trick1-ladder-2026-10-22]]

## [2026-12-28 | players | The best opening lead depends on the model on 10 of 16 drawn deals]

**Result:** all sixteen registered deals are solved exactly under three public models (roster 0266). Between lowest-tile and partner-feeding seats the best lead changes on 10 of 16, 0.625 [0.354, 0.848]; playing for the wrong one costs about 2 points in a hundred on average and 11 at worst. Walt's recorded lead is a best one on 7 of 16 [0.198, 0.701] and 8 of 16 [0.247, 0.753]; a random lead, 0.18 and 0.19. With highest-tile seats added, no lead is best under all three on 13 of 16 [0.544, 0.960].
**Touched pages:** [[lead-sample-2026-12-27]], [[exact-trick1-2026-12-27]], [[silas]], [[index-experiments]]

## [2026-12-28 | book | Hand 26's group over sound bidders]

**Added:** [[book-two-trumps-sound-bidders-2026-12-28]]. With sound bidders in the other three seats, going on beats passing by +0.052 [+0.019, +0.086] marks, where our overbidders gave −0.137. It is the 31 over an opponent that pays; 36, and going over his partner, do not. The menu does not move.
**Touched pages:** [[book-two-trumps-under-30-2026-12-27]] [[index-experiments]]

## [2026-12-28 | lem | Neurons that work only when I follow: names, and do they recur?]

**Added:** [[lem-following-only-2026-12-28]]. A good name for 0.59 [0.48, 0.71] of 64 following-only first-layer units; the sealed primary (interval clear of half) failed, eight other predictions held. They are no easier to name than matched two-job units. They recur in other nets, the gate only weakly. Found afterwards: one idea of play (third, partner winning with a tile that is not a double) is one neuron in 32 of 120 nets, and it does that job.
**Touched pages:** [[lem-lead-bit-2026-12-28]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | players | Zeb at Shaker's bidding cutoff]

**Experiment:** Screen the same deals under three rules and split the top bin at 0.85 (0314).
**Touched pages:** [[zeb-screen]], [[followme-doubles-suit-2026-11-02]], [[index-experiments]]

## [2026-12-28 | players | Seats that mix their plays: exact with five tricks to go]

**Result:** the exact player for seats that mix now solves five tricks to go: 3 CPU-seconds to 2,816 on five seeded deals solved whole, more on two others not finished (roster 0325). At four tricks it is 3 to 17 times faster, every count unchanged. The viewer's last two choices are solved deal by deal, and beliefs in proportion are solved once. Six tricks were not tried.
**Added:** `silas/src/player/last.rs`, `Solver::solve_share`.
**Touched pages:** [[exact-hands-2026-12-27]], [[silas]]

## [2026-12-28 | book | the lead at an overbidder's tens]

**Added:** [[book-lead-at-the-tens-2026-12-28]]. A regular who learns who bids 35 on ten-count offs and leads at the tens (p. 48). A null: the bidder's style moves the low tile's worth by +0.004 [−0.008, +0.016] of a set, so the games were not played. Leading the double that calls for a ten beats cheap Zeb's own tile by 0.022, unregistered, on two sets of deals.
**Touched pages:** [[book-assumptions]] [[book-responding-regular-2026-12-28]] [[index-experiments]]

## [2026-12-28 | lem | Eight rounds of revising names, and still climbing]

**Added:** [[lem-names-ceiling-2026-12-28]]. The revising namer went from three rounds to eight: 0.620 to 0.641 on 48 trained units, no ceiling found. Separate tries from round 3 do about as well as thinking on, no main idea changed after round 3, and untrained units gained as much. Twelve planted rules are named to 0.98 of the true rule's score.
**Touched pages:** [[lem-names-loop-2026-12-27]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | lem | Ideas of play written first, then looked for]

**Added:** [[lem-ideas-first-2026-12-28]]. Nineteen new ideas of play, saved before any net was asked: hardly any has a first-layer neuron (1.4 in 100), while the broader distinction inside them often does (55 in 100, mostly who is winning). Found afterwards: many nets have a dial for *partner is winning*, highest when I play last. The last page's partner neuron is rarer when coverage counts (6 of 40 nets).
**Touched pages:** [[lem-following-only-2026-12-28]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | players | Zeb gains 138 wins on fresh deals against 36]

**Experiment:** No win gain at 35, 258/512 head to head (0307).
**Touched pages:** [[zeb-standing-37]], [[index-experiments]]

## [2026-12-28 | lem | The partner-is-winning dial, sealed, and watched as it grows]

**Added:** [[lem-dial-2026-12-28]]. In 34 of 40 fresh nets a first-layer neuron is on whenever partner is winning and highest when I play last. The winner push comes first, the seat push joins between steps 1,000 and 7,000, then both grow in step. The height is part of how freely the net gives partner count.
**Touched pages:** [[lem-ideas-first-2026-12-28]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | players | The exact player sits with seats that waver between near ties]

**Experiment:** Zeb's net sharing its near ties in the other three seats (`NetMixer`), solved exactly at five tricks to go in seconds and at six in minutes (three deals of six); the last two choices now serve seats that read the table (roster 0338).
**Touched pages:** [[exact-hands-2026-12-27]], [[silas]], [[index-experiments]]

## [2026-12-28 | lem | A play traced without its neuron, and a play missed because it is rare]

**Added:** [[lem-trace-2026-12-28]]. Small nets vote tile by tile for what beats the tile on the table and leave most of the question of what I hold to the filter for legal tiles. They miss a choice within an off suit (0.53, Walt 0.81); one input bit or five times as many such rows brings 0.72.
**Touched pages:** [[lem-ideas-first-2026-12-28]] [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | book | the double that calls for a ten]

**Added:** [[book-double-for-a-ten-2026-12-28]]. The registered test of p. 47's double at 30-34 and 35 and up, with Zeb on 16 worlds, 160 worlds and as deployed. On 160 worlds a null at 30-34 (−0.001 [−0.009, +0.007]) and just above zero at 35 and up (+0.006 [+0.0001, +0.012]); against the deployed Zeb none (−0.002 [−0.007, +0.003]). The earlier +0.022 was mostly a 16-world Zeb.
**Touched pages:** [[book-lead-at-the-tens-2026-12-28]] [[index-experiments]]

## [2026-12-28 | players | Saved opening shares against near ties]

**Experiment:** Deal 0, 6-5, margin 131072. Three shares took 140, 265 and 212 seconds. Sum wins and use the root mass once (0364).
**Touched pages:** [[exact-hands-2026-12-27]]

## [2026-12-28 | lem | One input bit, or twice the width, for a rare play in a net of the field net's size]

**Added:** [[lem-field-net-bit-2026-12-28]]. The bit *I am out of the suit led* helps a little over all plays (regret 0.332 against 0.339) and much on the rare play (0.23 against 0.33); doubling both layers does as much there and far more elsewhere. Averaging the last three saved weights is free and gains about as much as the bit.
**Touched pages:** [[lem-trace-2026-12-28]] [[clean-neurons-42]] [[scenario-player]] [[index-experiments]]

## [2026-12-28 | players | Zeb's bidder beats Walt's by half a mark a game]

**Experiment:** 64 fresh mirrored pairs, one 0.8 rule, Walt playing every seat: Walt's bidder 58/128, −0.508 marks/game [−0.914, −0.102] (#254, roster 0346).
**Touched pages:** [[walt-bidder-against-zeb-2026-12-28]], [[walt-bidder-registered-2026-12-27]], [[walt-bidder-2026-11-02]], [[scenario-player]], [[index-experiments]]

## [2026-12-28 | book | Raising a sound bidder on two trumps]

**Added:** [[book-two-trump-raiser-2026-12-28]], `RespondingBidder(two=True)`, `scenario/two_trump_raiser.py`. Raising at any turn is not settled over whole games (+0.039 [−0.018, +0.095] marks per 1,000 games). Split by his partner's turn, on fresh registered deals: +0.202 marks a raise once his partner has bid, −0.113 while his partner is still to bid, a difference of +0.315 [+0.165, +0.458].
**Touched pages:** [[book-two-trumps-sound-bidders-2026-12-28]] [[book-responding-regular-2026-12-28]] [[index-experiments]]

## [2026-12-28 | players | Does the best reply survive near ties?]

**Experiment:** Paired exact replies at S0's third play on deals 1300–1399, registered at cc18e557 (0374).
**Touched pages:** [[net-waver-2026-12-28]], [[index-experiments]]

## [2026-12-28 | book | The partner's turn in the regular's answers]

**Added:** [[book-partners-turn-2026-12-28]], the partner's turn in `arena.responding.situation`, `scenario/partner_turn.py`, `scenario.responding probe --partner`. Both answer files are fitted again. On 600,000 held-out deals the turn alone is worth +0.38 [+0.07, +0.69] marks per 1,000 deals with the bidder's style known and −0.70 [−1.26, −0.14] with no memory; new answers against old, +4.64 [+3.68, +5.61]. Whole games are running.
**Touched pages:** [[book-two-trump-raiser-2026-12-28]] [[book-responding-regular-2026-12-28]] [[index-experiments]]

## [2026-12-28 | lem | Names from a neuron's votes as well as its rows]

**Added:** [[lem-names-votes-2026-12-28]]. Showing a layer-2 unit's 28 output weights beside its rows lifts names by 0.017 [0.005, 0.031] at the same calls (sealed as a tie: failed), nearer 0.01 without two misread sentences. Another unit's votes give no gain. From rows alone a blind reader can pick a unit's votes 0.72 of the time.
**Touched pages:** [[clean-neurons-42]] [[index-experiments]]

## [2026-12-28 | players | A bolder Walt outbids Zeb]

**Experiment:** Walt's bidder with its cutoff down from 0.80 to 0.70 (chosen on old deals), Walt playing every seat: +0.586 marks/game [+0.102, +1.062] over Zeb's at 0.80 on 64 fresh pairs, +0.375 [+0.078, +0.680] with both at 0.70 on 128 (#254, roster 0370).
**Touched pages:** [[walt-bidder-cutoff-2026-12-28]], [[walt-bidder-against-zeb-2026-12-28]], [[scenario-player]], [[index-experiments]]

## [2026-12-28 | book | The partner's turn: whole games read]

**Updated:** [[book-partners-turn-2026-12-28]] is complete. Over 39,600 registered games the learning regular with the new answers beats the same games with the old by +55.7 [+40.8, +70.4] marks per 1,000 games, and wins 7.7 [4.8, 10.8] more. The old answer to a loose bidder's 30 was within its own noise of zero.
**Touched pages:** [[book-partners-turn-2026-12-28]] [[index-experiments]]

## [2026-12-28 | lem | Names from a neuron's named inputs as well]

**Added:** [[lem-names-inputs-2026-12-28]]. Showing a layer-2 unit's twelve hardest feeders by blind name lifts its name by 0.011 [0.001, 0.021] over rows and votes at the same calls; planted circuits gain 0.047. Even perfect strong-or-not names for the feeders lose most of what they carry. A lead: in wide nets, training makes brakes that keep most positions out.
**Touched pages:** [[clean-neurons-42]] [[index-experiments]]
