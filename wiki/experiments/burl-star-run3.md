---
title: Burl STaR Run-3 (filter-only, strict pool)
kind: experiment
first_seen: 2026-04-25
last_updated: 2026-12-26
status: complete
---

## Goal

Filter-only [[star]] pass on the 1062-row strict pool from [[burl-2000-harvest]], rank-8 lr-3e-5 1-epoch on M5 Max. Isolates one variable: does [[burl]] learn good reasoning when shown only Burl-already-correct traces, before adding [[r1-rationalization]]? Run-2 (the prior 71-row attempt) collapsed to loss 0.10 and looped on history strings — postmortem at `scratch/belief_trajectory_rollout/star/POSTMORTEM_002918.md` traced it to a tiny corpus crossed with rank-16 + lr-1e-4. Run-3 is the conservative redo on a 10× larger corpus with a capacity-bounded rank.

## Recipe

Corpus: 1062-row strict pool from [[burl-2000-harvest]] (`ALL_AGREE_CORRECT` + `BURL_ALONE_FIXES` + `BOTH_FIX` + `BURL_INDEPENDENT_RIGHT` + `BURL_FOLLOWS_PI_RIGHT`), with `--min-assistant-chars 300` strip — yields 1025 decisions (37 emptied by the filter), split 820 train + 205 val decisions = 2686 train + 665 val assistant rows (per the corpus `manifest.json`). Pre-built at `scratch/belief_trajectory_rollout/star/corpus_strict_min300_FROM_HARVEST_BATCHED_20260425_072910/`. Token cap follows [[max-tokens-2048-floor]]; the underlying harvest's per-wave resilience is documented at [[batched-harvest-resilience]].

Hyperparameters: rank=8, lr=3e-5, 1 epoch, `--steps-per-eval 50`, `--early-stop-val-rise 1.02 --early-stop-patience 2` (multiplicative — 1.02 = 2% above best, not 0.02). Best-checkpoint snapshot lands the lowest-val-loss params, not the final iteration. Trainer: `burl/train/star_mlx.py`. `--preserve-thoughts` is **load-bearing** (see [[preserve-thoughts]]) — without it the Gemma 4 chat template strips `<|channel>thought...<channel|>` regions before tokenization and the adapter learns to skip reasoning at inference (run-3b).

Eval: held-out 560 (`harvest_20260424_133611/`), `D_required_first` via `eval_adapter_smoke.py`. The eval defaults to `max_tokens=8192` for parity with the run-3c sequential reference (`run3c_eval_seq560_20260425_181016/`); add `--batch-size 6` (proven on M5 Max with belief+gus loaded) to route through `GemmaLocalNativeBatched` and the harvest-batched lockstep loop. Smoke (n=6, batch=6) matched the sequential reference within 1 decision out of 6 (acceptable temp=0.6 stochastic noise — see `run3c_smoke_n6b6_20260426_005343/`). Re-tag against `per_decision_eval_k200.jsonl` and compare bucket distributions to the unadapted 560 baseline.

Full plan and rationale: `burl/STAR_RUN3_PLAN.md` (deleted; @ 233b7dc5).

## Pre-flight findings

Scout pass on 2026-04-25 caught that the prior session's corpus had been sourced from the held-out eval harvest — training on the eval set would have invalidated all downstream comparisons. Corpus rebuilt from `harvest_batched_20260425_072910/`. See [[burl-2000-harvest]] "Footgun caught (2026-04-25)".

## Training

### Run-3 (three failed launch attempts)

Three launch attempts on 2026-04-25 afternoon; all three died before the adapter was written.

**Attempt 1** (`run3_20260425_144858_DIED_AT_BASELINE_VAL_PARENT_SHELL_KILLED/`): launched as a sub-agent background bash. Killed at iter ~29/50 of baseline val eval when the parent Claude Code session was renamed/`/remote-control`'d — the trainer process was a child of the dying shell. Lesson: trainers must be launched with full session detachment (`nohup setsid` or equivalent), not as Bash-tool children.

**Attempt 2** (`run3_20260425_145914_DIED_BARE_PYTHON_NO_MLX/`): relaunch using bare `python` instead of `.venv/bin/python` — `mlx` isn't on the system Python. Exited immediately with `ModuleNotFoundError`. Lesson: any venv-bound dependency must be invoked through the venv interpreter; never `python ...`, always `.venv/bin/python ...`.

**Attempt 3** (`run3_20260425_150538_FAILED_MLX_OOM_AT_ITER_487/`): the real run. Detached via `nohup ... </dev/null >log 2>&1 &; disown`. Recipe as planned. Survived ~37 min before crashing with `RuntimeError: [metal::malloc] Resource limit (499000) exceeded` at iter 487/1343. The `train_mlx` exception handler only catches the local `EarlyStopRequested`, so the in-memory best snapshot (val 0.302 at iter 450) was lost. **No adapter weights written for any of the three attempts.**

### Run-3b (no preserve-thoughts; succeeded)

Run-3 hyperparameters relaunched with `--max-seq-length 2048` (down from 4096) to clear the OOM ceiling. `nohup setsid` detachment held. Trained 32 min wall, early-stopped at iter 849/1343, best val **0.238** at iter 749. Adapter at `scratch/belief_trajectory_rollout/star/adapters/run3b_20260425_160517_maxseq2048/adapters.safetensors`.

### Run-3c (preserve-thoughts ON; only delta)

Same recipe as run-3b with `--preserve-thoughts` flipped on. Trained 45 min wall, early-stopped at iter 1149/1343, best val **0.268** at iter 949 — settles ~13% higher than run-3b and takes ~300 more iters to converge. Curve shape (concave-down then plateau) is the same; preserve-thoughts is harder to fit because each row carries ~500 extra varied thought tokens vs ~50 short tool-call tokens. Adapter at `scratch/belief_trajectory_rollout/star/adapters/run3c_20260425_172329_preservethoughts/adapters.safetensors`.

| Run    | preserve-thoughts | Best val | Best iter | Wall   | Adapter on disk |
|--------|-------------------|----------|-----------|--------|-----------------|
| run-3  | n/a (3 launches)  | 0.302 (in-memory only) | 450 | crash @ 37min | none |
| run-3b | OFF (default)     | 0.238    | 749       | 32 min | yes             |
| run-3c | ON                | 0.268    | 949       | 45 min | yes             |

## Eval (held-out 560)

### Run-3b eval (partial — killed at n=113)

Eval at `scratch/belief_trajectory_rollout/star/eval/run3b_eval_seq560_20260425_164239/`. Killed partway through (unrelated to the experiment) — the live snapshot read 113/560, but the dir actually holds 130 parseable `trace_summary.json` files (decisions 0–129; the 2026-04-26 rescore uses all 130: match 58.5%, |Δ| 2.98). Partial result at the n=113 snapshot:

| Metric | Run-3b @ n=113 |
|---|---|
| Bot-match | 60.2% |
| Legal | 100.0% |
| Mean \|Δ\| | 2.89 |
| **Thought-block presence** | **0 / 113 = 0%** |

The failure that matters: the adapter learned to emit tool calls and final commits, but **never** the `<|channel>thought...<channel|>` block that Burl's reasoning lives in. Stripped from training rows by the chat template's `strip_thinking()`, gradient-invisible, and therefore absent at inference.

### Run-3c eval (full n=560, 4.1h wall)

Eval at `scratch/belief_trajectory_rollout/star/eval/run3c_eval_seq560_20260425_181016/`. Final result on the full held-out 560:

| Metric | Run-3c @ n=560 | Run-3b @ n=113 |
|---|---|---|
| **Thought-block presence** | **537 / 560 = 95.9%** | 0 / 113 = 0% |
| Bot-match | 373 / 560 = 66.6% | 60.2% |
| Legal | 560 / 560 = 100.0% | 100.0% |
| Mean \|Δ\| | 2.111 | 2.89 |
| **Mean signed Δ** | **−1.984** | not measured |
| Wins (Δ>0) / Ties (Δ=0) / Losses (Δ<0) | 22 / 373 / 165 | not broken out |

Within run-3c, decisions split by whether the model emitted a thought block:

| Subset            | n   | Bot-match | Mean \|Δ\| | Mean signed Δ |
|-------------------|-----|-----------|-----------|---------------|
| Thinking          | 537 | 66.7%     | 2.110     | −1.985        |
| No-thought        |  23 | 65.2%     | 2.130     | −1.965        |

At n=304 the gap looked like ~8pp on bot-match; at n=560 it is ~1.5pp, and nothing on |Δ|. With 23 decisions on one side this split cannot say whether thinking helps.

**Honest reading: bot-match alone undersells the picture.** The 66.6% bot-match is mostly the **373 ties** (66.6% of decisions) — agreement with the bot. Among the 187 disagreements, the adapter has **22 wins** and **165 losses** — a 7.5:1 lossy split, with mean signed Δ = −1.98. Run-3c is an adapter that *thinks consistently and plays legally*, but **trades poorly with the baseline bot when it deviates**. This is the [[regret-eval]] reframe applied to Burl evaluation: bot-match is necessary but not sufficient evidence of "playing well." Against base Gemma, see "Did it play better?" below.

## Verdict

**Trained without `--preserve-thoughts` the adapter stops thinking (0% of decisions). Trained with it, it goes on thinking (95.9%; base Gemma, 98.4%), and plays no measurably better than base.** Run-3b confirms what [[preserve-thoughts]] already suspected at iter-5 scale: training a Burl LoRA without preserve-thoughts produces a tool-call-only adapter that has trained reasoning *out* of the model. Run-3c is the cleanest preserve-thoughts vs no-preserve-thoughts A/B in the project to date — same recipe, same corpus, same early-stop, same eval — and the variable flips both the training-time loss target (thought tokens reach gradient) and the inference-time behavior (~95% of decisions emit thoughts).

A 0.27% LoRA can flip whether the model thinks at all. That is the lesson that joins the recipe-lesson canon for [[star]].

Scored against `burl/STAR_RUN3_PLAN.md` §"Success criteria" (@ 233b7dc5):

- run-3: hard fail (no adapter) — see Training §Run-3.
- run-3b: training succeeded, eval ran on 113/560, **thought-block emission 0%** — degenerate but informative.
- run-3c: training succeeded, eval complete (n=560), **thought-block emission 95.9%, bot-match 66.6%, |Δ| 2.11, mean signed Δ −1.98** — a win on the *reasoning-emission* axis, and no measurable gain on the *plays-better-Texas-42* axis (below).

## What's next

What the evals say about play, and what they leave to do.

### Did it play better?

Not measurably. Regret is the E[Q] given up against the best play, K=200 ([[regret-eval]]), and the intervals are 95%.

| Comparison | Decisions | Base | Run-3c | Change | Better / worse |
|---|---:|---:|---:|---|---:|
| the held-out 560, same harness, 8 turns each | 560 | 2.30 | 2.17 | −0.13 [−0.62, +0.34] | 107 / 91 |
| of those, the model chose both times | 333 | 2.58 | 2.56 | −0.02 [−0.62, +0.60] | 56 / 54 |
| the two 2,000-decision harvests, run-3c with 12 turns | 2,000 each | 1.80 | 2.05 | +0.25 [−0.03, +0.54] | |

The harvests played different deals of the same difficulty: the [[gus]] policy head gives up 0.527 on one set and 0.528 on the other. On the held-out 560 it gives up 0.551, and Q-mean 0.518. [Script](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07/blob/main/belief_trajectory_rollout/star/did_the_adapter_play_better.py) and [full output](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07/blob/main/belief_trajectory_rollout/star/did_the_adapter_play_better.txt).

**Who chose the move.** When a run is out of turns the harness plays the move with the best E[Q] it has seen, and the score counts that move as the adapter's. It made 12% of base's moves and 34% of run-3c's. Every comparison here needs the row where the model chose both times.

**The −39%.** The April report pairs run-3c with a second base run on the first 180 decisions, 3.13 → 1.92, and calls that the same-harness pair. It is the other way round. Run-3c and the first base run played one decision at a time; the second base run played in batches of six. On those 180 decisions base moved +0.52 [−0.36, +1.32] between its own two runs. The other 380 decisions go +0.14 [−0.39, +0.70] for run-3c. And of the −1.22, −0.78 comes from the 50 decisions where only run-3c's move was the harness's.

**Mended mistakes.** On 95 of the 560, base alone broke a right consensus of the policy head and Q-mean. Run-3c finds the best play by itself on 20 of them, 21%. Base, asked a second time, finds it on 10 of 41, 24%. That is what a second try is worth without any training.

Run-3c was carried forward to [[burl-harvest-2]] because it thinks. On the 130 decisions both adapters played, it and run-3b cannot be told apart on play ([[preserve-thoughts]]).

### FORCED_COMMIT inflation diagnosis (closed)

Full report: `scratch/belief_trajectory_rollout/star/FORCED_COMMIT_DIAGNOSIS_2026-04-26.md`. Summary:

- **`--preserve-thoughts` is NOT the cause.** run-3b (no thoughts) and run-3c (with thoughts) force at the same ~33% rate (vs base 12%). The cause is the LoRA fine-tune itself.
- **Failure shape: 134 of 158 newly-forced decisions hit exactly n_turns=8** (the default cap), 0 bailed, 0 degenerate. The adapter is doing real strategic exploration (explore_game / probe_best / probe_worst patterns) but never narrowing to a commit. `belief_trajectory` gets called 2.04× per forced decision on average — often duplicate calls back-to-back.
- **`n_legal=2` ("two trumps to choose between") is over-represented** in newly-forced (33% vs 23% in not-forced). Spot-checks on `n_legal=1` decisions show the adapter sometimes mis-reads the trump declaration, attempts illegal commits, gets rejected, and burns recovery turns.
- **It needs more turns; it can still stop.** Given 12 turns, run-3c is forced in 183 of 2,000 decisions (9.2%), as often as base with 8 ([[commit-discipline-collapse]]). Harvest-2 and run-4 used 12.

### Training-side follow-ups

1. **Why does run-3c skip thinking on ~5% of decisions?** Inspect those traces against the trained corpus — are they multi-turn corrections, forced-commit trips, or genuine "model decided not to think" cases? If the corpus contains rows where Burl committed without thinking (e.g., on forced-commit fallback), the adapter is faithfully reproducing that minority behavior.
2. **Loss-weighting on thought tokens.** Preserve-thoughts puts thought tokens in the loss with uniform weight against tool-call tokens. Up-weighting thoughts (or down-weighting the verbatim-template tail) may further improve thought-block coverage and match rate.
3. **[[r1-rationalization]] on the 299-row `BURL_BREAKS_CONSENSUS` bucket** is the next training experiment candidate, gated by [[reasoning-coherence-verification]] (don't ship rationalization without a verifier in the loop, per the [[candlewax]] workstream). Should be run with `--preserve-thoughts` from the start. The gating constraints are (a) verifier in loop and (b) corpus discipline. Target list extracted: `scratch/belief_trajectory_rollout/star/bbc_source_harvest_targets_2026-04-26.jsonl` — 299 rows from source harvest, mean burl_regret 6.04, max 49.06; top-10 highest-regret targets are decisions where Burl played 22+ Q-points worse than oracle. The 26 BBC decisions where run-3c kept the same wrong play as base-Burl are at `scratch/belief_trajectory_rollout/star/deeply_learned_wrong_2026-04-26.jsonl` (gi=9, 20, 65, 112 are stable across base + run-3b + run-3c). Base, asked again, repeats its own lone mistake in 18 of 41, so "deeply learned" takes more than two runs to show.
4. **Resumable checkpointing on `star_mlx.py`** — **resolved**. `--steps-per-checkpoint N` (default 100) writes the best-val snapshot to `{adapter-out}/checkpoint_iter{N}/adapters.safetensors` and atomically mirrors it at `{adapter-out}/adapters.safetensors`; `--resume` reads `checkpoint_state.json` and trims `total_iters` by the resumed count. LR schedule restarts from zero on resume (crash-recovery, not bit-perfect). Policy: [[resumable-checkpointing]].
5. **Generic-exception catch in `train_mlx`** — **resolved**. `train_mlx` wraps `train(...)` in `try/except Exception`; on any non-`_EarlyStopSignal` crash, `_save_crash_snapshot` writes `{adapter-out}/best_on_crash/adapters.safetensors` + `crash_info.json` (iter, exc type/msg, traceback) before re-raising. The OOM that took attempt 3 would now leave a recoverable adapter on disk.

## Pointers

- Plan: `burl/STAR_RUN3_PLAN.md` (deleted; @ 233b7dc5)
- Trainer: `burl/train/star_mlx.py`
- Tracked corpus builder: `burl/train/star_corpus.py` (CLI: `burl/train/build_star_corpus.py`)
- Original run-3 corpus builder: `scratch/belief_trajectory_rollout/star/build_filtered_corpus.py`
- Training corpus: `scratch/belief_trajectory_rollout/star/corpus_strict_min300_FROM_HARVEST_BATCHED_20260425_072910/`
- **Run-3b adapter**: `scratch/belief_trajectory_rollout/star/adapters/run3b_20260425_160517_maxseq2048/adapters.safetensors` (train log alongside)
- **Run-3c adapter**: `scratch/belief_trajectory_rollout/star/adapters/run3c_20260425_172329_preservethoughts/adapters.safetensors` (train log alongside)
- Run-3 quarantined adapter dirs (all failed, under `scratch/belief_trajectory_rollout/star/adapters/`): `run3_20260425_144858_DIED_AT_BASELINE_VAL_PARENT_SHELL_KILLED/`, `run3_20260425_145914_DIED_BARE_PYTHON_NO_MLX/`, `run3_20260425_150538_FAILED_MLX_OOM_AT_ITER_487/`
- Run-3b eval dir: `scratch/belief_trajectory_rollout/star/eval/run3b_eval_seq560_20260425_164239/`
- Run-3c eval dir: `scratch/belief_trajectory_rollout/star/eval/run3c_eval_seq560_20260425_181016/`
- Eval harness: `scratch/belief_trajectory_rollout/star/eval_adapter_smoke.py` (flags: `--batch-size N` for batched mode via `GemmaLocalNativeBatched`, default 1 for sequential parity; `--max-tokens N` default 8192; `--resume-dir` to skip already-complete `decision_<gi>/trace_summary.json` for crash recovery; per-wave incremental `summary.json` write so a kill mid-run preserves progress)
- Eval corpus (held-out): `harvest_20260424_133611/`
- **Tracked STaR-shaped rescorer** (it reads thoughts from the event logs; `thought_block_present` in the April rows of base, run-3b and run-3c only says that `belief_trajectory` was called): `burl/eval/star_metrics.py` (CLI: `burl/eval/star_eval_report.py`)
- **Original STaR-shaped rescorer**: `scratch/belief_trajectory_rollout/star/star_eval_report.py`
- **STaR-shaped rescore report (run-3b vs run-3c)**: `scratch/belief_trajectory_rollout/star/STAR_EVAL_REPORT_2026-04-26.md`
- Postmortem of the 71-row collapse: `scratch/belief_trajectory_rollout/star/POSTMORTEM_002918.md`
- Live snapshot (run-3b/3c arc): `scratch/belief_trajectory_rollout/star/RUN3BC_LIVE_SNAPSHOT.md`
- Pre-launch prediction: `scratch/belief_trajectory_rollout/star/run3c_prediction.md`
- Source digest: none — the planned post-run commit never landed before the family went dormant (2026-05-07). Run-3 proper died three times without writing an adapter (see Training §Run-3; the policy response is [[resumable-checkpointing]]); the surviving run-3b/3c artifacts live only in the gitignored `scratch/` paths above.

## Prediction vs reality (run-3c)

The pre-launch prediction at `scratch/belief_trajectory_rollout/star/run3c_prediction.md` is itself a learning artifact — the comparison checks whether the project's intuitions about preserve-thoughts at scale matched what the M5 Max actually produced.

| Axis | Predicted | Observed (n=560) | Verdict |
|---|---|---|---|
| Iter-1 val loss | 3.0–3.5 (vs run-3b ~2.475) | 2.319 (slightly *lower*) | wrong direction; thought-token entropy turned out to be lower per-token than tool-call-token entropy |
| Best val loss | 0.5–0.9 range | **0.268** | predicted way too pessimistic; gap was much smaller than expected |
| Wall-clock | 45–60 min vs 32 min | **45 min** | ✓ |
| Peak memory | should fit under 22 GB ceiling at max-seq 2048 | held at 22.3 GB; no OOM | ✓ |
| Thought-block presence | >50% of decisions | **95.9%** | predicted way too pessimistic; coverage was much higher |
| Bot-match | 50–65%, "could be lower than 60%" | **66.6%** | above top of range — preserve-thoughts didn't cost match rate, slightly improved it |
| Legal rate | ≥98% | 100% | ✓ |
| Failure mode "thought blocks but nonsense" | watched | not flagged at n=560; thought blocks track the prompt and are on-topic | not triggered |
| Failure mode "0% thought blocks again" | would mean preserve-thoughts isn't doing what we think | not triggered — flag did exactly what was advertised | resolved |
| Eval-side: thought-vs-no-thought signal would survive | "thinking decisions ~5-10pp better on bot-match" | survived match-rate split was 1.5pp at n=560 (not 5-10pp as in early sample) | weaker than predicted at full n |
| Eval-side: bot-match would be the right success metric | implied | **wrong**: signed Δ = −1.98 reveals the adapter loses 7.5:1 to the bot on the 187 disagreements; bot-match alone is misleading | flagged for next-round eval upgrades |

**Takeaway:** two predictions held (val-loss shape, thought-block presence flips), one was wrong in a teaching way (per-token entropy of thoughts is lower not higher than tool calls — natural language Gemma already knows beats varied tool-call patterns), and one was a methodological gap (the eval as designed answers "does it think" but not "does it play well" — see What's next §Eval-side gaps). The [[iter5-e1-rank-sweep]] +3.3pp signal at N=26 was the directional read; at N=560 it's a phase change on thought emission, but the play-quality verdict remains open without signed-delta and oracle-regret.

## Links

[[burl]] [[star]] [[burl-2000-harvest]] [[r1-rationalization]] [[max-tokens-2048-floor]] [[batched-harvest-resilience]] [[reasoning-coherence-verification]] [[candlewax]] [[iter5-e1-rank-sweep]] [[preserve-thoughts]] [[iter4-null-preserve-thoughts]]
