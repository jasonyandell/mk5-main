---
title: Preserve Thoughts at SFT
kind: topic
first_seen: 2026-04-19
last_updated: 2026-12-26
status: complete
---

## Overview

Preserve-thoughts is an SFT training variant for [[burl]] that bypasses `apply_chat_template`'s `strip_thinking()` filter so assistant-turn `<|channel>thought...<channel|>` regions reach the loss computation. The default (`preserve_thoughts=False`) strips thought blocks before tokenization, meaning Gemma's winning reasoning chains never produce a gradient (20f4fa2).

## Reframe (edf86e9)

The iter-4-thoughts byte-identical A/B result (see "Result: null" below) was very likely a **truncation artifact**, not LoRA capacity saturation. TRL's `SFTConfig` defaults to `max_seq_length=1024` when the parameter is unset. The preserve-thoughts corpus has median 2,054 tokens and max 4,210 tokens per row — exactly the thought-bearing rows the recipe is meant to train on were being silently truncated to 1,024 tokens. Both paths had the same latent default: the Modal recipe (`star.py`) and the local MLX recipe (`star_mlx.py`) (edf86e9).

Fix: explicit `max_seq_length=4096` in `SFTConfig`. Local path was fixed first in 6fea6ab; Modal path fixed in edf86e9.

**Consequence:** no Burl adapter trained before iter-5 was trained on complete thought-to-tool-call traces. The thought tokens were present in the `formatting_func` output but were being clipped before they reached the loss (edf86e9).

This is a parallel to LEM's [[sft-completion-only-loss]] finding: TRL defaults silently trap gradient. The pattern — "we think we're training on X, but a default is preventing it" — has now appeared twice in this project (edf86e9).

**Follow-up:** [[burl-star-run3]] (run-3c vs run-3b) is the test with the thoughts in the loss — see "Result: confirmed" below. [[iter4-null-preserve-thoughts]] updated accordingly.

## Implementation

A `formatting_func` path in `burl/train/star_iter0.py` is gated behind `preserve_thoughts: bool = False`. When enabled, assistant-turn content is appended verbatim — thought prose and all — instead of going through `apply_chat_template`. User-turn rendering stays canonical. `GEMMA4_TURN_TERMINATOR` is appended after assistant content to maintain format validity (20f4fa2).

## Empirical scale

On a real iter-3-rules corpus row: `apply_chat_template` path produces 1,714 tokens (thoughts stripped); `formatting_func` path produces 2,246 tokens (thoughts preserved) — +532 thought tokens per row. Across ~130 rows × 3 epochs: ~200K additional thought tokens that should reach the loss once `max_seq_length=4096` is set (20f4fa2, edf86e9).

## Result: null (suspect — see Reframe above)

A/B comparison against the stripped baseline (iter-4-thoughts vs iter-3-rules, identical recipe otherwise) produced **byte-identical adapter weights**. At the time this was interpreted as LoRA capacity saturation. The truncation discovery (edf86e9) makes this result uninformative about whether preserve-thoughts works — the thought tokens never reached the loss in either branch (dbadb5f, edf86e9).

## Result: confirmed (run-3c, 2026-04-25)

[[burl-star-run3]] is the cleanest preserve-thoughts vs no-preserve-thoughts A/B in the project to date — same 1062-row strict-pool corpus from [[burl-2000-harvest]], same rank-8 lr-3e-5 1-epoch recipe, same `--max-seq-length 2048`, same early-stop, same held-out 560 eval. The only delta is the `--preserve-thoughts` flag.

| Metric | Run-3b (OFF) | Run-3c (ON, n=560 final) |
|---|---|---|
| Best val loss | 0.238 | 0.268 (~13% higher) |
| Wall-clock (training) | 32 min | 45 min |
| Eval n | 113 (killed mid-run) | 560 (full) |
| **Thought-block emission at inference** (base: 551 / 560 = 98.4%) | **0 / 113 = 0%** | **537 / 560 = 95.9%** |
| Bot-match | 60.2% | 66.6% |
| Legal | 100% | 100% |
| Mean \|Δ\| | 2.89 | 2.111 |
| Mean signed Δ | not measured | −1.984 |

Within run-3c, the thought-vs-no-thought split tightened from the early-sample to the full-sample read — at n=304 the no-thought subset looked ~8pp worse on bot-match, but at n=560 the gap is ~1.5pp:

| Subset | n | Bot-match | Mean \|Δ\| | Mean signed Δ |
|---|---|---|---|---|
| Thinking | 537 | 66.7% | 2.110 | −1.985 |
| No-thought | 23 | 65.2% | 2.130 | −1.965 |

This is a phase change *on the thought-emission axis*, not a knob — base thinks on nearly every decision, and without `--preserve-thoughts` a Burl LoRA trains that *out* of the model. (The bot-match rows compare different decisions: 113 against 560.) **Default it ON for any [[burl]] STaR or [[r1-rationalization]] run.**

### Play quality: not shown

On the 130 decisions both adapters played, keeping the thoughts takes regret from 3.02 to 2.25: −0.76 [−1.98, +0.31], better on 28 decisions, worse on 23, the same on 79. A coin splits at least that unevenly 58% of the time. The harness made a third of both adapters' moves; on the 63 where both chose for themselves it is −0.39 [−1.65, +0.94].

So the flag decides whether the adapter thinks. Whether thinking makes it play better is open: neither adapter plays measurably better than base ([[burl-star-run3]]). Keep the flag on anyway: without it there is no reasoning to read, or to train on.

## Links

[[burl]] [[burl-star-run3]] [[iter3-rules-adapter]] [[iter5-e1-rank-sweep]] [[iter4-null-preserve-thoughts]] [[sft-completion-only-loss]] [[sft-max-seq-length]] [[regret-eval]] [[commit-discipline-collapse]]
