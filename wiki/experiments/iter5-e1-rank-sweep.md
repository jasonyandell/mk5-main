---
title: "iter-5 E1: LoRA Rank Sweep with Truncation Fixed"
kind: experiment
first_seen: 2026-04-19
last_updated: 2026-12-26
status: complete
---

## Summary

First real [[preserve-thoughts]] adapter trained with `max_seq_length=4096` (truncation fixed per [[sft-max-seq-length]]). Sweeps LoRA rank 16/64/128 on a 26-row corpus. Rank 64 and 128 break the model on a corpus this small. Rank 16 does not, and is not shown to improve it: 7 of 10 against the base's 6 of 9, graded blind ([[gemma-tool-response-shape]]) on decisions with two legal plays each, where a coin scores 50%.

([burl/experiments/iter5_e1_capacity_eval_writeup.md @ ceca203](../sources/ceca203.md))

## Setup

- **Corpus:** 26-row `preserve_thoughts` corpus, `max_seq_length=4096`
- **Recipe:** 3 epochs, matched across all ranks, [[mlx-lm]] on M5 Max
- **Eval:** same 10-decision held-out set (rank-16 completed 10/10; base and rank-64 completed 9/10; rank-128 completed 0/10)

## Results

| Variant | Bot-match | Eq-delta | Notes |
|---|---|---|---|
| Base Gemma | 66.7% (6 of 9) | −3.15 | Zero-shot baseline |
| rank-16 | 70.0% (7 of 10) | −2.83 | First real preserve_thoughts adapter |
| rank-64 | 55.6% (5 of 9) | −5.59 | 50% empty-tool-rollout |
| rank-128 | 0.0% | — | 10/10 retry-exhausted; 16K rambling chars/decision |

## Interpretation

Higher rank over-fits and loses tool discipline on 26 rows: collapse above rank 16, not smooth degradation. MLX-LM lacks gradient clipping; the LR × rank × small-corpus interaction drives the instability. Verified: 147 rows at rank-64 still diverges at LR peak.

The step from 6 of 9 to 7 of 10 is no evidence either way. The first real evidence that preserved thoughts reach behavior is [[burl-star-run3]]. The corpus itself was made blind: in 14 of the 25 examples that print a tool's reply, the model then says it has none. The next lever was a larger corpus at rank 16, not more rank.

## Reframes

Retroactively reframes the iter-4 [[iter4-null-preserve-thoughts]] result: with `max_seq_length=1024`, both stripped and preserved rows were identical at token 1024. The fix was data-reaching-loss, not LoRA capacity.

Note: the E1 writeup and the ceca203 commit message say the old truncation ceiling was `max_seq_length=2048`; [[sft-max-seq-length]] and the iter-4 pages say TRL's default 1024. This page follows the 1024 account — one of the two source docs is wrong.

## Related pages

[[burl]] · [[preserve-thoughts]] · [[sft-max-seq-length]] · [[iter3-rules-adapter]] · [[mlx-lm]] · [[lora-unsloth]] · [[iter4-null-preserve-thoughts]] · [[ceca203]]
