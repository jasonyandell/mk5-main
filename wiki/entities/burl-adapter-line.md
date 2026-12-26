---
title: Burl Adapter Line
kind: entity
first_seen: 2026-07-13
last_updated: 2026-12-26
status: complete
---

## What it was

The succession of LoRA adapters for [[burl]]'s tool-using play task: teach
[[gemma-4-e2b]] to reason about a Texas 42 decision through tool calls and commit a
play. Three shipped iterations, all on 2026-04-19, all SFT on STaR corpora over the same
base model; the adapters that came after are listed below. Each adapter below is a receipt page with full provenance and eval detail.

## The chain

[[burl-iter0-adapter]] → [[burl-iter1-adapter]] → [[iter3-rules-adapter]].

Numbering note: iter-2 shipped no page of its own; its training recipe (rank 16,
3 epochs, LR 1e-4) is recorded on [[iter3-rules-adapter]], which reused it.

All evals below are the same 10-decision held-out set, two legal plays each, so a coin gets
50%; the untrained spike v2 baseline (no framing, no primer) matched the bot on 8 of 9. Every
run here was blind: the model could not read its tools' answers ([[gemma-tool-response-shape]]).

| Adapter | Base | Corpus | Headline eval | What it fixed / broke |
|---|---|---|---|---|
| [[burl-iter0-adapter]] | [[gemma-4-e2b]] | 50 entries (27 K1 wins + 23 hinted rationalizations), full primer | 60% bot-match, mean E[Q] Δ −3.33, 100% legal | Proved the training pipeline (clean descent, tool-call format intact); regressed judgment — baked in Layer 1's eq-shy pathology |
| [[burl-iter1-adapter]] | [[gemma-4-e2b]] | 30 entries, trimmed ~500-word primer | 80% bot-match / Δ −0.76 on the 5 completed; 5/10 retry-exhausted | Deeper reasoning; broke commit discipline (trim removed a load-bearing scaffold) |
| [[iter3-rules-adapter]] | [[gemma-4-e2b]] | Corpus harvested with `enable_rules_tools=True`, primer off | 90% bot-match, 0 retry-exhausted, 100% first-legal | Finished every decision; `trick_winner_if` usage increased after SFT ([[rules-as-tools]]) |

## Supersession story

- **iter-0 → iter-1**: the diagnosis was corpus shape, not training mechanics — iter-0
  learned "Layer-1 Gemma" including its failure to call distribution tools. iter-1
  re-harvested on a trimmed primer ([[primer-tradeoff]]), which traded commit discipline
  for reasoning depth.
- **iter-1 → iter-3-rules**: rules content moved from prompt text to callable tools
  ([[rules-as-tools]]). Best result on the line: zero retry-exhaustion, 100% first-legal,
  9 of 10 bot-match.

## How the line ended

Later adapters changed the recipe, not the task: iter-4 came back byte-identical
([[iter4-null-preserve-thoughts]]), iter-5 swept the rank ([[iter5-e1-rank-sweep]]), and runs
3b, 3c and 4 trained on sighted harvests and were graded by regret ([[burl-star-run3]],
[[burl-harvest-2]]). [[burl]] has been dormant since 2026-05-07 (`465d1af`), and iter-3-rules
was never re-run with visible replies. As of jud v1, the project's play mechanism consumes no LoRA
adapter at all ([[jud]] runs "zero adapter"). Like the [[stage-0-adapter-line]],
this line ended because the mechanism it fed was abandoned, not because a successor beat
it.

## Receipts

[[burl-iter0-adapter]] · [[burl-iter1-adapter]] · [[iter3-rules-adapter]]
