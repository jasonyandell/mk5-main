---
title: "iter-3: Three-Mode Enable_Primer Comparison"
kind: experiment
first_seen: 2026-04-19
last_updated: 2026-12-26
status: complete
---

## Summary

Three STaR adapters trained with the same corpus infrastructure but different prompt shapes via the three-mode `enable_primer` flag matrix. iter-3-rules (rules-as-tools, primer off) scored best: 9 of 10 bot-match, 0 retry-exhausted, 100% first-legal.

All three were trained on and graded in runs where the model could not read its tools' answers ([[gemma-tool-response-shape]]), on ten decisions with two legal plays each, where a coin scores 50%. The solid difference between them is commit discipline; the bot-match gaps are within luck.

([SPIKE_REPORT.md @ dbadb5f](../sources/dbadb5f.md))

## Variants

| Variant | Prompt shape | Adapter |
|---|---|---|
| iter-2 | trimmed primer + 42-framing | [[burl-iter1-adapter]] successor |
| iter-3-v2 | no primer, 42-framing only (spike v2 shape) | separate adapter, 18-row corpus (no wiki page) |
| iter-3-rules | rules-as-tools preamble + 42-framing | [[iter3-rules-adapter]] (winner) |

## Key results

**iter-3-v2 (no primer):** 32% retry-exhausted. The "primer-load-bearing" finding from [[burl-iter1-mixed]] confirmed at scale — dropping the primer without a replacement structural scaffold causes commit discipline to collapse, even after SFT.

**iter-3-rules (rules-as-tools):** 9 of 10 bot-match, 0 retry-exhausted, 100% first-legal. **Winner.** `trick_winner_if` usage went UP after SFT: the adapter learned to ask for rule answers. It could not read them, so the [[burl]] premise that tools replace memorization was not tested.

## Significance

iter-3-rules finishes every decision, where iter-1 lost half and iter-3-v2 a third, and calls more tools after SFT, not fewer. See [[primer-tradeoff]] — the resolution is to replace the primer entirely with engine-authoritative tools rather than trimming or keeping it.

## Related pages

[[iter3-rules-adapter]] · [[rules-as-tools]] · [[burl]] · [[primer-tradeoff]] · [[commit-discipline]] · [[burl-iter1-mixed]] · [[dbadb5f]]
