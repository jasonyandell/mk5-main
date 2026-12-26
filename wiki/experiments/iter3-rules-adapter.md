---
title: Burl iter-3-rules Adapter (winner)
kind: experiment
first_seen: 2026-04-19
last_updated: 2026-12-26
status: retired
---

Receipt in the [[burl-adapter-line]] — its terminal adapter.

## What it is

The iter-3-rules adapter is the best-scoring [[burl]] adapter: 9 of 10 bot-match, 0
retry-exhausted, 100% first-legal on the 10-decision held-out set. Each of those decisions has two
legal plays, so a coin gets 9 or more 1% of the time. This was the best of some sixteen variants graded
on the same ten, and among sixteen coins one gets there 16% of the time. It is trained on a
corpus harvested with `enable_rules_tools=True` and `enable_primer=off`, meaning rules
content is available only as callable tools, not as a text block in the prompt. See
[[rules-as-tools]]. (commit message @ dbadb5f)

## Training configuration

- **Base**: [[gemma-4-e2b]] (`google/gemma-4-E2B-it`)
- **Prompt shape**: `enable_rules_tools=True`, `enable_primer=off` — ~645-byte rules-as-tools
  preamble + 42-aware framing block; no text primer
- **Recipe**: same as iter-2 (rank 16, 3 epochs, LR 1e-4, bf16, sdpa, B200)
- **Predecessor**: [[burl-iter1-adapter]]

## Eval results (10-decision held-out)

| Metric | Spike v2 | iter-0 | iter-1 | **iter-3-rules** |
|---|---|---|---|---|
| Bot-match | 88.9% (8 of 9) | 60% | 80%\* | 90% |
| Retry-exhausted | 1/10 | 0 | 5/10 | **0** |
| First-legal rate | 90% | 100% | 50% | **100%** |
| Mean E[Q] delta | −1.92 | −3.33 | −0.76\* | — |

\* iter-1 measured on completed 5 only.

See [[iter3-comparison]]. (commit message @ dbadb5f)

## What the training changed: it asks more

After SFT on the rules-tools corpus, `trick_winner_if` usage rose relative to the rollout base
(commit message @ dbadb5f). The adapter learned to ask. It could not read what came back, in training
or in the eval, so the [[rules-as-tools]] idea that callable tools replace memorized rules was not tested.

## Why the chain stops here

Nothing scored higher on these ten decisions. iter-4 came back byte-identical
([[iter4-null-preserve-thoughts]]), iter-5 scored 7 of 10 ([[iter5-e1-rank-sweep]]), and the later
preserve-thoughts adapters were graded by regret on other decisions ([[burl-star-run3]]). How the line
ended is on [[burl-adapter-line]].

## Blind, and never re-run

The native loop dropped every tool reply ([[gemma-tool-response-shape]]), in the rollouts that made this
adapter's corpus and in its eval. No run of it with visible replies exists, so whether it can use an
answer is open.
