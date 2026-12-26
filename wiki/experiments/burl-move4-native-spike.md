---
title: Burl Move 4 R3 Spike — Native Tool-Use
kind: experiment
first_seen: 2026-04-19
last_updated: 2026-12-26
status: complete
---

## Summary

Exploratory spike migrating Burl from XML to Gemma 4's native `<|tool_call>` tool-use format on the same 10 held-out decisions as [[burl-move3-base]]. The model used the whole tool menu and stopped inventing a `play` tool. It could not read a single answer: the loop dropped every tool reply ([[gemma-tool-response-shape]]). It matched the bot on 8 of the 9 decisions it finished, against 6 of 10 on XML, where replies were visible. Luck alone gives a gap that size 18% of the time.

([burl/eval/run_move4_spike.py @ 3781dce](../sources/3781dce.md))

## Setup

- **Model:** base [[gemma-4-e2b]], zero fine-tuning
- **Format:** Gemma 4 native `<|tool_call>` via `tools=[...]` in chat template (`burl/harness/agent_runner_native.py`)
- **Two variants:** v1 (no `commit_play` tool — commit expressed as XML, causing exhaustion); v2 (`commit_play(domino_id)` added as native tool)
- **Eval set:** same 10 decisions as Move 3
- **Cost:** $0.16 total spike

## Results

| | Move 3 XML | spike v1 native | spike v2 +commit_play |
|---|---|---|---|
| n_completed | 10/10 | 6/10 | 9/10 |
| legal_rate | 100% | 100%* | 100% |
| first_legal_rate | 100% | 60% | 90% |
| bot_match_rate | 60% (6 of 10) | 66.7%* (4 of 6) | 88.9% (8 of 9) |
| p_eq_geq_bot (K1) | 70% | 66.7%* | 88.9% |
| mean_eq_delta | −4.65 | −4.05 | −1.92 |
| eq_outcome_distr | 0 | 10 | **15** |
| trump_declared | 0 | 0 | **9** |
| hallucinated tools | play:8 | 0 | 0 |

*= "among completed"; v1 had 40% exhaustion so not directly comparable. Each decision has two legal plays, so a coin matches the bot on 5 of 10.

## Two blockers diagnosed and fixed

**Blocker 1 — XML commit off trained path:** Gemma expressed commits via `<|tool_call>` envelopes when the harness expected `<commit>INT</commit>` XML. v1 exhausted retries on 4/10 decisions because it couldn't complete the commit path. Fix: added `commit_play(domino_id)` as a native tool — letting Gemma use its own grammar.

**Blocker 2 — Retry budget insufficient for native format:** `max_retries=3` allows 4 total iterations. XML could pack multiple `<tool>` tags per completion. Native format emits exactly one `<|tool_call>` per turn. Move 4 production default: 7.

## Significance

The format decides which tools the model calls: 15 outcome distributions and 9 trump checks in its own grammar, where on XML it asked only whether a play was legal. See [[native-tool-use-format]]. Whether it plays better for asking is not shown, since it never saw an answer.

The spike's report has the symptom. The tool returned mean −5.4 and +10.3, both with p_make 1.0; the model wrote "mean: 0.123, p_make: 0.450" and "mean: 0.088, p_make: 0.380". The report put that down to "a base-model reading-comprehension bug" for training to fix (`SPIKE_REPORT.md` @ 3781dce).

The OVERVIEW principle added at this commit: *"Go with the model's grain; catch it doing right... STaR trains the model's own best behavior back into itself — their words, their corrections, their self-checks."*

## Known limits at this frontier

- Gemma's reasoning is still "generic card game" — never mentions partner seat, counts, offense/defense, target score. Richer prompt framing (layer 1) and STaR rationalizations naming 42 concepts (layer 2) are the fixes.
- 1/10 decision chained 8 tool calls without committing — policy issue, expected to shorten under STaR SFT.

## Related pages

[[burl]] · [[gemma-4-e2b]] · [[tool-orchestration]] · [[k1-grading]] · [[native-tool-use-format]] · [[burl-move3-base]] · [[3781dce]]
