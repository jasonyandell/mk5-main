---
title: Burl Move 3 — Base Gemma 4 E2B Baseline
kind: experiment
first_seen: 2026-04-19
last_updated: 2026-12-26
status: complete
---

## Summary

Base [[gemma-4-e2b]] (no fine-tuning) on Burl's XML tool-call harness, evaluated on 10 held-out trick-6 decisions. It played legally every time with no training, and called only `is_legal`: tool-use breadth, the point of Burl, does not appear on XML. It matched the bot on 6 of 10. Each decision has two legal plays, so a coin matches 5, and the score says nothing yet about how well it plays.

Its tools' replies were visible: the XML loop sends them as text in the user message, which Gemma's template prints ([[gemma-tool-response-shape]]).

([burl/eval/run_move3.py @ 4b3ba3d](../sources/4b3ba3d.md))

## Setup

- **Model:** base [[gemma-4-e2b]], zero fine-tuning
- **Harness:** XML tool-call format (`<tool>`, `<commit>`) via `burl/harness/agent_runner.py`
- **Eval set:** 10 of the 50 held-out decisions from `burl/eval/decision_dataset.py` — balanced across 10 declarations, trick-6, `|legal|>=2`, `eq_gap>=1.0`, seeds ≥900000
- **Infra:** [[modal]] L4, `burl/modal/gemma_serve.py` with `threading.Lock` around vLLM V1's sync `generate()` (ZMQ race under Modal's threaded dispatch)
- **Cost:** $0.09

## Results

| Metric | Value |
|---|---|
| Legal rate | 100% |
| Bot-match rate | 60% |
| K1 (P(E[Q] >= bot)) | 70% |
| Illegal plays | 0 |
| Retries | 0 |

## Tool-use pattern

Only `is_legal` called. Never reaches for `eq_outcome_distribution`, `conditional_outcome`, `unseen`, `void_audit`, or `trump_declared` — the distribution tools that are Burl's whole point.

Fake `play` tool hallucinated in 80% of trials. Harmless (commit still lands via actual XML commit path), but signals the harness format is not Gemma's trained grammar.

## Infrastructure notes

- Cold start: 107s; warm: 48–56s; throughput: 9–11 tok/s
- `enable_thinking` is a no-op on Gemma 4's Jinja template — `max_tokens` budget is what actually controls thinking-channel consumption
- `RetryExhausted` raises loudly (carries `.trace`) rather than silently falling back — preserves diagnostic signal

## Significance

The harness works end to end. The tool-use BREADTH that is Burl's whole point — querying `eq_outcome_distribution`, incorporating beliefs about hidden state — does not emerge on XML format. This motivates [[burl-move4-native-spike]], where the model's own format brings it out.

## Related pages

[[burl]] · [[gemma-4-e2b]] · [[tool-orchestration]] · [[k1-grading]] · [[modal]] · [[native-tool-use-format]] · [[burl-move4-native-spike]] · [[4b3ba3d]]
