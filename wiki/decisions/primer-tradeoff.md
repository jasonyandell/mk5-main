---
title: "Primer Trade-off: Vocabulary vs Tool-Use Breadth"
kind: decision
first_seen: 2026-04-19
last_updated: 2026-12-26
status: superseded
---

## The trade-off

Prepending the LEM rules primer + a 42-aware framing block to Burl's prompts:

**Buys:** 42-specific vocabulary in traces. Partner, team, offense/defense, count, bid — 5–11 mentions per trace, up from 0 at spike v2. This vocabulary is critical for [[star]]: the training corpus must contain domain terms for the adapter to internalize them.

**Costs:** `eq_outcome_distribution` usage collapses (15 → 2 on 10 decisions), prompt size grows 4× (16s → 55–65s warm decision time). Bot-match went from 8 of 9 to 7 of 10, which is within luck.

## Why the trade is forced

Without 42 vocabulary in traces, STaR's kept corpus won't teach the adapter to reason in domain terms. The adapter would learn tool-call syntax without semantics — a format win with no content.

## Iter-0 result weakens the trade

The iter-0 adapter trained on the primer-heavy corpus reproduced Layer 1 Gemma's eq-shy pathology rather than internalizing the vocabulary AND recovering spike-v2-level tool-use breadth. The corpus shape mirrored the base's pathology — the adapter learned "Layer-1 Gemma." See [[burl-iter0-eval]].

This weakens (but does not invalidate) the trade. The vocabulary was in the corpus; the question is whether iter-0 training was sufficient to both internalize vocabulary AND recover distribution-tool usage.

## Direction at this frontier

Trim or remove the primer for iter-1; keep the 42-aware framing block (provides vocabulary at tiny cost without the 4× prompt size penalty). Re-harvest STaR corpus on the lighter prompt, retrain, eval.

**Resolved**: iter-1 trimmed the primer and kept the 42-aware framing block (see
[[burl-iter1-adapter]]); outcome documented, not further revisited before the project
moved to [[candlewax]]/[[jud]]. [[rules-as-tools]] later replaced the primer
question entirely by making rules content callable instead of textual.

## Generalizable principle

When a pretext modifier buys one thing and costs another, the kept corpus shape matters more than the raw rollout metric. Phase 2's 54% K1 with `eq_outcome_distribution` at 8/50 is a lower-signal corpus than spike v2's distribution implied. The shape of what the model does in training — not just whether it passes K1 — determines what the adapter learns.

## Related pages

[[burl]] · [[burl-iter0-adapter]] · [[star]] · [[burl-phase1-primer]] · [[burl-phase2-starcorpus]] · [[burl-iter0-eval]] · [[tool-orchestration]] · [[b8116b5]] · [[789e14d]]
