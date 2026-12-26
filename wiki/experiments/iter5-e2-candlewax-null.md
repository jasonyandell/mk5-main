---
title: "iter-5 E2: the Candlewax Fields Were Never Seen"
kind: experiment
first_seen: 2026-04-19
last_updated: 2026-12-26
status: complete
---

## Summary

[[candlewax]] fields (`distribution_shape`, `modes`, `gap_between_modes`, `suggested_counterfactuals`) were added to what
`eq_outcome_distribution` returns, to invite the model to call `conditional_outcome`. In the live runs it never did, and those
runs cannot say why: the fields sit in the tool's reply, and the loop dropped every reply ([[gemma-tool-response-shape]]). The one time
base Gemma was handed such a reply directly, it called `conditional_outcome` at once and quoted the suggestion word for word.

([burl/experiments/iter5_e2_candlewax_eval_writeup.md @ ceca203](../sources/ceca203.md))

## Runs

| Base Gemma | decisions | `eq_outcome_distribution` calls | `conditional_outcome` calls | could it read the fields? |
|---|---|---|---|---|
| one reply put in the prompt by hand | 1 | given | 1 | yes |
| live, rules tools on | 10 | 0 | 0 | nothing to read |
| live, trimmed primer | 10 | 1 | 0 | no |
| the E3 corpus rollouts, rules tools on | 291 | 98, of which 74 not unimodal | 0 | no |

The hand-made case is a single case, known from the write-up; its trace was not kept. Without a model, the fields filled in on 8 of 10
plays. ([The live traces](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07/tree/main/burl-native-loop))

## What it does not show

April read the zeros as policy: the model would rather try another play than probe one. The evidence was three places in the E3 traces
where it names `conditional_outcome` and moves on. Two of them repeat the harness's own nudge, which mentions the tool. The third says:
"Since I don't see the output, I'll proceed based on the assumption that I need to pick one."

So the run is no evidence that legible fields fail, and none that [[reasoning-coherence-verification]] is the bottleneck. A live run in
which the model can read the fields was never made.

## Related pages

[[candlewax]] · [[reasoning-coherence-verification]] · [[candlewax-spike]] · [[burl]] · [[conditional-outcome-structural-nonuse]] · [[ceca203]] · [[1efb9c5]]
