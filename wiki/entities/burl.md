---
title: Burl — Tool-using Texas 42 agent
kind: entity
first_seen: 2026-04-18
last_updated: 2026-12-26
status: superseded
---

## What it is

Burl is an agentic tool-using [[texas-42]] player on [[gemma-4-e2b]] — a sibling
project to [[lem]], not a successor. The name is a common Texas name from the 1930s;
it is not an acronym. (burl/OVERVIEW.md @ 8d26e0d)

The line ran hard for ~3 weeks (2026-04-18 → 2026-05-07: harness spikes, primer
ablations, iter-0 through iter-5 STaR, a 2000-decision harvest, a perf sprint, and
three interactive instruments), then went dormant. Zero commits have touched `burl/`
since 2026-05-07 (`465d1af`). [[jud]] superseded the line with a
pure-NN architecture around 2026-06-09.

**Read [[burl-line]] for the full arc in order.** The LEM→Burl pivot is
[[lem-to-burl-handoff]].

## The bet

LEM taught the game in weights (86% comprehension on [[qwen3-1.7b]], 55% bot-match
plateau on open play). Burl inverts the shape:

- The [[engine]] is the authority on rules and visible state. Burl asks it.
- A belief source answers hidden state — [[zeb]] at first (parked at Move 1 after
  [[zeb-calibration-eval]]: hidden-only accuracy ~39%, not the advertised 72%;
  see [[zeb-parked-eq-primitive]]), then the E[Q] N=10 outcome PDF, finally
  [[belief-trajectory]] ([[gus]]'s belief head).
- Burl's job is **reasoning with what the tools return** and **committing a play**.

> "Small models are much better at asking the right questions and synthesizing tool
> responses than at memorizing many facts." (burl/OVERVIEW.md @ 8d26e0d)

The full tool surface, doctrine, and LEM contrast live on [[tool-orchestration]].
Two invariants: tools answer "what IS the state?", never "what SHOULD you do?"
(evaluative tools are forbidden so distillation can't short-circuit), and legality
is by construction via the engine retry loop, not a trained behavior. Eval targets:
legal rate, retry count, bot-match — later upgraded to oracle regret
([[regret-eval]]).

## Headline findings

- **Speak the model's grain.** In its native `<|tool_call>` format base Gemma used the
  whole tool menu and stopped inventing tools, where on XML it only asked what was legal
  ([[burl-move4-native-spike]], [[native-tool-use-format]]).
- **The primer trade.** Rules primer buys 42 vocabulary but suppresses distribution
  tools and bakes its pathology into adapters ([[burl-phase1-primer]],
  [[burl-iter0-eval]], [[primer-tradeoff]]); dropping it collapses commit
  discipline ([[burl-iter1-mixed]], [[commit-discipline]]).
- **Rules-as-tools won the prompt-shape matrix.** [[iter3-rules-adapter]] finished every
  decision and asked for more rules after SFT, not fewer ([[iter3-comparison]],
  [[rules-as-tools]]). Its 9 of 10 bot-match was graded blind and never re-measured.
- **The blind loop.** Google changed Gemma 4's chat template nine days before the native
  loop was written, and the new one drops a tool reply that hangs on no structured call.
  Gemma's native runs of 19 April, Move 4 through iter-5, could not read one answer, and in
  61% of the decisions where the model wrote prose afterwards it said so
  ([[gemma-tool-response-shape]]). Move 3, [[haiku-4-5]] and Opus could read theirs. Blind,
  base Gemma picked the better of two plays 49% [43, 54] of the time. The first sighted runs
  are on [[chat-template-fix-validation]].
- **Nobody asks the counterfactual.** Claude never called `conditional_outcome` in 95
  decisions, every reply readable ([[conditional-outcome-structural-nonuse]]).
- **Preserve-thoughts is a phase change, not a knob.** Without `--preserve-thoughts`
  a Burl LoRA trains reasoning *out* of the model (0% thought emission); with it,
  95.9%, against base's 98.4%. The adapter that thinks plays no measurably better than base: −0.13
  [−0.62, +0.34] regret on 560 paired decisions ([[burl-star-run3]],
  [[preserve-thoughts]], [[sft-max-seq-length]]).
- **Filter-only STaR never left base's play quality** at this scale, in the first
  round or the second (harvest → SFT → re-harvest → SFT); changing the loss target was
  recommended and never ran ([[burl-harvest-2]]).
- **The verifier wall.** The candlewax spike took unchecked reasoning, not the plumbing, to
  be the bottleneck for LLM-as-reasoner, and pivoted the project off that path
  ([[candlewax-spike]], [[reasoning-coherence-verification]], [[candlewax]]). Whether
  clearer tool answers help was never tested: that run was blind
  ([[iter5-e2-candlewax-null]]).
- **The lock-in family.** A play adapter cannot be talked out of `commit_play`
  ([[play-adapter-lock-in]]); reflection prompts get re-routed into the tool ritual
  ([[burl-reflection-deafness]]); Burl's own tool requests are nonetheless accurate
  diagnoses ([[burl-tool-wishlist]]).

## Adapters

Lineage page: [[burl-adapter-line]] (the chain's full story + comparative table). The first
four scores are blind runs on ten decisions with two legal plays each, where a coin gets 5.

| Adapter | Result | Page |
|---|---|---|
| [[burl-iter0-adapter]] | 60% — learned Layer-1's pathology | [[burl-iter0-eval]] |
| [[burl-iter1-adapter]] | 80% on 5 completions, 5/10 exhausted | [[burl-iter1-mixed]] |
| [[iter3-rules-adapter]] | 90% — the best of some sixteen variants, never re-run | [[iter3-comparison]] |
| e1-rank16 | 70% — first real preserve-thoughts adapter | [[iter5-e1-rank-sweep]] |
| run-3b / run-3c / run-4 | preserve-thoughts A/B; no measurable gain in play over base; adapters, corpora, evals and the six harvests on the Hub since 2026-10-14 ([texas-42-mk5-research-2026-04-07](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07) `belief_trajectory_rollout/`) | [[burl-star-run3]], [[burl-harvest-2]] |

## Instruments and infrastructure

| Thing | What it is |
|---|---|
| [[wax-museum]] | Hard-gated HATEOAS harness; Phase A guards; hosted the harvests |
| [[burl-2000-harvest]] / [[burl-harvest-2]] | The 2000-decision corpora (strict pool, bucket taxonomy) |
| [[burl-chat]] | Talk-to-Burl workbench ([[burl-chat-spike]], [[improvised-tools]]) |
| [[burl-lab]] | Event-sourced experimentation platform; never reached parity |
| [[burl-microscope]] | One-case, one-recipe prompt/tool workbench |
| [[burl-selfplay-arena]] | 4-Claude full-game orchestrator ([[opus-vs-haiku-arena]]) |
| [[haiku-4-5]] | Reference-trace generator (72.4% ceiling, 7 tools/decision) |
| [[batch-throughput-bench]] | MLX batching ceiling (1334 tok/s at batch=128) |
| [[perf-on-the-table]] | Perf-sprint rollup: levers, retraction, Q4 quant win |

Sampler caveat: [[world-sampler-mrv-audit]] (2026-07-11) falsified
`WorldSamplerMRV`'s validity guarantee (invalid worlds at probability 1/3 on the
audit fixture) and shipped a uniform replacement; every historical Burl eval number
predates the repair.

## Frontier status

Dormant. The open questions the line never answered — tool-less transfer,
`conditional_outcome` leakage, belief capacity, the 90% re-run — are enumerated in
[[burl-line]] §12, along with where the value went: the Zeb-negative reconfirmed by
[[w42-jud-v1|jud v1]], the [[candlewax]] consumption question feeding [[jud]],
the [[preserve-thoughts]] recipe lessons joining the [[star]] canon,
and an ideated [[book-strategy-player]] Model A revival slot.
