---
title: conditional_outcome is never called
kind: topic
first_seen: 2026-04-19
last_updated: 2026-12-26
status: complete
---

## Finding

`conditional_outcome` was on the menu for 145 decisions on 19 April 2026 and was never called.

| who | could it read its tools' answers? | decisions | calls |
|---|---|---|---|
| Haiku 4.5: smoke, reference run, full game | yes | 3 + 30 + 28 | 0 |
| Opus 4.7: partial run (3 of the 6 broke off), full game | yes | 6 + 28 | 0 |
| Gemma adapters iter-1, iter-2, iter-3-v2, iter-3-rules, iter-4 | no ([[gemma-tool-response-shape]]) | 10 each | 0 |

For Claude that is 0 of 95: a model that reached for the tool in more than 3% of such decisions would very likely have
shown it once. Haiku skipped it even where the two plays were 17 to 25 points apart. The Gemma adapters played blind, so
their zeros say little about a model that can read the distribution the tool is meant to follow up. (Tally: 35c75ff,
39aafaf, dbadb5f, `SPIKE_REPORT.md` @ dbadb5f.)

## What conditional_outcome does

`conditional_outcome(play, assume)` is a composed tool: (1) ask Zeb for `P(assume | visible)`, then (2) ask the E[Q]
framework for the outcome conditional on `assume`, return the slice. It is the only tool in Burl's surface that combines
belief and outcome simulation, the counterfactual reasoning primitive the architecture was designed around
(burl/OVERVIEW.md @ 8d26e0d).

## Why nobody calls it

April's reading was that the tool asks the model to invent the question (`{"player": 0, "holds": 17}`), and that models
do not. `what_would_change_my_mind(play)`, which only needs a play, was called 20 times in the next 40 decisions by base
Gemma, with both tools on its menu. And the one time Gemma was handed an answer that spells out the two modes and suggests the
question, it called `conditional_outcome` at once. The live test of that idea went through the blind loop and tested
nothing ([[iter5-e2-candlewax-null]]).

## Never tried

A Gemma that can read its answers, with this tool on its menu. The [[wax-museum]] offers `explore_game` and its probes
instead, and the line moved on to [[jud]].

## Links

[[burl]] [[zeb]] [[zeb-parked-eq-primitive]] [[tool-orchestration]] [[burl-selfplay-arena]] [[expected-q-value]]
