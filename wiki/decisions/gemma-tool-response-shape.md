---
title: "Gemma Tool Replies: structured tool_calls, or the template drops them"
kind: decision
first_seen: 2026-04-20
last_updated: 2026-12-26
status: complete
---

## Decision

A turn goes back to [[gemma-4-e2b]] as an assistant message with structured `tool_calls`, followed by one
`role="tool"` message per reply with the matching `tool_call_id`. The raw `<|tool_call>` text followed by loose
`role="tool"` messages is never sent. `turn_messages` in `burl/harness/tool_loop_native.py` builds the shape for both
rollout loops. The [[wax-museum]], [[burl-lab]] and [[burl-microscope]] hang the replies on the assistant message as
`tool_responses=[{name, response}]`, which Gemma's template prints too. Qwen takes the structured shape as it is.

After any change of model, template or harness, find a tool's reply in the **rendered prompt**, not in the messages.
`burl/harness/test_tool_loop_native.py` does.

## Why

The chat template changed under us. As released on 2 April 2026, Gemma 4's template printed every message, tool
replies included. Google's update of 10 April (`b446025c61`, "prefix-preserving tool calls + dialog compliance") skips
`role="tool"` in its main loop and prints a reply only while it handles an assistant message that has `tool_calls`.
Burl's native loop, written nine days later, kept the model's raw text in `content` and set no `tool_calls`. Every
reply was dropped without a word, and so was the engine's "that play is illegal" ([[54f7776]] found it).

| template of `google/gemma-4-E2B-it` | XML loop (Move 3) | native loop, April | native loop with `tool_calls` |
|---|---|---|---|
| 2 April 2026, the release | reply shown | reply shown | reply shown |
| 10 April, 28 April, 3 November 2026 | reply shown | **dropped** | reply shown |

## Who was blind

| runs | how a reply went back | could the model read it? |
|---|---|---|
| Move 3, base Gemma, XML loop ([[burl-move3-base]]) | text in the user message | yes |
| Haiku 4.5 and Opus 4.7 ([[haiku-4-5]], [[opus-vs-haiku-arena]]) | Claude Agent SDK tool results | yes |
| Gemma, native loop: Move 4 to iter-5 (19 April), and the wax museum up to 21:20 on 20 April | loose `role="tool"` | **no** |
| Gemma, everything later: the wax museum, the harvests, the STaR runs | `tool_responses` | yes |

The blind model said so itself. In the 19 April runs that survive, a tool had answered and the model then wrote prose in
254 decisions; in 154 of them (61%) it says that it has no answer: "Since I cannot see the output of the previous
calls…", "Please provide the output of the `trick_winner_if` calls." In the harvests of 24 and 25 April, after the fix,
that is 18 of 2,473 decisions. It also never used an answer: of 124 replies with numbers nobody could guess, one was
followed by a number from the reply, against 220 of 2,020 after the fix. Where it wrote out what a tool "returned", it
had made it up: the tool said mean −10.3, the model wrote 15.1. Move 4's report of 19 April shows one such case and calls
it "not a protocol bug".

Data and scripts: [`burl-native-loop/`](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07/tree/main/burl-native-loop)
(`read_the_replies.py`, `render_the_loops.py`).

## What it means for the results of 19 and 20 April

- **Blind, base Gemma played like a coin.** Over 333 two-way decisions it picked the better play 49% [43, 54] of the time
  and gave up 4.8 points a decision; a uniform pick gives up 4.6. The held-out set is ten such decisions, so its
  60 to 70% scores are what a coin does.
- **Native 88.9% over XML 60%** ([[burl-move4-native-spike]]) is 8 of 9 against 6 of 10 (one-sided p = 0.18), and the
  native run could not read a single answer. The native format changed which tools were called, not what was learned from them.
- **The three environment-shape comparisons** (JSON, prose, ASCII) and [[iter5-e2-candlewax-null]] compared formats the
  model never saw. They show nothing about format or legibility.
- **The adapters** iter-0 to iter-5 were trained on blind rollouts and graded blind. iter-5's training text prints each
  reply and then, in 61 of the 138 examples that show one, has the model say it has none. [[iter3-rules-adapter]]'s 90%
  was never re-run.
- **[[conditional-outcome-structural-nonuse]] stands for Claude**: its Haiku and Opus decisions were sighted.

[[chat-template-fix-validation]] has the first sighted runs.

## Related pages

[[burl]] · [[gemma-4-e2b]] · [[tool-orchestration]] · [[sft-max-seq-length]] · [[sft-completion-only-loss]] · [[conditional-outcome-structural-nonuse]] · [[wax-museum]] · [[chat-template-fix-validation]] · [[54f7776]]
