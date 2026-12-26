---
title: "The First Sighted Gemma Runs"
kind: experiment
first_seen: 2026-04-20
last_updated: 2026-12-26
status: complete
---

## Summary

With its tools' answers in the prompt at last ([[gemma-tool-response-shape]]), base [[gemma-4-e2b]] matched the bot on 5 of 5
held-out trick-6 decisions and quoted the tools' numbers faithfully. Each decision has two legal plays, so a coin goes 5 for 5
3% of the time, and five decisions leave the rate anywhere from 48% to 100%. The run settled that the model can read a reply. It
did not settle how well the model plays.

([burl/wax_museum/ @ 54f7776](../sources/54f7776.md))

## Results

| Model | Matched the bot | What it did with the replies |
|---|---|---|
| Base Gemma 4 E2B | 5 of 5 | quoted the numbers faithfully, and the pivot word for word |
| Qwen 3.6-35B-A3B-4bit | — | 6K-token `<think>` blocks deriving the rules of 42 from scratch |

## The larger look

The harvests of 24 and 25 April ([[burl-2000-harvest]]) are base Gemma, sighted, on 2,560 decisions in the [[wax-museum]]. It says it
has no answer in under 1% of them, against 61% in the blind runs of 19 April. How it played, where it committed on its own and at
least a point was at stake:

| Harvest | legal plays | picked the best play | a uniform pick |
|---|---|---|---|
| 24 April | two | 32 of 64, 50% [38, 62] | 50% |
| 24 April | three or more | 47 of 118, 40% [31, 49] | 23% |
| 25 April | two | 94 of 204, 46% [39, 53] | 50% |
| 25 April | three or more | 147 of 359, 41% [36, 46] | 23% |

It beats a uniform pick where there are three plays or more, and plays like a coin where there are two. There is no blind run on the
same positions, so what reading the answers is worth to this model was never measured. ([script and output](https://huggingface.co/datasets/jasonyandell/texas-42-mk5-research-2026-04-07/tree/main/burl-native-loop))

## Never run

[[iter3-rules-adapter]] with visible answers. Its 90% was measured blind.

## Related pages

[[gemma-tool-response-shape]] · [[wax-museum]] · [[burl]] · [[gemma-4-e2b]] · [[iter3-rules-adapter]] · [[burl-move4-native-spike]] · [[54f7776]]
