"""The model must be able to read what its tools answered.

From 10 April 2026 Gemma's chat template dropped every reply this loop sent, and the model played blind for a day and a half
while its own notes asked for "the output of the tool calls" (wiki: gemma-tool-response-shape). These tests look at the
rendered prompt, not at the messages.
"""
from __future__ import annotations

import pytest

from burl.harness.tool_loop_native import NativeHarness

TRUMP = {"type": "function", "function": {"name": "trump_declared", "description": "the trump suit", "parameters": {"type": "object", "properties": {}}}}
SCRIPT = [
    "Trump first. <|tool_call>call:trump_declared{}<tool_call|>",
    "Two at once. <|tool_call>call:trump_declared{}<tool_call|><|tool_call>call:no_such_tool{}<tool_call|>",
    "<|tool_call>call:commit_play{domino_id:5}<tool_call|>",
    "<|tool_call>call:commit_play{domino_id:0}<tool_call|>",
]


def _prompts(render) -> list:
    """Play SCRIPT through the real loop; return what ``render(messages, tools)`` gave for each turn."""
    seen, script = [], iter(SCRIPT)

    def model(messages, tools):
        seen.append(render(messages, tools))
        return next(script)

    harness = NativeHarness(
        model, {"trump_declared": lambda state: "zebra-4711"}, [TRUMP],
        lambda state, d: (d == 0, "" if d == 0 else "walrus-0815"), "Commit now.",
    )
    assert harness.run({}, "You play 42.", "Your move.").final_play == 0
    return seen


def test_every_reply_answers_a_structured_call():
    for messages in _prompts(lambda messages, tools: list(messages)):
        ids: list[str] = []
        for m in messages:
            if m["role"] == "assistant":
                ids = [c["id"] for c in m.get("tool_calls", [])]
            elif m["role"] == "tool":
                assert m["tool_call_id"] in ids


def test_replies_reach_the_rendered_prompt():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("mlx-community/gemma-4-e2b-it-bf16", local_files_only=True)
    except OSError:
        pytest.skip("no Gemma 4 tokenizer in the Hugging Face cache")
    turns = _prompts(lambda messages, tools: tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    assert [t.count("zebra-4711") for t in turns] == [0, 1, 2, 2]
    assert [t.count("unknown tool: no_such_tool") for t in turns] == [0, 0, 1, 1]
    assert [t.count("walrus-0815") for t in turns] == [0, 0, 0, 1]
    assert [t.count("Trump first.") for t in turns] == [0, 1, 1, 1]
