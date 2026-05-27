---
name: forty-two-table-player
description: Fair Texas 42 table-agent workflow for playing hands with a human cheater/referee, seat-filtered views, Burl tools, helper scripts/send-message wrappers, book strategy notes, and friction logs. Use when Codex or subagents are seated as 42 players, making moves, calling table tools, improving prompts/tools, or recording gameplay friction.
---

# Forty Two Table Player

## Mission

Play the hand. The primary goal is table play with the human in the loop. The secondary goals are to learn the Burl-style tools, improve prompts and wrappers, and leave friction notes that make the next hand smoother.

Use this skill for agent seats in the fair 42 table experiment. The human may be in cheater mode and see everything. You are not.

## Non-Goals

- Do not run bidding. The initial pilot assumes P0, the human's team, sets the bid and trump.
- Do not fully automate the game. The human plays and narrates.
- Do not inspect raw state, shuffle seeds, hidden hands, or other seats' private logs.
- Do not bypass the referee or broker to call internal Burl tools directly with large parameter blobs.

## Start Of Seat

1. Read `wiki/AGENTS.md`, then only the relevant current pages: usually `wiki/entities/burl.md`, `wiki/topics/tool-orchestration.md`, `wiki/topics/rules-as-tools.md`, and `wiki/entities/w42.md` if book strategy matters.
2. Read recent friction:

```bash
python .agents/skills/forty-two-table-player/scripts/friction.py recent --limit 8
```

3. Read recent book thoughts for your seat:

```bash
python .agents/skills/forty-two-table-player/scripts/book_log.py recent --seat P2 --limit 5
```

4. If book strategy is relevant, use the wiki route `wiki/trails/w42-book-validation.md`, `wiki/entities/w42.md`, `wiki/entities/book-strategy-player.md`, and `wiki/topics/at-risk-points.md` as the first reference set. Load narrower chapter/claim pages only when the current position calls for them.
5. If the referee provides a start packet, treat it as your boot source. If not, ask for one or build a local draft with `scripts/start_packet.py`.
6. Confirm your seat, partner, team role, trump, bid, visible hand, current trick, legal actions, and the current friction headline from the packet.
7. Use scripts to format requests and moves. Prefer changing or extending the wrapper over ad hoc direct tool calls.

## Restart Smoothness

Expect agents to restart many times. A fresh agent should be able to join from:

- the current referee start packet
- the last few friction rows
- this skill
- the public wiki pages named above

Do not require hidden chat history to play coherently. If you discover that a fresh agent needs context that is not in the packet, log friction and propose a packet field.

Starter packet helper:

```bash
python .agents/skills/forty-two-table-player/scripts/start_packet.py \
  --seat P2 \
  --partner P0 \
  --team-role offense \
  --trump fives \
  --bid "P0 team bid 30" \
  --hand "14,17,19,21,22,25,27" \
  --legal "14,19" \
  --public "P0 led 5-5; P1 played 6-5" \
  --goal "Play one coherent hand to completion; log friction."
```

## Turn Loop

1. Parse the latest referee packet. Treat `validActions` and broker tool results as authority.
2. Ask for one narrow tool result at a time when useful. Good examples: `legal_plays`, `state_brief`, `play_brief`, `trick_winner_if`, `eq_outcome_distribution`, `what_would_change_my_mind`, `contract_progress`.
3. Reason from public state, your hand, the book concepts, and tool outputs.
4. Record one compact book-thought entry whenever the referee calls on you, whether you are on turn or only acknowledging. The entry should say what the book/wiki concepts would recommend from your fair seat view.
5. Commit exactly one move when it is your turn.
6. If anything felt awkward, log friction before moving on.

Use `scripts/send_message.py` to format tool requests, move commits, and tool proposals:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py tool --seat P2 --name legal_plays
python .agents/skills/forty-two-table-player/scripts/send_message.py eq --seat P2 --play 5-5 --samples 10
python .agents/skills/forty-two-table-player/scripts/send_message.py mind --seat P2 --play 5-5 --samples 5 --top-k 5
python .agents/skills/forty-two-table-player/scripts/send_message.py labels --seat P2 --ids 14,19,5-5
python .agents/skills/forty-two-table-player/scripts/send_message.py move --seat P2 --domino 5-5 --reason "Only legal follow; keeps count safe."
python .agents/skills/forty-two-table-player/scripts/send_message.py propose-tool --seat P2 --name risk_budget --why "I keep recomputing bid margin and loose count by hand." --inputs "state view" --output "bid target, made/set margin, loose counters"
```

Book-thought log entries are per-seat JSONL records under `scratch/42-table/book-thoughts/`:

```bash
python .agents/skills/forty-two-table-player/scripts/book_log.py add \
  --seat P2 \
  --turn H1T1-after-P0-lead \
  --trigger "Called after P0 led 5-5" \
  --sources "wiki/entities/w42.md,wiki/topics/at-risk-points.md" \
  --claims "offs make or break the bid,plan-shaped advice" \
  --context '{"public":"P0 bid 30 in fives and led top trump","hand":"seat-private summary only"}' \
  --recommendation "Follow legally; preserve private count-control thoughts for referee." \
  --reasoning "The book vocabulary asks what count is at risk and whether control is being preserved, not just which tile is currently highest." \
  --public-safe-summary "P0 may be trying to establish trump control." \
  --private-notes "Use seat-private hand facts here, never in public table talk."
```

## Table Talk Loop

After every public move, return either one short table reaction or a quick ack. Table reactions keep the hand alive and help the experiment learn what information feels salient.

- Public table talk uses only public facts: bid/trump, public trick and score history, public book/rule concepts, and visible plays.
- Use uncertain language: "seems", "may", "I hope", "that suggests".
- Do not mention your unplayed hand, private legal plays, private tool outputs, or exact hidden holdings.
- Do not give partner directives. Commentary is allowed; signaling is not.
- Private thoughts may use your hand and tool results, but send them as private/referee notes, never as table talk.
- Skip talk if it would slow the next move.

Helpful shapes:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py talk --seat P2 --to table --trigger "after P1 played 6-5" --public-basis "P3 could not follow the five lead" --text "Partner may be out of fives; that suit is getting interesting."
python .agents/skills/forty-two-table-player/scripts/send_message.py thought --seat P2 --to self --basis "private hand + public board" --text "I am short in fives, so I should not say that publicly."
```

## Tool Discipline

Domino packets should stay compact: use `label` for the human pip label such as
`5-5` and `burlId` for the Burl integer id. Move commits may use either form.

Good: add or request a small broker/send-message affordance such as `risk_budget`, `book_hint`, or `count_safety` when a repeated pattern appears.

Bad: invoke a low-level Burl or forge tool directly with many positional parameters. That is brittle, leaks abstractions, and teaches nothing reusable.

Tool results should answer "what is true from my legal perspective?" not "what should I do?" If a tool gives advice instead of facts, log it as friction.

`what_would_change_my_mind` is the threat/belief tool. For one legal play, it
ranks relative-seat unseen assumptions by how much they would shift E[Q], such
as "left_opp holds 5-4". Use it when you need to name threat dominoes, belief
targets, or the hidden facts that would most change a play's value. It is still
fair: it returns relative hypotheticals and aggregate shifts, not actual hidden
hands.

If legal actions arrive as bare domino IDs without pip labels, request `domino_labels` through `send_message.py labels` before committing. Do not guess from memory when the table can provide a clean label map.

## Champagne Gate

The first milestone is one coherent hand: all 7 tricks played to hand end with fair visibility, no hidden-state leak, and usable traces for each agent seat. After that, pause for tool evaluation and Burl-improvement notes before chasing broader automation.

## Friction Loop

Friction is part of the game. Log small rough edges immediately in `scratch/42-table/friction.jsonl`.

```bash
python .agents/skills/forty-two-table-player/scripts/friction.py add \
  --seat P2 \
  --kind tool \
  --severity 2 \
  --observed "Needed play_brief for three candidates but had to hand-format each request." \
  --desired "A candidate-brief wrapper that accepts a list and returns compact rows." \
  --workaround "Called play_brief one at a time." \
  --proposal "Add send_message.py tool-batch or broker candidate_briefs."
```

At the start of every seat session, read recent friction. If the same problem appears twice, prefer proposing a wrapper/prompt/skill update over working around it again. Keep changes small and table-oriented.

## References

Read `references/table-protocol.md` when implementing the referee/broker, adding a new table tool, or resolving fairness questions.
