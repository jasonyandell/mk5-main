# Fair 42 Table Protocol

This reference is for agents playing one seat in the fair 42 table experiment.

## Goals

- Play a real hand with the human participating.
- Learn which Burl tools help at the table.
- Improve wrappers, prompts, and tool surfaces from friction logs.
- Keep the table fun and moving.
- Make fresh-agent restarts boring and reliable.

## Restart Packet

Expect to restart agents many times while ironing out the table. Every fresh
seat should be bootable from one current start packet plus recent friction, not
from hidden parent-chat context.

Minimum packet fields:

- seat and partner
- team role
- bid and trump
- visible hand with IDs and labels when possible
- current public trick/history summary
- legal actions with IDs and labels when possible
- current goal
- recent friction headline
- recent book-thought headline for this seat, if available

Use `scripts/start_packet.py` to draft packets during early tinkering. If a
fresh agent needs a fact that is missing from the packet, log that as friction
and propose the missing field.

## Visibility Contract

Each agent sees only:

- its filtered `GameView`
- its own hand
- public trick/bid/score history
- public book/wiki strategy notes
- brokered tool results scoped to its legal perspective

Each agent must not inspect:

- unfiltered `Room` or `GameState`
- shuffle seeds or deal override files
- other seats' private prompts, transcripts, or tool traces
- hidden hands unless the referee explicitly says the hand is over

If hidden information appears by accident, stop using it, tell the referee, and log friction.

## Public Talk Vs Private Thoughts

Public `table_talk` is allowed because table feel matters. It must be short,
uncertain, and based only on public trick/bid/score history, public rule/book
ideas, and visible plays.

A public table-talk message must survive this test: could an observer who sees
only public trick/bid/score history have said the same thing? If no, make it a
private thought instead.

Private thoughts may use the seat's hand, legal plays, and brokered tool
results. They go to the referee or a seat-private outbox and must not be
rebroadcast in shared packets.

## Book-Thought Logs

Each seated agent keeps a per-seat append-only book-thought log. The goal is to
capture what *Winning 42* / W42 concepts would recommend at each call from that
seat's fair view. These entries are research data, not public table talk.

Use the wiki as the book route:

- `wiki/trails/w42-book-validation.md`
- `wiki/entities/w42.md`
- `wiki/entities/book-strategy-player.md`
- `wiki/topics/at-risk-points.md`

Load narrower chapter or claim pages only when the position suggests a specific
concept. Good recurring concepts include at-risk points, offs making or breaking
the bid, double-ahead-of-your-off, count donation safety, pounce windows, trump
control, and plan-shaped advice.

Write one entry whenever the referee calls on the seat, even if the seat only
acks. Use seat-private facts only in `private_notes`; public summaries must pass
the same public-safety test as table talk.

```bash
python .agents/skills/forty-two-table-player/scripts/book_log.py add \
  --seat P1 \
  --turn H1T1-after-P0-lead \
  --trigger "Called after public move" \
  --sources "wiki/trails/w42-book-validation.md,wiki/topics/at-risk-points.md" \
  --claims "at-risk points,trump control" \
  --context '{"public":"P0 bid 30 in fives","legal":"forced follow or ack"}' \
  --recommendation "Respect the legal follow and track count exposure." \
  --reasoning "The book frame asks which count can be lost and whether the bidder is preserving control." \
  --public-safe-summary "The lead may be about trump control." \
  --private-notes "Seat-private hand observations go here only."
```

## Message Shapes

Use `scripts/send_message.py` instead of hand-writing large messages.

Tool request:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py tool \
  --seat P1 \
  --name play_brief \
  --args '{"play": 14}'
```

E[Q] distribution request:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py eq \
  --seat P1 \
  --play 5-5 \
  --samples 10
```

Threat/belief-target request:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py mind \
  --seat P1 \
  --play 5-5 \
  --samples 5 \
  --top-k 5
```

Domino-label request:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py labels \
  --seat P1 \
  --ids 14,19,5-5
```

Move commit:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py move \
  --seat P1 \
  --domino 5-5 \
  --reason "Wins the trick and protects the 10-count."
```

Public table talk:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py talk \
  --seat P1 \
  --to table \
  --trigger "after P0 led 5-3" \
  --public-basis "fives are trump and the lead pulled trump immediately" \
  --text "That lead may be trying to drain trump early."
```

Private thought:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py thought \
  --seat P1 \
  --to self \
  --basis "private hand plus public board" \
  --text "I should not say this at the table because it depends on my hand."
```

Tool proposal:

```bash
python .agents/skills/forty-two-table-player/scripts/send_message.py propose-tool \
  --seat P1 \
  --name candidate_briefs \
  --why "Repeated one-at-a-time play_brief calls are slowing the table." \
  --inputs "legal plays from my filtered view" \
  --output "one compact row per candidate: legality, trick result, count at stake"
```

The wrapper is intentionally small. If a new message kind would reduce repeated friction, change the wrapper and log why.

Referee packets should include compact domino references for hands and legal
actions: `label` for the human pip label such as `5-5`, and `burlId` for the
Burl integer id. Avoid surfacing local engine ids unless the user is debugging
the broker itself. If a packet only includes IDs, agents should request
`domino_labels` rather than inferring labels from repo internals.

## Milestone

The champagne gate is one coherent hand of 7 dominoes played to the end in this
fair-seat way. After that, stop and evaluate the tools, prompts, wrappers, and
Burl-improvement path before expanding the automation.

## Tool Surface Principles

Prefer broker tools that have a small, named purpose:

- `legal_plays`
- `state_brief`
- `board_snapshot`
- `play_brief`
- `trick_winner_if`
- `what_beats_what`
- `eq_outcome_distribution`
- `what_would_change_my_mind`
- `contract_progress`
- `count_dominoes_remaining`
- `book_hint` or `risk_budget` if the table adds them
- `domino_labels` when a fair packet lists bare IDs

`what_would_change_my_mind` ranks relative-seat unseen assumptions by E[Q]
shift for one legal play. Treat it as a fair threat-domino and belief-target
tool: useful for questions like "which unseen tile would most hurt this line?"
It must not be interpreted as actual hidden-hand truth.

Avoid direct internal calls that require the agent to know hidden implementation details. The agent should ask the table broker for one useful fact, not reconstruct a Burl harness invocation.

## Friction Schema

Friction records live in `scratch/42-table/friction.jsonl`.

Fields:

- `ts`: UTC timestamp
- `seat`: player seat label such as `P1`
- `turn`: optional hand/trick/turn label
- `kind`: `view`, `tool`, `prompt`, `script`, `rules`, `book`, or `flow`
- `severity`: 1 low, 2 medium, 3 blocking
- `tool`: optional tool or wrapper name
- `observed`: what happened
- `desired`: what would have made play easier
- `workaround`: what you did this time
- `proposal`: small prompt, wrapper, tool, or skill change

Read recent friction at seat start. If repeated, propose a small update.
