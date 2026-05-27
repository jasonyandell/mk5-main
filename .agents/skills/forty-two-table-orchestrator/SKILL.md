---
name: forty-two-table-orchestrator
description: Orchestrate the fair Texas 42 human-plus-three-agents table: restart hands and seat agents, preserve fair visibility, route broker tools, synchronize move broadcasts, keep friction and book-thought logs, and improve the table workflow between restarts.
---

# Forty Two Table Orchestrator

## Mission

Run the experiment as the referee/orchestrator. The goal is one coherent hand
with human P0 and three fair agent seats, while making every restart smoother.

Use this skill when starting or restarting the table, spawning/restarting
agents, broadcasting moves, collecting book-thought logs, or improving table
tools/prompts/protocols. Seat agents use `$forty-two-table-player`; the
orchestrator uses this skill.

## Source Of Truth

- Fair broker: `scripts/fair-42-table.ts`
- Seat skill: `.agents/skills/forty-two-table-player/SKILL.md`
- Table protocol: `.agents/skills/forty-two-table-player/references/table-protocol.md`
- Friction log: `scratch/42-table/friction.jsonl`
- Book-thought logs: `scratch/42-table/book-thoughts/{p0,p1,p2,p3}.jsonl`
- Session state: `scratch/42-table/session.json`
- Book/W42 route: `wiki/trails/w42-book-validation.md`, `wiki/entities/w42.md`,
  `wiki/entities/book-strategy-player.md`, `wiki/topics/at-risk-points.md`

Never ask agents to inspect raw hidden state. P0 may use cheater/referee views;
P1/P2/P3 receive only filtered packets and brokered tool results.

## Stable Restart

1. Close old seat agents when restarting.
2. Start a fresh hand:

```bash
npx tsx scripts/fair-42-table.ts new \
  --path scratch/42-table/session.json \
  --seed 5252026 \
  --bid 30 \
  --trump fives
```

3. Generate seat packets:

```bash
npx tsx scripts/fair-42-table.ts packet --path scratch/42-table/session.json --seat P1
npx tsx scripts/fair-42-table.ts packet --path scratch/42-table/session.json --seat P2
npx tsx scripts/fair-42-table.ts packet --path scratch/42-table/session.json --seat P3
```

4. Spawn three agents with only their packet, the seat skill path, and the
   current friction/book-log expectations.
5. Wait for all three boot acks before taking a P0 move.

## Game Start Protocol

Before asking human P0 for the opening lead, make the start state easy to see:

1. Call the fair P0 view:

```bash
npx tsx scripts/fair-42-table.ts tool \
  --path scratch/42-table/session.json \
  --seat P0 \
  --name state_brief
```

2. Tell P0, in prose, the public board status, their seven tiles, which tiles
   are trump/count, and whether every tile is legal.
3. If P0 asks "what do the tools suggest", use only fair aggregate tools such as
   `eq_outcome_distribution`; do not use hidden hands for move advice unless
   P0 explicitly asks for cheater/referee analysis.
4. Render or refresh a visual hand page from
   `.agents/skills/forty-two-table-orchestrator/templates/game-start.html` into
   `scratch/42-table/game-start.html`. Keep domino references to `label` and
   `burlId`; keep the page focused on P0's fair hand and public board status.
5. The page may include a clearly labeled fair-tool suggestion table. If the
   suggestion data is cached or sampled, say so on the page.

## Move Loop

For each public move:

1. Apply the move through the broker:

```bash
npx tsx scripts/fair-42-table.ts play \
  --path scratch/42-table/session.json \
  --seat P0 \
  --domino 3-3 \
  --reason "Human P0 lead"
```

2. Send the updated packet to the next seat only.
3. Wait for that seat's response.
4. Require every called seat to include:
   - table-safe reaction or ack
   - private/referee thought when useful
   - book-thought entry fields for the orchestrator to append
   - exactly one move when it is their turn
5. Apply the move, then continue serially.
6. After four tiles, respect the P0 consensus gate:

```bash
npx tsx scripts/fair-42-table.ts agree \
  --path scratch/42-table/session.json \
  --seat P0 \
  --kind trick
```

Agents who are not on turn may ack, request narrow broker tools, or record a
book thought. They must not privately signal partner holdings through public
table talk.

## Broker Tool Rules

Use the fair broker, not raw Burl:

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
- `domino_labels`

Domino references in packets should stay compact: `label` and `burlId`.
`board_snapshot` should be public-only. Use `summary` only for P0
cheater/referee orientation, never for agent packets.

Default to non-cheater play for P0 discussion: do not seek or reveal hidden
hands unless the user explicitly asks for cheater/referee analysis. For threat
questions, prefer fair tools first. `what_would_change_my_mind` is the fair
threat/belief tool: for a legal play it ranks relative-seat unseen assumptions
by E[Q] shift without revealing actual holders.

## Logs

Friction is for improving the table:

```bash
python .agents/skills/forty-two-table-player/scripts/friction.py add \
  --seat REF \
  --kind tool \
  --severity 1 \
  --observed "What slowed play" \
  --desired "What would make it smoother" \
  --proposal "Small prompt/script/tool change"
```

Book thoughts are for research data:

```bash
python .agents/skills/forty-two-table-player/scripts/book_log.py add \
  --seat P2 \
  --turn H1T1-after-P0-lead \
  --trigger "Called after public move" \
  --sources "wiki/trails/w42-book-validation.md,wiki/topics/at-risk-points.md" \
  --claims "at-risk points,trump control" \
  --context '{"public":"P0 bid 30 in fives","legal":"forced follow"}' \
  --recommendation "What the book concepts suggest" \
  --reasoning "Why, from the fair seat view" \
  --public-safe-summary "Can be rebroadcast if needed" \
  --private-notes "Seat-private hand facts only"
```

Default `bookLogMode` is `orchestrator_appends`: agents return a structured
`book_log_entry`, then the orchestrator writes it with `book_log.py`. If an
agent actually runs `book_log.py`, it must say so explicitly and include the
path, otherwise append the entry yourself.

At restart, skim both logs:

```bash
python .agents/skills/forty-two-table-player/scripts/friction.py recent --limit 8
python .agents/skills/forty-two-table-player/scripts/book_log.py summary
```

## Self Improvement

If the same friction repeats twice, fix the smallest durable surface:

- prompt or packet wording
- `send_message.py` wrapper
- `fair-42-table.ts` broker output/tool
- `book_log.py` or friction schema
- this orchestrator skill
- the seat-player skill

Keep changes scoped and commit locally. Do not push or merge unless the user
explicitly asks.

## Current Hard-Won Defaults

- P0 sets bid/trump; no bidding automation.
- P0 is cheater/referee; agents are fair seats.
- Use serial synchronization after every move.
- Compact domino payloads: `label` plus `burlId`.
- Completed trick remains in `currentTrick` until P0 `agree-trick`; broker
  exposes `currentTrickStatus` and `pendingTrick`.
- `eq_outcome_distribution` is fair aggregate only; sampled worlds and hidden
  hands are not exposed.
- Book logs are seat-private research traces, not public table talk.
