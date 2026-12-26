---
title: The desks — Playbook
kind: playbook
first_seen: 2026-10-14
last_updated: 2026-12-24
status: active
---

Five desks, each owning one beat: **Book** (*Winning 42*, [[book-authority]]), **Lem** (reading the nets,
[[lem-the-teacher]]), **Players** (Walt, Zeb, Silas, the exact player, the ladder), **Press** (the tabloid) and
**Mayor** (called in to find what is stale or stranded; not a gate). A desk works in shifts: a session starts
from the desk's state file, ships one thing, saves its state and exits. Nothing runs between shifts.

The charter, the desk cards, the state files and the launcher live in Jason's private `desks` repo,
checked out at `~/code/desks`. From there: `bin/desk status`, `bin/desk start <desk>`. This page keeps
the rules for sharing this repo, which hold for every session here, desk or not.

## Merging

- **Every session merges its own work** (Jason, 2026-10-14). Work in your own worktree and branch
  (`git worktree add .claude/worktrees/<desk>-<topic> -b <desk>/<topic> origin/main`). When it's done: `git
  rebase origin/main`, run `scripts/check --fast` until it's GREEN, then `git push origin HEAD:main`.
  If the push is rejected, fetch, rebase, re-check and push again. Then run `python -u
  scripts/wiki_log_rotate.py` if `wiki/log.d/` has fragments (it stitches them into `wiki/log.md` and
  rotates; commit and push the result), close your issues with receipts, and delete the branch and
  worktree. Never force-push, never skip a suite, never push red.
- **Shared core gets a second pair of eyes, not a gatekeeper** (2026-12-24; the Mayor used to be the gate, and
  finished work waited there). It means `scenario/`, `core/src/`, Silas core pins, the standard
  registry, `silas/src/physics.rs` and `frame.rs`, `scripts/check` and `scripts/cpu-slot`. One
  fresh-context reviewer reads the diff, the full `scripts/check` is GREEN, then you merge.
- **Jason decides** npm releases and `zeb-v*` tags, new public names, `CLAUDE.md`'s hard rules, `LICENSE` and
  `REUSE.toml`, and anything on live Plunge.

## House rules

- **CPU: `scripts/cpu-slot`.** Every heavy run (arena batches, pours, studies) goes
  through `scripts/cpu-slot [--threads T] -- <command>`. It starts the run when the cores busy
  over the last second (every process on the machine), plus the threads of runs started in the
  last 3 s, plus T, fit in the 18 cores; a lone run always starts. It runs the command at `nice` 10
  and kills it at 300 s. Five minutes per run is the house rule unless there is a really good
  reason, and the reason gets written down (`--timeout`). Say what the run keeps busy: `--threads`
  defaults to 2; measured, a 1-pair arena batch, a probe or one Zeb or Demon game is 1, a
  `tournament work` chunk 2, a 12-pair arena batch 5 ([[light-every-core-2026-10-16]]). A runner
  that fans out offers every batch at once and wraps each one, so cpu-slot fills the machine as
  cores free (`scenario/book_batches.py` does). Tests, merges and interactive work don't take
  slots. Blocked commands retry every 50 ms (#167); this does not promise FIFO ordering. While
  another owner (the worktree root of the cwd, or `--owner TAG`) that holds less is waiting, a
  new run must leave room for its run; with nobody waiting an owner may take everything (#169).
  On exit cpu-slot prints the run's wall, CPU and instructions (`$MK5_CPU_SLOT_COST` appends them
  as JSON); quote instructions when comparing cost, since they hardly move with load. `--slots N`
  is the old fixed mode. Only Walt (`walt-plunge-26043bf9`) still thinks on a wall clock; every
  other seat decides by worlds and seeds, so load changes no one's moves (#173). A run that times
  a clocked player, or any wall-clock confirmation, asks for `--exclusive "reason"` (reason
  required, logged): it holds every slot and blocks new starts while it waits. Otherwise its
  record says so: a tournament faceoff with a clocked participant outside `--exclusive` is
  marked `noisy_timed`.
- **Plunge is production.** Read-only, unless Jason approves a specific change. Plunge merges
  are Jason's call.
- **Interp experiments get a fresh read of the source before they're sealed.** Jason, 2026-10-20:
  write the proposal (question, predictions, instrument, floors). Then one Opus subagent with
  fresh context reads the original article itself, Cammarata's
  ["Neural Networks Are Already Clean"](https://already-clean.goodfire.com/), not our
  [[clean-neurons-42]] summary. Read the local verbatim copy at
  `~/code/mk5-main/scratch/sources/already-clean/essay.md` (the author's own text version, so we
  don't hit the site on every review). It has no license, so it stays local and uncommitted.
  It is about 53k tokens. A plain Read stops at 25k (lines 1–379 of 944), so read it with
  `allow_large: true` or page with offset/limit until line 943. Never WebFetch a source you
  must read whole: WebFetch hands back a small model's summary of at most 100k characters,
  not the text. For web docs, curl the raw page instead (code.claude.com docs serve `<page>.md`). It reviews the proposal against the article's framing: what the
  thesis claims, and what would or wouldn't test it. Adjust, note the review in the registration,
  then seal. That's one extra Opus subagent for a turn or two, allowed even on a usage diet. For
  book experiments, the framing source is the book (private archive only).
- **Voice.** Plain and short, for a reader on a phone. Match a document's length to what it
  needs: no filler sections, no repeated summaries. Every number carries its interval and
  baseline. Book work follows [[book-authority]].

## Why shifts

The first desks (2026-10-14 to 2026-10-22) were standing sessions with a Mayor in the middle. They drifted, retitled
themselves, retired after 8 idle hours, and paid for a large context at every wake-up. State lived in
the sessions and in gitignored `scratch/`, so when they stopped the desks went dark for two months
(the repo did not: 36 commits are dated November).
Work on the players had no desk, and finished branches sat unmerged. State now lives in git, one short file per desk.

## Links

[[book-authority]] · [[book-assumptions]] · [[lem-the-teacher]] · [[publish-data-to-huggingface]] · [[tournament]] ·
[[strategy-fusion-fence]]
