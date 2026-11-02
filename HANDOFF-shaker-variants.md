# Handoff: Walt and Zeb for Shaker's rule variants

Written 2026-11-02 by a Claude Fable session Jason started at ~12:45 CST with a hard stop at 14:00 CST.
Branch `worktree-shaker-variants`, worktree `.claude/worktrees/shaker-variants` of mk5-main. Nothing is
published to npm and nothing is pushed; everything is committed on the branch. Shaker (`~/code/plunge-next`)
was read, never modified.

## The one-line picture

Shaker's twelve refused variants are not twelve problems. They are four rule *tables* and three *contract
shapes*. Zeb's core already carries one of the tables Shaker needs (declaration 8: no trump, the doubles a
suit of their own, 6-6 on top), and refused it only because nello uses the same algebra. Zeb 0.5.0 (built
here, unreleased) plays it as an ordinary points contract, bit-identical to the Python referee, which unlocks
Shaker's **"Follow me: doubles a suit"** variant for Zeb-seated tables. The next table (doubles low) is one
new declaration id in the core; the contract shapes (Plunge/Splash, Sevens, Nel-O) are real work and are
designed below, cheapest first.

## What I learned (the survey)

**How Shaker drives the players.** `ComputerPlayer.capabilities(config)` is asked before the deal and must
be truthful per option. Walt plays through the phone wasm (`walt-table-v2`, built from `jasonyandell/texas-42`
commit `cb1ef3b`) plus the recorded-game bid book; Zeb through `@jasonyandell/zeb` (0.4.1 today) with
`forecast` + `chooseBid` for the auction and `play`/`analyze` for the hand, handing Nel-O play to Walt via
`ZEB_INFO.decider`. Both map Shaker's `Declaration` to a declaration id in `src/players/walt/requests.ts`
(`waltDeclId`: pip → 0..6, doubles → 7, no-trump → 9, nello → 8) and a contract to Zeb's `bid` (points →
30..41, any marks contract → 42, i.e. all 42 points, i.e. every trick).

**What Zeb is built from** (`zeb/src`, over `scenario/core`): one rules table per declaration id
(`scenario/core/src/rules.rs`: `led_suit`, `follow_bits`, `rank`, `count`), a fiber sampler of the unseen
tiles consistent with shown voids, and one contingent plan across the sampled worlds (never a per-world
clairvoyant value). Under pip trumps the other seats are the field net; under 7 and 9 (and now 8) they are a
one-rung Walt (`walt:k1,n<worlds>,m8`) and the plays are never read. The Python planner is the referee and
the fixtures hold the wasm to it bit for bit.

**Shaker's suit algebra vs the core's tables.** Shaker's `TrickRules` is `(called, powered, pipSuitDoubles,
calledDoublesOrder)`. The matrix (from `~/code/plunge-next/src/engine/game.ts` and `suits.ts`):

| Shaker rule | TrickRules | core declaration | status |
|---|---|---|---|
| follow me, doubles high (default) | none / unpowered / high | 9 | played since 0.1.0 |
| follow me, doubles a suit (`noTrumpDoubles: 'own-suit'`) | doubles / unpowered / normal order | **8** | **Zeb 0.5.0, this branch** |
| follow me, doubles low (`noTrumpDoubles: 'low'`) | none / unpowered / low | new id **10** | built in a sibling worktree, see below |
| Nel-O, doubles own suit (default) | doubles / unpowered / normal | 8 under a nello goal | Walt only |
| Nel-O, doubles high | none / unpowered / high | 9 under a nello goal | needs a nello player that takes a table |
| Nel-O, doubles low | none / unpowered / low | 10 under a nello goal | same |
| Nel-O, doubles inverted | doubles / unpowered / inverted | new id (8 with 0-0 on top) | same |
| Plunge, Splash | any trump; all seven tricks | existing: `bid: 42` | play is Zeb's today; declare and bid are not |
| Sevens | no suits at all; closest to seven | not a table | its own tiny evaluator |

So: two of the twelve are table-only for Zeb (own-suit, low); three Nel-O doubles variants are table-only
*for a nello-capable player* (Walt's wasm, in the texas-42 repo; survey below); Plunge/Splash need a
conditioned forecast and a modeled partner; Sevens needs an evaluator; Zeb-plays-Nel-O needs the three-seat
trick in the planner.

## What I built: Zeb 0.5.0 (unreleased), follow-me with the doubles a suit

Files: `zeb/src/position.rs` (accepts 8), `zeb/src/lib.rs` and `zeb/src/js.rs` (docs and the `Declaration`
type), `zeb/src/tests.rs`, `zeb/tests/zeb.test.js`, `zeb/scripts/make_fixtures.py` (+1 opening, +3 mid-hand
positions under 8), `zeb/tests/fixtures/parity.json` (42 positions; the 38 old ones byte-identical, checked),
`zeb/CHANGELOG.md`, `zeb/README.md`, version 0.5.0 in `Cargo.toml` and `package.json`.

What changed in behaviour: nothing for declarations 0..7 and 9 (same configs, same code path; the fixtures
prove it). Declaration 8 is forecast, played and analyzed exactly as 9 is, on the core's existing tables
(held equal to `forge.oracle.tables` for all ten declarations by `scenario/tests/test_compiled.py`).

Cost (descriptive, Node 24, M5 Max loaded by four other workers): a declaration-8 forecast is about 1.2× a
no-trump forecast: 389 ms median at 160 worlds (no-trump 327 ms on the same run), 1.27 s at 512 (1.13 s).

Also in the JS tests: four whole hands under 8 played through the wasm by all four seats, with the legal
set at every play and the leader of every trick computed by an independent translation of Shaker's own suit
algebra (`suits.ts` with called = doubles, no power, 6-6 high). The wasm refuses a record whose leader it
disagrees with, so 112 accepted plays with equal legal sets is the two rule systems held equal.

Checks run (all green, 13:01 CST; `scripts/check --fast` GREEN at 13:04: fence, reuse, zeb 38 tests): `cargo test` in `zeb/` (16 tests, including parity on the 4 new
declaration-8 positions against the Python referee), `npm run build` (wasm-pack 0.15.0) and `node --test`
(16 tests), fixtures regenerated by the referee in 12 s through `scripts/cpu-slot`.

### Measurement

A calibration study is running as I write (worker "calib"): Zeb's forecast under 8 (pmake at 30 at the
opening lead, the package's exact config) against all-Zeb play-outs at contract 30, with declaration 9
measured the same way as the reference; reliability bins with Wilson intervals, Brier against the base-rate
Brier, bootstrap intervals, seeds 70001+. Script: `zeb/scripts/forecast_calibration.py`; rows in
`scratch/followme/`. Results go in `wiki/experiments/followme-doubles-suit-2026-11-02.md` and are pasted
below when they land. What it can support: that 8's forecast is as calibrated against Zeb-vs-Zeb play as 9's.
What it cannot: calibration against the family's play; the arena seats no human.

RESULTS: (pending at the time of writing; see the section at the end of this file if filled in)

## The exact interface Shaker would call

Package: `@jasonyandell/zeb` **0.5.0** (build it from `zeb/` on this branch: `npm run build`, then
`npm pack` for a tarball to install locally; publishing is Jason's call). The wasm surface is unchanged:
`forecast`, `play`, `analyze`, `version`, `netId`, plus `chooseBid`/`matchPrice` in JS.

Changes on Shaker's side (all in `src/players/`, none in the engine):

1. **Declaration mapping, Zeb only.** Where Zeb's requests are built (`zebPosition` in `zeb/zeb.ts` reads
   `requestOf(obs)` → `playRequestOf` → `waltDeclId`), map `{ type: 'no-trump' }` to **8** when
   `obs.config.noTrumpDoubles === 'own-suit'`, to 9 when `'high'`. `playRequestOf` today returns null for any
   no-trump rule other than `'high'`; that guard is Walt's and must not fire for Zeb's path. The inverse
   mapping (`waltDeclarationOf(8)` → `{ type: 'no-trump' }`) is needed where a forecast row is matched to a
   legal declare action (`zebAuctionAction`, `auction-advice.ts`).
2. **Forecast request.** Pass `declarations: [0, 1, 2, 3, 4, 5, 6, 7, D]` with D = 8 under own-suit and 9
   otherwise (the package default stays the nine straight ones). The `ZebSurvey.decl` recorded in receipts
   then carries 8.
3. **Capabilities.** Split Walt's straight-42 clause from Zeb's:

   ```ts
   // Walt (phone wasm): unchanged.
   export const straight42 = (c: GameConfig) => !c.plunge && !c.splash && c.sevens === 'off' && c.noTrumpDoubles === 'high';
   // Walt plays a person's own-suit Nel-O.
   export const waltNello = (c: GameConfig) => !nelloPossible(c) || c.nelloDoubles === 'own-suit';
   export const waltPlays = (c: GameConfig) => straight42(c) && waltNello(c);
   // Zeb 0.5.0: follow-me doubles high or a suit; Nel-O still Walt's.
   export const zebPlays = (c: GameConfig) =>
     !c.plunge && !c.splash && c.sevens === 'off' && c.noTrumpDoubles !== 'low' && waltNello(c);
   ```

   `tests/variants.test.ts` then expects `'no-trump-doubles-own-suit'` to be `played` for Zeb and `refused`
   for Walt (the table's rule: a config the computer player refuses hands the chairs to one that plays it).
   When declaration 10 lands in a later Zeb, drop the `'low'` clause.
4. **Version pin.** Zeb's `version` is the package version, so tables pinned to 0.4.1 refuse 0.5.0's moves
   until a player vote or a fresh table; that is the existing rule.
5. **Hints.** `bidding-hint.ts` gates on `noTrumpDoubles !== 'high'` for Walt's book; Zeb's hint path can use
   the same mapping as 1.

Nothing changes for Walt: his wasm takes 8 only under `contract: 'nello'`.

### The patch, sketched (not applied; `~/code/plunge-next` is another session's)

```ts
// src/players/walt/requests.ts — a declaration id per rule, so Zeb's path can carry 8.
export function zebDeclId(decl: Declaration | null, config: GameConfig): number | null {
  if (decl?.type === 'no-trump') return config.noTrumpDoubles === 'own-suit' ? 8 : config.noTrumpDoubles === 'high' ? 9 : null;
  return waltDeclId(decl);                       // pips 0..6, doubles 7; nello and sevens stay null here
}
export function zebDeclarationOf(id: number, config: GameConfig): Declaration | null {
  if (id === 8) return config.noTrumpDoubles === 'own-suit' ? { type: 'no-trump' } : null;
  if (id === 9) return config.noTrumpDoubles === 'high' ? { type: 'no-trump' } : null;
  return waltDeclarationOf(id);
}
/** The forecast's declarations under these rules: the pips, doubles, and the table's follow-me. */
export const zebDeclarations = (config: GameConfig) => [0, 1, 2, 3, 4, 5, 6, 7, config.noTrumpDoubles === 'own-suit' ? 8 : 9];

// src/players/zeb/index.ts — evaluate(): add `declarations: zebDeclarations(obs.config)` to the ForecastRequest.
// src/players/zeb/zeb.ts — zebPosition(): build the play request with zebDeclId (playRequestOf's `'high'`-only
//   guard is Walt's; give Zeb a request builder that does not apply it); zebAuctionAction(): match forecast
//   rows to declare actions with zebDeclarationOf(f.decl, obs.config); the survey's `decl` stays the id.
// src/players/zeb/auction-advice.ts — the selected row: zebDeclId(action.decl, obs.config).
// src/players/zeb/info.ts — capabilities as in item 3 above (noTrumpDoubles !== 'low').
// tests/variants.test.ts — 'no-trump-doubles-own-suit': refused for Walt, played for Zeb; the gate test then
//   needs a per-player expectation instead of one shared `walt`/`zeb` verdict.
```

## Feasibility of the rest, cheapest first

(The "design" worker's report, Plunge/Splash, Sevens and Nel-O by Zeb, and the "walt-survey" report on the
phone wasm are appended below when they arrive.)

1. **Follow me: doubles low** (Zeb): one new declaration id 10 in `forge/oracle/{declarations,tables}.py`
   (the rules authority), `scenario/rules.py`, `scenario/core/src/rules.rs` (+ `N_DECLS`, `physics.rs`
   `DECL_NAMES`), parity tests, then `zeb/src/js.rs` ranges `0..=9` → `0..=10` and the same Shaker mapping
   (no-trump + `'low'` → 10). Worker "lowdoubles" is building exactly this in its own worktree; its branch
   and status are in the section at the end.
2. **Plunge / Splash play-only** (Zeb): already the API (`bid: 42`, `bidder` = the first leader). Shaker
   cannot use it alone, because `capabilities` must cover bidding and declaring too.
3. **Plunge / Splash declaring** (Zeb as the partner): the forecast must condition the fiber on the bidder
   holding ≥ 4 (or ≥ 3) doubles. See the design section.
4. **Plunge / Splash bidding**: a one-rung modeled partner (the partner's declaration as a function of the
   partner's information set) and a 4-mark match price. See the design section.
5. **Sevens**: no tables; a closest-to-seven evaluator over the fiber. See the design section.
6. **Nel-O by Zeb**, and with it the three Nel-O doubles tables: the three-seat trick in `Rec`, the planner
   and the fiber sizes, and a `make`-for-the-defenders utility. The biggest change. Alternatively the three
   Nel-O doubles variants come for free from Walt's wasm if its nello play takes a table id (survey below).

## State of the worktrees and workers at the stop

- `worktree-shaker-variants` (this branch): Zeb 0.5.0, this file, wiki pages. Committed, not pushed.
- Worker "lowdoubles": declaration 10 in a sibling worktree under `.claude/worktrees/`; see its section.
- Worker "calib": `zeb/scripts/forecast_calibration.py` and `scratch/followme/`; see its section.
- Worker "design" and "walt-survey": read-only; their reports are appended below.

## Next steps, in order

1. Read the calibration result; if 8 reads like 9, Zeb 0.5.0 is ready for Jason's publish and the Shaker
   change in "The exact interface" above.
2. Merge the declaration-10 branch into this one, add 10 to the package (`js.rs` ranges, README, fixtures),
   measure it the same way, and drop Shaker's `'low'` clause.
3. Plunge/Splash declaring: the conditioned fiber (see design).
4. `scripts/check` GREEN, a `[gated]` draft PR (this touches `scenario/core` once 10 lands), then push.
