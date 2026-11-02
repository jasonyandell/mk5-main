# Handoff: Walt and Zeb for Shaker's rule variants

Written 2026-11-02 by a Claude Fable session Jason started at ~12:45 CST with a hard stop at 14:00 CST.
Branch `worktree-shaker-variants`, worktree `.claude/worktrees/shaker-variants` of mk5-main. Nothing is
published to npm and nothing is pushed; everything is committed on the branch. Shaker (`~/code/plunge-next`)
was read, never modified.

## The one-line picture

Shaker's twelve refused variants are not twelve problems. They are four rule *tables* and three *contract
shapes*. Zeb's core already carried one of the tables Shaker needs (declaration 8: no trump, the doubles a
suit of their own, 6-6 on top) and refused it only because nello uses the same algebra; the second (doubles
low) is one new declaration id, 10, added to the rules authority and the core with 0..9 unchanged. Zeb 0.5.0
(built here, unreleased, gate GREEN) plays both as ordinary points contracts, bit-identical to the Python
referee and held to Shaker's own suit algebra, which unlocks Shaker's **"Follow me: doubles a suit"** and
**"Follow me: doubles low"** variants for Zeb-seated tables. Their bid forecasts carry skill over the base
rate and run six or seven points hot at the low end, where no-trump's runs two. The contract shapes
(Plunge/Splash, Sevens, Nel-O) are real work and are designed below, cheapest first.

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
clairvoyant value). Under pip trumps the other seats are the field net; under 7 and 9 (and now 8 and 10) they are a
one-rung Walt (`walt:k1,n<worlds>,m8`) and the plays are never read. The Python planner is the referee and
the fixtures hold the wasm to it bit for bit.

**Shaker's suit algebra vs the core's tables.** Shaker's `TrickRules` is `(called, powered, pipSuitDoubles,
calledDoublesOrder)`. The matrix (from `~/code/plunge-next/src/engine/game.ts` and `suits.ts`):

| Shaker rule | TrickRules | core declaration | status |
|---|---|---|---|
| follow me, doubles high (default) | none / unpowered / high | 9 | played since 0.1.0 |
| follow me, doubles a suit (`noTrumpDoubles: 'own-suit'`) | doubles / unpowered / normal order | **8** | **Zeb 0.5.0, this branch** |
| follow me, doubles low (`noTrumpDoubles: 'low'`) | none / unpowered / low | new id **10** | **Zeb 0.5.0, this branch** (merged from the sibling worktree) |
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

## What I built: Zeb 0.5.0 (unreleased), the two follow-me table rules

Declaration 8 (doubles a suit) and declaration 10 (doubles low) both ship in 0.5.0. 10 is a new table: in
`forge/oracle/declarations.py` (`NOTRUMP_DOUBLES_LOW = 10`, `N_RULE_DECLS = 11`; forge's `N_DECLS` stays 10
because the oracle era draws declarations, builds one-hots and names feature columns from it) and
`forge/oracle/tables.py`, in the core (`rules.rs` `N_DECLS = 11`, `physics.rs` name `NL`), with the parity
tests covering all eleven and 2,240 table entries for 0..9 compared unchanged. Built by the "lowdoubles"
worker on `worktree-agent-a0a330d3731c2c2bd` (commit `7342b51f`), merged here as `c3b66a4d`. Its full report
is appended at the end of this file. The arena's auction guard (`arena/auction.py`) now accepts every table
declaration (`N_RULE_DECLS`), so an arena bidder may declare 10; arena tests 30/30.

The section below was written for 8 and holds for 10 in every particular: the JS boundary takes 0..=10,
three positions under 10 join the fixtures (45 in all), whole hands under 10 are held to Shaker's doubles-low
algebra, and the calibration was run for 10 on the same 400 deals.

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

**400 deals per declaration** (seeds 70001–70400, the same deals under 8 and 9), contract 30, the
bidder at seat 0, every seat the package's non-pip plan at 160 worlds, planner seed = deal seed.
Rows: `scratch/followme/{8,9}-0*.jsonl` (to be published to Hugging Face); summary
`scratch/followme/summary.json`; script `zeb/scripts/forecast_calibration.py` (its docstring is the
pre-registration).

| | declaration 8 (doubles a suit) | declaration 9 (no-trump, the reference) |
|---|---|---|
| realized make rate at 30 (the base rate) | 25.0% [21.0, 29.5] | 31.3% [26.9, 36.0] |
| mean forecast pmake30 | 31.2% | 33.1% |
| forecast − realized | **+6.2 [+2.3, +10.1] points** | +1.9 [−2.6, +6.2] points |
| Brier of pmake30 | 0.166 [0.150, 0.184] | 0.199 [0.180, 0.219] |
| Brier of the base rate (chance) | 0.188 | 0.215 |
| skill = base − Brier | +0.021 [+0.004, +0.037] | +0.016 [+0.001, +0.030] |

Reliability (bin of pmake30: n, mean forecast → realized [Wilson 95%]):

| bin | 8 | 9 |
|---|---|---|
| [0, .2) | 99: .155 → **.051** [.022, .113] | 64: .169 → .234 [.147, .351] |
| [.2, .4) | 212: .282 → .236 [.184, .297] | 237: .279 → .257 [.206, .317] |
| [.4, .6) | 61: .476 → .492 [.371, .614] | 64: .464 → .391 [.281, .513] |
| [.6, .8) | 20: .687 → .450 [.258, .658] | 24: .684 → .542 [.351, .721] |
| [.8, 1] | 8: .863 → .750 [.409, .929] | 11: .863 → 1.000 [.741, 1.0] |

Descriptive only (the play-out targets 30, not 42): pmake42 averages .036 under 8 against an
all-42 rate of .043 [.027, .067]; under 9, .075 against .120 [.092, .156]. Mean forecast margin
+3.0 against a realized −0.7 under 8; +3.6 against +3.0 under 9. Cost, descriptive: 400 deals of 8
took 581 CPU-s (50 s wall on 12 threads, 4.9e12 instructions), 9 took 484 CPU-s (42 s, 4.3e12).


**Declaration 10 (doubles low), the same 400 deals, run after the merge** (`scratch/followme/10-00.jsonl`):
base rate 24.5% [20.5, 28.9]; mean forecast 31.1%; forecast − realized **+6.6 [+2.8, +10.5] points**;
Brier 0.157 [0.141, 0.174] against the base rate's 0.185; skill +0.028 [+0.012, +0.043]. Reliability:
[0, .2) 94: .154 → .043 [.017, .104]; [.2, .4) 211: .280 → .223 [.172, .284]; [.4, .6) 69: .466 → .420
[.311, .538]; [.6, .8) 21: .680 → .619 [.409, .792]; [.8, 1] 5: .859 → 1.000 [.566, 1.0]. Descriptive:
pmake42 .024 against an all-42 rate of .025 [.014, .045]; mean forecast margin +2.5 against −0.0 realized;
579 CPU-s, 51 s wall on 12 threads, 5.0e12 instructions. The same picture as 8: skill over the base rate,
and a forecast hot by six or seven points in the low bins, where no-trump's is hot by two.

**Reading.** All three forecasts carry skill over the base rate, and the skills are
indistinguishable at this size. Under 8 the forecast is **hot by about 6 points at contract 30**,
with the interval clear of zero, where under 9 it is hot by 2 with zero inside; the excess sits in
the low bins (hands forecast at 15% make 5%; at 28%, 24%), and the middle bin is on the nose. The
bins that decide a bid at Shaker's 0.85 cutoff hold 8 and 11 deals: too thin to grade. The base
rates differ too: a random seat-0 hand makes 30 one time in four under 8 and one in three under 9,
so the doubles-as-a-suit game is the harder one for the bidder in this field.

**What follows for Shaker.** 0.5.0 is fit to play the rule (the tables and the plan are the
referee's), and its bid forecast under 8 is a little bolder than its own play delivers at the low
end. Shaker's 0.85 cutoff already guards the top end; a table that wants the family's temperament
under this rule could raise it, and that is a measurement, not a guess, once the top bins have
deals in them (a follow-up at ≥ 2,000 deals, or a study sampling hands the forecast rates ≥ .8).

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

   `tests/variants.test.ts` then expects `'no-trump-doubles-own-suit'` and `'no-trump-doubles-low'` to be
   `played` for Zeb and `refused` for Walt (the table's rule: a config the computer player refuses hands the
   chairs to one that plays it). With 10 in 0.5.0, `zebPlays` needs no `noTrumpDoubles` clause at all:
   map `'high'` → 9, `'own-suit'` → 8, `'low'` → 10.
4. **Version pin.** Zeb's `version` is the package version, so tables pinned to 0.4.1 refuse 0.5.0's moves
   until a player vote or a fresh table; that is the existing rule.
5. **Hints.** `bidding-hint.ts` gates on `noTrumpDoubles !== 'high'` for Walt's book; Zeb's hint path can use
   the same mapping as 1.

Nothing changes for Walt: his wasm takes 8 only under `contract: 'nello'`.

### The patch, sketched (not applied; `~/code/plunge-next` is another session's)

```ts
// src/players/walt/requests.ts — a declaration id per rule, so Zeb's path can carry 8.
export function zebDeclId(decl: Declaration | null, config: GameConfig): number | null {
  if (decl?.type === 'no-trump') return followMe[config.noTrumpDoubles];
  return waltDeclId(decl);                       // pips 0..6, doubles 7; nello and sevens stay null here
}
export function zebDeclarationOf(id: number, config: GameConfig): Declaration | null {
  if (id === 8 || id === 9 || id === 10) return followMe[config.noTrumpDoubles] === id ? { type: 'no-trump' } : null;
  return waltDeclarationOf(id);
}
/** The forecast's declarations under these rules: the pips, doubles, and the table's follow-me. */
const followMe = { high: 9, 'own-suit': 8, low: 10 } as const;   // the package's ids for the table's rule
export const zebDeclarations = (config: GameConfig) => [0, 1, 2, 3, 4, 5, 6, 7, followMe[config.noTrumpDoubles]];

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

1. **Follow me: doubles low** (Zeb): done, in 0.5.0 (above).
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

- `worktree-shaker-variants` (this branch): Zeb 0.5.0 with declarations 8 and 10, this file, wiki pages
  (`wiki/experiments/followme-doubles-suit-2026-11-02.md`, the hub section on `scenario-player`, a log
  fragment). Committed, not pushed. **`scripts/check --fast` GREEN at 13:15 CST on the merged diff**: fence,
  scenario-core 46, demon 21, zeb 41, py-scenario 243, py-walt 6 + 16 gates, py-oracle-era 415,
  py-tournament 123, py-lem 211, wiki, conflict-markers, reuse; forge unavailable (no CUDA).
- Issue **#255** `[gated] Zeb 0.5.0 …` is the heads-up for the Mayor and the ask list for Jason.
- Worker "lowdoubles": declaration 10, built on `worktree-agent-a0a330d3731c2c2bd` (`7342b51f`) and merged
  here; its worktree can be removed. The main checkout's `.venv` core was rebuilt from main's source after a
  misdirected `maturin develop` (it briefly carried declaration 10; 0..9 were unchanged throughout).
- Worker "calib": `zeb/scripts/forecast_calibration.py` and `scratch/followme/`; see its section.
- Worker "design" and "walt-survey": read-only; their reports are appended below.

## Next steps, in order

1. Read the calibration result; if 8 reads like 9, Zeb 0.5.0 is ready for Jason's publish and the Shaker
   change in "The exact interface" above.
2. Publish the calibration rows (`scratch/followme/`) to Hugging Face per the playbook, and cite the dataset
   from the experiment page.
3. Plunge/Splash declaring: the conditioned fiber (see design).
4. `scripts/check` GREEN, a `[gated]` draft PR (this touches `scenario/core` once 10 lands), then push.
