---
title: "Shaker's rule variants: what Walt and Zeb can truthfully play, and designs for the rest"
kind: topic
first_seen: 2026-11-02
last_updated: 2026-12-27
status: active
---

Shaker (the family app, `~/code/plunge-next`) seats only Walt and Zeb, and refuses a rule variant its
player cannot truthfully play. This page maps its twelve refused variants onto the core's rules tables. Zeb 0.5.0
(on main since 2026-12-27, not on npm) plays two of them: "follow me: doubles a suit" is declaration 8 and
"follow me: doubles low" is declaration 10. Sevens now has an evaluator in Zeb. Shaker integration remains open for
#257 (Plunge and Splash), #258 (Sevens), #259 (Nel-O). The survey is from 2026-11-02; check line numbers against
the code. The forecasts' calibration is [[followme-doubles-suit-2026-11-02]].

## The survey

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
| follow me, doubles a suit (`noTrumpDoubles: 'own-suit'`) | doubles / unpowered / normal order | **8** | **Zeb 0.5.0** |
| follow me, doubles low (`noTrumpDoubles: 'low'`) | none / unpowered / low | new id **10** | **Zeb 0.5.0** |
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

## The exact interface Shaker would call

Package: `@jasonyandell/zeb` **0.5.0** (until it is on npm, build it from `zeb/`: `npm run build`, then
`npm pack` for a tarball to install locally). The wasm surface is unchanged:
`forecast`, `play`, `analyze`, `version`, `netId`, plus `chooseBid`/`matchPrice` in JS.

Changes on Shaker's side (all in `src/players/`, none in the engine):

1. **Declaration mapping, Zeb only.** Where Zeb's requests are built (`zebPosition` in `zeb/zeb.ts` reads
   `requestOf(obs)` → `playRequestOf` → `waltDeclId`), map `{ type: 'no-trump' }` to **8** when
   `obs.config.noTrumpDoubles === 'own-suit'`, to 9 when `'high'`, to 10 when `'low'`. `playRequestOf` today returns null for any
   no-trump rule other than `'high'`; that guard is Walt's and must not fire for Zeb's path. The inverse
   mapping (`waltDeclarationOf(8)` → `{ type: 'no-trump' }`) is needed where a forecast row is matched to a
   legal declare action (`zebAuctionAction`, `auction-advice.ts`).
2. **Forecast request.** Pass `declarations: [0, 1, 2, 3, 4, 5, 6, 7, D]` with D = 8 under own-suit, 10 under
   low and 9 under high (the package default stays the nine straight ones). The `ZebSurvey.decl` recorded in receipts
   then carries that id.
3. **Capabilities.** Split Walt's straight-42 clause from Zeb's:

   ```ts
   // Walt (phone wasm): unchanged.
   export const straight42 = (c: GameConfig) => !c.plunge && !c.splash && c.sevens === 'off' && c.noTrumpDoubles === 'high';
   // Walt plays a person's own-suit Nel-O.
   export const waltNello = (c: GameConfig) => !nelloPossible(c) || c.nelloDoubles === 'own-suit';
   export const waltPlays = (c: GameConfig) => straight42(c) && waltNello(c);
   // Zeb 0.5.0: every follow-me rule; Nel-O still Walt's.
   export const zebPlays = (c: GameConfig) =>
     !c.plunge && !c.splash && c.sevens === 'off' && waltNello(c);
   ```

   `tests/variants.test.ts` then expects `'no-trump-doubles-own-suit'` and `'no-trump-doubles-low'` to be
   `played` for Zeb and `refused` for Walt (the table's rule: a config the computer player refuses hands the
   chairs to one that plays it).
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
// src/players/zeb/info.ts — capabilities as in item 3 above.
// tests/variants.test.ts — both follow-me variants: refused for Walt, played for Zeb; the gate test then
//   needs a per-player expectation instead of one shared `walt`/`zeb` verdict.
```

## Feasibility of the rest, cheapest first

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

## Walt's phone wasm, surveyed (read, not built)

The phone's wasm is the `walt/walt-player` crate at texas-42 commit `cb1ef3b2` ("Trim Nel-O preview sampling
budgets by about thirty percent"). `/Users/jason/code/texas-42` is on branch `walt-gran` and has no `walt-player`
directory; `walt-wasm` and `walt2-wasm` are Walt's exploratory level-1 and level-2 browser oracles (straight 42
only), not what the phone ships (`walt/MAP.md:151-154`). `main` differs from the shipped commit by one line in
`walt/walt-player/src/auction.rs`. Branch `codex/walt-portable` (`fd5ce00f`, on origin) has the crate but edits `lib.rs`
for an unreleased response ladder. Identity: the worker extracted the commit, recomputed the `walt-player-source-v2`
digest with `update-walt.py`'s algorithm, and it equals the manifest's `source_sha256`; the wasm in plunge-next
matches `wasm_sha256`. Read any file with `git -C ~/code/texas-42 show cb1ef3b2:<path>`.

**Crate and entry points.** Player id `walt-table-v2` at `src/lib.rs:13`. Exports `walt_in_prepare` (`lib.rs:315`),
`walt_call` (`:324`), `walt_out_ptr` (`:341`); imports only `walt_host.now_us` and `walt_host.checkpoint`
(`:302-306`); input cap 16,384 bytes; host `src/players/walt/phone/host.ts:16-49`. Rust entry `handle` at `:271`
(untagged enum of play, auction, auction_price, auction_merge), play to `decide` at `:120`. Both request structs deny
unknown fields (`:34-46`, `:73-95`); defaults worlds 40 (1..640), partner true, budget 14000 ms (100..20000) at
`:122`. Response `lib.rs:136-149`; Nel-O adds contract, declaration, inactive and review (`:144-149`). A run of the
shipped wasm:

```json
{"request":{"contract":"nello","decl":8,"bid":1,"bidder":0,"seat":0,
 "hand":[27,25,23,16,15,13,5],"plays":[],"seed":1},
 "worlds":8,"partner":false,"budget_ms":2000}

{"schema":"partnership-decision-v1","player_version":"walt-table-v2",
 "contract":"nello","declaration":"doubles-suit","inactive":2,
 "choice":16,"legal":[5,13,15,16,23,25,27],"leader":0,"points":[0,0],"trick":1,
 "route":"baseline","review":"inapplicable-nello",
 "evaluation":{"outer_worlds":8,"options":[[5,"0","1"],[13,"0","1"],[15,"0","1"],[16,"1","8"],"..."]}}
```

Probes: Nel-O with decl 9 or 7 returns "Nel-O requires doubles-suit and 1..9 marks"; straight with decl 8 returns
"invalid declaration, bid, or seat"; an unknown field or contract "splash" fails the untagged enum; asking the
sitting-out seat to move returns "not this seat's turn, or hand is complete".

**How Nel-O is implemented.** The three-handed trick is `walt/walt/src/solver/contract.rs`: the enum `:7-15`,
`trick_size` 3 at `:27-33`, `inactive` = declarer + 2 at `:21-26`, `actor` skips that seat at `:34-44`, `terminal`
at `:48-70` (any declarer trick win after the first trick sets; seven tricks makes; count never used), `sizes` at
`:71-84` fixes the inactive hand at seven hidden tiles, `winner` `:85-96`, `step` `:97-117`. Solver wiring:
`solver/mod.rs` `:725-732`, `:781-820`, `:924-953`, `:1824-1868`; wire adapter `solver/partnership_wire.rs:64-91,
101, 111-116, 157-160`. Wire id 8 maps to `Decl::DoublesSuit` at `solver/mod.rs:1783-1800` (wire ids 0-6 pips, 7
doubles-trump, 8 doubles-suit for Nel-O only, 9 no-trump; the internal `Decl::ALL` order differs, `rules/rules.rs:
178-186`). DoublesSuit semantics: `rules/rules.rs:111-122` (called, unpowered), `:163-175` (doubles ranked by pip),
`:145-161` (led context and tier).

What pins the declaration to 8: `walt-player/src/lib.rs:55`; `solver/partnership_wire.rs:69-72` (its straight id
list at `:72` is 0-7 and 9); an assert at `solver/mod.rs:350` (a failed assert traps the worker); `lib.rs:146`
hard-codes the label "doubles-suit"; the opt-in defender preview hard-codes DoublesSuit at
`walt-player/src/counterexample.rs:37` and ten sites in `solver/nello_counterexample.rs` (34, 100, 149, 179, 246,
309, 331, 397, 408, 433), its Root struct (`:22-29`) has no declaration field, and the app turns it on for every Nel-O
defender (`play.ts:96-103`); the Python referee gates the same way at `experiments/partnership/rules.py:81-83` (its
winner at `:26-37` already handles id 9 generically). Everything else is declaration-generic; every straight-only
fast path is off for Nel-O through `straight_fast_paths` (`mod.rs:343-345`).

| App setting | Rules | Rust today | To pass it in |
|---|---|---|---|
| own-suit | doubles their own suit, 6-6 high | DoublesSuit, id 8, shipped | nothing |
| high | doubles top of their own pip suit | NoTrump, id 9, algebra exists | relax the gates, the assert, and the preview |
| low | doubles bottom of their own pip suit | no variant | new variant plus the same relaxations |
| own-suit-inverted | doubles own suit, 0-0 high | no variant | new variant plus the same relaxations |

For doubles-high: edit `lib.rs:55`, `partnership_wire.rs:70`, `mod.rs:350`, guard the preview at `lib.rs:150, 161,
225`, add `rules.py:81-83` for native parity. For the two new variants the compiler enforces: `rules/decl.rs:10-15,
17-23, 26, 41-52, 58-65, 68-77, 90-105`; `rules/rules.rs:111-122, 163-175, 178-186` (TRICK_KEYS at `:85-107` builds
from `Decl::ALL`); `solver/mod.rs:1783-1800` for wire ids 10 and 11; `solver/motif.rs:121-128`,
`solver/compact_dice.rs:26-31`; tests pinning ten declarations at `walt-player/tests/nello.rs:42` and
`walt/tests/rules_exhaustive.rs:43-88`. Rank rules: doubles-low = rank 0 for doubles in the no-trump sets (every
non-double rank is a pip sum ≥ 1, matching BOTTOM in `suits.ts`); inverted = 6 − pip for doubles in the doubles-suit
sets (`suits.ts:67`). App-side switches: `src/players/walt/requests.ts:122-124, 126`, `src/players/walt/info.ts:18-22`;
Zeb's capability follows Walt's through `zeb/info.ts:8` and hands Nel-O play to Walt at `zeb/info.ts:17`,
`zeb/index.ts:61-67`.

**Auction and bid book.** Walt does not bid or declare Nel-O; he only plays a person's Nel-O
(`walt-player/src/auction.rs:14` lists the nine straight ids; the 3/4 threshold at `:108`; app side
`auction.ts:26-29, 33, 40-41`, `requests.ts:71, 77-82`). The bid book is bid-30 games over nine declarations and 130
catalogue deals and plays no part in Nel-O play. A person declares Nel-O after an ordinary marks bid
(`src/engine/game.ts:209-212`).

**Plunge, splash, sevens.** None in the crate (`Contract` has two cases; the request accepts only "nello").

**Build recipe.** Toolchain 1.95.0 (`walt/rust-toolchain.toml`), installed locally with `wasm32-unknown-unknown`.
From `walt/walt-player/README.md:137-145` and `/Users/jason/code/plunge/scripts/update-walt.py:82-84`, with cwd
`<repo>/walt`:

```
cargo build --locked --release --manifest-path walt/Cargo.toml -p walt-player --lib --no-default-features --features cpu-speedups --target wasm32-unknown-unknown
```

The importer clears RUSTFLAGS, sets the release profile (opt 3, thin lto, one codegen unit, overflow checks on, debug
off, strip debuginfo, panic unwind, no incremental), runs under a 295 s watchdog, checks the two imports and three
exports plus memory, and hashes the source as sha256 over sorted files (relative path, NUL, bytes, NUL; must be
committed). Its destination is hard-coded to the old app's `src/ai/phone`; plunge-next holds a byte-identical wasm and
manifest in `src/players/walt/phone/` with guards at `tests/players/phone.test.ts:55-56` and
`tests/boundaries.test.ts:46`. A new wasm changes Walt's version string; tables and records pin it. Validation for a
Nel-O change: `walt/NELLO-PLAYER.md:122-129` (`nello-check.mjs`, `check.mjs`). Not verified: no Rust build or test was
run; the "small change" claims come from reading.

## The hard variants, designed (not built)

**The picture.** Plunge and Splash already pose Zeb's own play problem, except for one public fact its sampler cannot
hold: the plunger was dealt at least 4 (Splash: 3) doubles. That fact is one saturating counter in the fiber's counting
DP. Sevens has no decisions at all. Its result is a function of the deal, so it needs an exact eight-class count, not
the planner. Nel-O is the real core change: a three-seat trick and a "declarer takes no trick" test. Walt's own solver
already shapes that as a `Contract` enum Zeb can port. The numbers come from a short exact-integer script, checked by
simulation, not from the arena.

| work | core change | hours | needed for the capability |
|---|---|---|---|
| Plunge/Splash play and the partner's declaration | yes: fiber, Rec | 8–12 | yes |
| Plunge/Splash bid (modeled partner) | no: package | 8–12 + runs | no |
| Sevens | no | 3–4 | yes |
| Nel-O | yes: Rec, rules, playout | 10–14 + runs | yes |

### C1. Plunge (4, 3, 2 marks) and Splash

**What the rule asks.** Bid: legal only with ≥4 doubles (Splash ≥3), bidding.ts:14-15. At 4 marks Plunge jumps to
`max(4, curMarks+1)` (bidding.ts:94); the 3- and 2-mark Plunge and Splash's 2 or 3 climb the ladder (bidding.ts:85,
98). Declare: the partner names trump (game.ts:407), pips or doubles only, no follow-me (game.ts:204-207). Lead: the
partner by default; the plunger under `plungeFirstLead: 'declarer'` (game.ts:430-435). Make: the team takes all seven
tricks; any defender trick sets (game.ts:329).

**Is `bid: 42` with `bidder` = the first leader the right play problem?** The rules, objective and opening are right.
The belief is not. Opening: `Position::new` starts at `Rec::opening(bidder)` (zeb/src/position.rs:95), so whoever is
sent as `bidder` leads trick one; sending the partner is safe: the utility reads only the team, `bt = bidder % 2`
(planner.rs:1317), settled at `banked[bt] >= bid` (planner.rs:969-983); the field net sees `(rules, seat, own, rec,
bid, bt)`, never the bidder's seat (planner.rs:1243); defenders minimize the same make probability. Declarations 0–7
are Plunge's legal set and Zeb plays all of them. Belief: every scenario is drawn from the fiber of unseen tiles under
voids alone (fiber.rs:173-187; planner.rs:598-601 and, under reading, 751). It does not know the plunger holds ≥4
doubles. A defender holding one double plans over worlds of which only 6.4% are lawful Plunges. That belief is wrong,
not just noisy. The declaration is evidence on the partner's hand; Zeb reads no declaration or auction today
(`auction: None`, position.rs:160). Leave it unread and say so.

**Shaker's mapping refuses these hands today.** Three changes in walt/requests.ts: `waltContractBid` (88-94) returns
42 for `plunge` and `splash`; `bidder` (134) becomes the first leader, `plungeFirstLead === 'partner' ?
partnerOf(declarer) : declarer` (pure in config and contract); a new field `floor: { seat: declarer, doubles: 4 | 3 }`
passed through `zebPosition` (zeb.ts:30-36) into `PositionRequest`.

**The floor, three ways.**

| option | exact? | cost | verdict |
|---|---|---|---|
| doubles counter in the counting DP | counts, enumeration, ranking and sampling | memo ×(m+1) ≤ 5 | do this |
| rejection over the uniform fiber | sampling only | 1/acceptance draws | test referee |
| conditioned `forecast` only | declaring only | n/a | not enough: play needs it |

Acceptance of a uniform world, by the doubles the viewer holds (the plunger takes 7 of the 21 unseen tiles):

| viewer's doubles | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Plunge: plunger holds ≥4 | 12.7% | 6.4% | 2.5% | 0.58% | n/a |
| Splash: holder has ≥3 | 42.8% | 29.9% | 18.2% | 8.8% | 2.6% |

A seat is dealt ≥4 doubles on 4.32% of hands, so 17.3% of deals hold a Plunge hand; ≥3 on 22.0%. At 0.58%, rejection
needs about 170 draws per kept world; affordable, but it breaks what the planner leans on: fiber size decides
enumeration (fiber.rs:252-256), an enumerated fiber is never floored (lib.rs:55-59), the no-completion check
(position.rs:133-136) would need its own loop. The DP keeps all three exact.

**The DP change**, in fiber.rs `Counts`: add `floor: Option<(j, mask, m)>` (hidden seat j must take at least m tiles
of `mask`); the memo key gains d in 0..=m, a saturating count of mask tiles given to j; the terminal case becomes
`c == [0,0,0] && d == m`; `ways`, `walk`, `unrank` and `sample` all read that one table, so draws, enumeration and the
zero check stay exact. m is the plunger's remaining need, k minus the doubles it has already played. Carry it in the
public record as `Rec.floor { seat, need }`, decrement it in `Rec::advance` (planner.rs:344) when that seat plays a
double, include it in Rec's hash, and hand it to every `Fiber::new` (`worlds_for`, `root_count`, the reading's draw,
`completions`). It applies to every viewer except the plunger, including the inner rungs. The Python referee
(`scenario/fiber.py`, `scenario/record.py`) takes the same change, for bit parity. `scenario/` is a coordinated
area, so open a `[gated]` draft PR first.

**Declaring (the partner).** Zeb's forecast, with the floor on the plunger and decls 0–7, plus two fixes. Plan at 42:
`forecast` plans for a 30 bid and reads the 42 tail off that plan (lib.rs:193, `TARGETS[0]`); a 30-plan may concede a
trick a 42-plan would fight for; give `forecast` a `target` and pass 42 (Shaker's declaring branch already compares
`pmake[bid − 30]` at 42 for non-points contracts, zeb.ts:44; the survey reuse at zeb.ts:76-77 must also key on the
floor and the target). Bidder leads: under `'declarer'` the declaring partner is not on lead, the root is the
plunger's modeled lead; `Position::new` refuses that root (position.rs:130-132) but the recursion already lets the
field move at any node (planner.rs:937-958); a forecast entry that starts `Inv::value` at the opening record,
skipping `action_values`, is small; not checked: whether `choice` or the margin tie assume the viewer is on move.

**Bidding Plunge: a one-rung modeled decision.** Zeb can play a Plunge table truthfully without ever bidding Plunge:
declining is a strategy, not a guess at a rule, and it is the book's advice outside desperation. The honest
construction, from the plunger's chair: (1) draw N worlds of the 21 unseen tiles (no floor needed, the plunger's hand
is known); (2) in each world the partner's declaration is Zeb's own declaring rule on the partner's information set
(the floored, 42-planned forecast of the partner's hand at M worlds, argmax over 0–7), one choice per partner
information set (the best trump per world would be strategy fusion); (3) the worlds split into cells by declaration;
plan each cell from the plunger's chair under that trump with the right first leader and read P(all 42); (4) P(Plunge
makes) is the cell-weighted sum. Cost N × 8 partner analyses: at N = M = 160, 1,280 analyses, about 140 times today's
nine-declaration survey (about 20 s on a phone), an arena or desk budget. Cheaper honest approximation: the same cells
with a partner proxy that reads only the partner's hand (e.g. call doubles when the partner holds ≥2 doubles, else its
longest pip suit counting the double), one survey; grade the proxy against step 2 by agreement on partner hands drawn
under the floor, the chance baseline being the modal declaration's share, not 1/8; the honest construction is the
referee for the proxy's P(make); N = 64 with M = 32 costs roughly 11 surveys.

**What the book says** (Winning 42, ch. 13; the rows "Plunge partner-declares leak" and "Desperation 84 alternative" in
wiki/sources/winning42-ch13-optional-variations.md): Plunge is "a desperation bid. The risk is not worth the reward
under any other circumstances"; it objects that the bid talks across the board; it offers a legal alternative (one
partner bids 84, the other raises, when the opponents are a hand from winning); it gives no hand-strength rule, its
rule is the score; its Splash is "three doubles and a 3-mark bid"; the information-leak claim is untested. So the bid
model's test against the book is a map of score states, and Zeb should plunge only where match equity is desperate.
If Plunge prices positive outside desperation, that is a finding about our arena's scope, not a verdict on the book.

**Match equity for a 4-mark call.** `markBidValue(v, a, b, nd, marks, p)` (match.js:135) already takes any number of
marks; V(a, b, d) is solved to `marksToWin` (match.js:100-133). Three changes: marks = the Plunge action's own value
(4, 5 over a 4-mark bid, or 2 or 3; today `floor(markCall / 42)` of an 84 behind the `maxBid < 84` gate, match.js:148,
230); p = the modeled-partner P(make), not `bestAt(allowed, 42)` from the plunger's own forecast (match.js:231), keeping
the plunger's own 84 call in the comparison (the book's alternative); auction odds: `take` (match.js:41-60) is fitted to
one-mark calls; over a 4-mark Plunge only a plain 5-mark raise can follow (a second Plunge is impossible), KEEP = 1 is
a stated assumption, not a fit.

**Measure before calling it truthful.** DP: floored counts equal brute force on small pools; on sampled fibers the
plunger's per-double marginals match rejection sampling within error; Rust and Python agree on floored positions.
Mapping: a Shaker property test that Zeb's legal sets and turn order equal the engine's, both lead options, every mark
form. Belief: duplicate Plunge deals with the plunger dealt ≥4 doubles, Zeb with and without the floor by set rate with
a 95% interval, baselines random legal defense and the unfloored incumbent. Declaring: the realized make rate of the
floored, 42-planned declaration against today's unfloored one and a uniform legal trump. Forecast: reliability of
P(make) at n160 and n512. Risk medium: the floor touches the sampler every decision uses, straight 42 must stay
bit-identical, a mistake is quiet. Hours: floor in Rust and Python with tests 5–7; Shaker mapping and request field 2;
declaring at 42 1–2; bidder-leads root 3–4; bid model 8–12 plus runs.

### C2. Sevens

**What the rule asks.** Declared on any marks bid when on, only by the forced bidder under `forced-only`
(game.ts:213-214). Every play, the lead included, must be a tile closest to seven pips (game.ts:225-230). The closest
tile wins; the strict `<` at game.ts:266 gives a tie to the tile played first. The bidder leads (game.ts:430-435) and
must win every trick personally; a trick to anyone else, partner included, sets (game.ts:347-353).

**The result is a function of the deal.** The bidder leads every trick until it loses one; each seat's t-th play has
the t-th smallest distance in its dealt hand, whichever equal tile it picks; the bidder plays first, so it takes trick
t exactly when its t-th distance is no larger than each other seat's; no choice anywhere changes the result. The book
says the same of Nel-O and Sevens together: "There is no strategy. It's simply the luck of the draw."

**Exact evaluator.** Make iff for every threshold x each other seat holds no more tiles of distance below x than the
bidder does. A DP over the eight distance classes (3, 7, 5, 5, 3, 3, 1, 1 tiles): state = the three hidden seats'
running counts (≤ 8³), multinomial weights in exact integers over 21!/(7!)³ deals, microseconds. Exact against 40,000
simulated deals with random tie choices:

| hand | exact | simulated |
|---|---|---|
| 4-4 4-1 3-3 3-1 2-2 6-1 6-3 | 0.4546 | 0.4548 |
| 6-2 5-3 6-1 3-3 2-2 2-1 5-1 | 0.6185 | 0.6168 |
| 4-3 4-2 5-2 4-0 6-3 5-3 6-6 | 0.4943 | 0.4946 |
| 6-1 6-2 5-5 6-0 3-0 6-3 5-3 | 0.6160 | 0.6167 |

Over 20,000 random hands: mean make chance 7.1%; P ≥ 0.5 on 5.6%; P ≥ 0.85 on 2.1%; P ≥ 0.95 on 0.89%. At Zeb's 0.85
cutoff Sevens is the call on about one hand in fifty.

**Does it fit `Rules`?** The winner fits (rank = 16 − distance in one led suit; `winner_offset` takes the first of
equals, rules.rs:136-151). Legality does not (the lead is forced too; `legal(hand, None)` returns the whole hand). The
objective does not (the planner's make is the team's, planner.rs:1317; Sevens sets on the partner's trick). With
nothing to plan, Sevens gets its own tiny evaluator and no `Rules` row; legality stays in Shaker's `sevensLegal`.

**Built in Zeb (#258).** `zeb/src/sevens.rs` counts labeled deals, retaining two counts because the third
is fixed by the prefix total. Only the final division rounds. JS `sevens(hand)` returns that probability;
`sevensForecast(hand)` gives the hand-only bidder declaration 11 with twelve zeros then p at 42.
The planner still accepts only 0–10. `zeb/tests/test_sevens.py` counts from the far end and checks
the WASM result exactly on the four hands above and 96 seeded hands, with 10,000 shuffled deals per hand.

**Remaining integration.** Shaker play: the first tile
of `obs.legal`, recorded as forced (every legal choice gives the same result). Shaker auction: the Sevens entry when
Sevens is legal for the seat; `chooseBid`'s hand-only scan reads each target alone from 42 down, so a zero-below-42
entry is read correctly; one more candidate at 42 in the declaring branch; P(Sevens) is exact under a uniform deal, so
the at-most-one-mark rule (zeb.ts:51) can lift here. Measure: the evaluator against seeded simulation on a 100-hand
panel; the tie theorem as a Shaker property test; calibration is exact by construction, the only bias is unmodeled
auction evidence. Rule note: the book's set rule says "one of the opponents must play a domino closer to seven";
Shaker sets on the partner too (game.ts:348); the evaluator follows Shaker (on one hand the opponents-only reading
moved P from 0.99907 to 0.99938), a flag is cheap. Risk low; hours 3–4.

### C3. Nel-O by Zeb

**What the rule asks.** Open Nel-O is a declaration on a marks bid of at least `nelloMinMarks` (game.ts:210); forced
Nel-O is a special bid by the stuck shaker (bidding.ts:104-108; game.ts:392-401). The declarer leads; the partner sits
out, its seven tiles dealt, hidden, never played (game.ts:398, 429; trick size 3 at game.ts:462); 21 tiles play in
seven tricks of three; the declarer is set the moment it wins a trick (game.ts:337-345), count does not matter.
Computers never call Nel-O today (`waltDeclarationOf` has no 8; Zeb's bid filter skips special bids), so Zeb's Nel-O
decisions are defending a person's Nel-O from two seats, plus hints for the person declaring.

**Doubles modes to suit tables.** own-suit → decl 8; high → decl 9; low → decl 10; own-suit-inverted → a new decl 11
(8 with doubles ranked 6 − high pip).

**What assumes four plays a trick.** `Rec` (planner.rs:268-364): `seat()` is `(leader + n) % 4`, `hand_size` divides
by 4, `finished()` waits for all 28 tiles, `advance` closes a trick on the fourth tile; the frontier playout repeats
these (planner.rs:1117-1170); `winner_offset` and `trick_points` take `[u8; 4]` (rules.rs:136-156); `Position::new`
replays in four-seat order (position.rs:95-126); the objective (bank at least `bid` of 42 points, planner.rs:969-983,
1171-1181) cannot say "the declarer takes nothing" and its 42 assumes all 28 tiles get banked. The fiber needs no
change: the sitter is the third hidden seat with seven tiles and no voids once `hand_size` reports 7. The field net is
pip-only, so Nel-O uses the modeled Walt rung.

**Smallest change: a `Contract`, not a flag on `Rules`.** Trick size and the end-of-hand test belong to the contract;
the suit algebra to the declaration. Walt's solver already draws that line (texas-42 `cb1ef3b`,
walt/walt/src/solver/contract.rs: `Contract::{Straight { bid }, Nello { declarer }}`, `inactive()`, `trick_size()`,
`actor()` skipping the sitter, `sizes()` giving the sitter 7, a count-free end test). Port it into scenario/core:
`Contract` beside `Rules`, carried by `Decision` and `Ctx`; Rec carries the sitter so `seat`, `advance`, `hand_size`,
`finished` skip it; `winner_offset`/`trick_points` take a slice; `settled`, `score`, `playout` call
`contract.terminal`; the maximizing side stays the declarer's team (do not flip make to the defenders at a trick
count, that would flip who maximizes); Nel-O exact ties use `Tie::Lowest` (planner.rs:494-496); `Position::new` takes
the contract, refuses the sitter as viewer, allows 8–11 under Nel-O only; Shaker already sends `contract: 'nello'`
(requests.ts:133), drop the refusal at zeb.ts:32; the same change in the Python referee; gated.

**Measure.** Rust and Python agree on Nel-O positions in all four modes; on random Nel-O hands replayed in Shaker, Zeb's
legal set equals the engine's at every play in every mode; own-suit strength: Zeb defenders against Walt defenders over
duplicate deals with a fixed declarer, by set rate with a 95% interval (Walt the incumbent, random legal defense the
floor); the other three modes: baselines random legal defense and Zeb at n512; hints: the declarer's P(make) against
realized results, baseline the base make rate. Risk medium (Rec sits under every decision). Hours 10–14 plus runs.

### Shaker `capabilities(config)` clauses

Today `zebPlays = c => straight42(c) && (!nelloPossible(c) || WALT_INFO.capabilities(c))`. Each landing turns one
clause true:

```ts
const zebPlunge = (c: GameConfig) => !c.plunge || (FLOOR && (c.plungeFirstLead === 'partner' || FIELD_ROOT));
const zebSplash = (c: GameConfig) => !c.splash || (FLOOR && (c.plungeFirstLead === 'partner' || FIELD_ROOT));
const zebSevens = (c: GameConfig) => c.sevens === 'off' || SEVENS;
// own-suit and high with the Contract; low after decl 10; own-suit-inverted after decl 11
const zebNello = (c: GameConfig) => !nelloPossible(c) || NELLO_MODES.has(c.nelloDoubles);
export const zebPlays = (c: GameConfig) =>
  zebFollowMe(c) && zebPlunge(c) && zebSplash(c) && zebSevens(c) && zebNello(c);
```

Every `plungeMarks` and `splashMarks` form shares the same play; Zeb may decline to bid them. Once Nel-O lands,
`ZEB_INFO.decider` stops handing play to Walt. A table that seats Walt still refuses all of these.

### Unknowns

The cheap partner proxy's accuracy is unmeasured. Whether `choice` and the margin tie assume the viewer is on move is
not checked. The declaration and the auction stay unread as evidence on hands, as everywhere in Zeb. The field net was
fit to straight hands; in Plunge it models seats whose trump was chosen blind, and reading weighs plays by that net:
measure Plunge with reading on and off.

Issues filed for these: #257 (Plunge/Splash), #258 (Sevens), #259 (Nel-O by Zeb, and Walt's wasm taking a table id).

## Links

[[scenario-player]] · [[followme-doubles-suit-2026-11-02]] · [[strategy-fusion-fence]]
