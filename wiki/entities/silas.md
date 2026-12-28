---
title: Silas — a typed relational language over the worlds a seat cannot tell apart
kind: entity
first_seen: 2026-10-12
last_updated: 2026-10-14
status: active
---

## What it is

`silas/` is a standalone Rust crate: a small typed relational language for Texas 42. A
**query** binds roles (chairs, dominoes, contexts) and returns the answer tuples that
hold in each hidden world consistent with what a seat knows; a **pattern** is one
conjunctive case of a query, and cases combine by union. A **belief** is an exact
weighted set of those worlds; a query summarized over it gives exact event probabilities
and per-answer masses, and conditioning on a query gives the posterior. A **policy** is
a function of the frame, the viewer's information alone: a rule that reads a hidden hand
does not compile, and the same frame always gets the same decision. Comparing two
queries returns the first concrete world where they differ. Grammar, semantics,
predicate table and examples: `silas/README.md`, `silas/examples/`.

A **frame** is one record: the contract (declarer, bid, declaration), the viewer, its
dealt hand and the plays; everything else (seats of the plays, leader, trick, voids,
score, the viewer's kernel) is derived by one replay. Silas owns the game's nouns, the
language and every derived rule. A rules engine supplies only one declaration's four
tables through `Declaration` (led context, follow sets, trick key, count); Silas reads
them into a `Physics` value whose identity is a content hash of the tables, and computes
legality, trick winner and points, the trump and the fiber of hidden worlds itself, so
`Exact` rests on Silas's code alone. `silas::reference::Straight42` is the spec-faithful
reference (nine straight declarations); off-suit plays tie at the bottom of the trick
key, as texas-42's Lean `Declaration.key` defines.

## On Zeb's rules

`scenario/core` (feature `silas`, off by default) carries `ZebPhysics`, a table provider:
one of Zeb's ten declarations (`Rules`) as a Silas `Declaration`. The numbering is shared
and mapped explicitly: tile id = domino index (triangular), Zeb's led suit k = context
`q{k}` with 7 = `q*`, seat s = `S{s}`. Names are `zeb/P0`..`zeb/P6`, `zeb/DT`, `zeb/DS`
(doubles as their own suit), `zeb/NT`; on the nine shared declarations Zeb's tables are
the reference's, so the two physics have one identity. `scenario/core/tests/silas_physics.rs`
holds Zeb's own `legal`, `winner_offset`, `trick_points` and `Fiber` (the code its planner
runs) to Silas's derivations, and Silas's to `Straight42` (tables exhaustively; legal
plays, whole random hands and fibers seeded), and holds `DS` to its facts (no trump);
no disagreement was found. Zeb's default build is byte-identical with the feature off.
The `scenario_core` wheel carries the Silas classes (`SilasQuery`, `SilasPolicy`,
`SilasBelief`, `SilasSummary`, `SilasAuthority`, `silas_compare`); `scenario/silas.py`
builds a `SilasFrame` from Zeb's `Situation` (the bidder, the bid and the plays) and
checks Silas's reading of that record against Zeb's `Record`. Float weights enter only through
`SilasBelief.from_worlds`, labeled `sampled(n, seed)` or `exact_given(model_id)`; summaries
come back as `fractions.Fraction` (`scenario/tests/test_silas.py`: the 84 hand at 33/95,
`exact`, through Python).

## Numbers

Silas never computes in floating point. A float enters only through
`Weight::from_f32_exact` / `from_f64_exact`, which return the dyadic rational the float
denotes, bit for bit; every weight after that is an exact rational. Every belief and
summary carries an **authority**, a provenance lattice: the set of pinned models whose
weights entered it and the set of samples it was drawn from. Neither is `exact`; the
meet of two authorities is the union of each (total, never upgrades; a model's identity
survives a sample, which it once did not). Comparisons are three-valued (better, worse,
indistinguishable) against an explicit band, return the meet, and an exact pair's band
must be zero.

`Belief::uniform_resolving` answers questions about a few named tiles at the root
without enumerating the hand: one point per placement of the named tiles, weighted by
its exact number of completions; any read of an unnamed tile is refused. The book's 84
hand (p. 113: the bidder holds 5-5 5-4 5-2 5-0 4-4 4-2 2-2, fives trump) gives "an
opponent holds the 6-5 with another five" at exactly 33/95, `Exact`, over a root of
399,072,960 worlds ([[book-study-2026-10-12]]).

## Constructing worlds (2026-10-14)

`WorldSpace` prepares the uniform legal fiber of a fixed frame conditioned on a
query having an answer. The evaluator resolves the ownership reads; disjoint
ownership cells carry reusable residual allocation tables. Checked `unrank` and
integer-rejection `sample` return complete worlds, each verified by frame membership
and the original query. Multiple witnesses do not multiply a world's mass. An empty
count is proved impossible; work/cell exhaustion refuses the computation.
`Physics::prepare_worlds` exposes the unconditioned count/unrank table.

`OpeningSpace` also varies the viewer's hand, under a fixed legal auction and
declaration. It admits a checked standard-predicate fragment using `holds` for all
four hands, together with tile and fixed public facts; hand-sensitive viewer and
custom predicates are refused. It constructs a legal opening frame with each deal,
not an invented history. This is a bounded opening fragment of gap 6, not a general
deal-view frame. Neither constructor accepts a policy-weighted belief or evidence.

`silas construct QUERY --hand ID` or `--opening --declaration D` emits a JSON receipt:
query identity, exact counts, seed/RNG or rank, auction, viewer, dealt tiles, plays
and remaining hands. A finite collection of draws is still a sample. The API,
fragment boundary, proof of the sampling law, and commands are in
`silas/README.md` § Constructing worlds. Source and validation map:
[[silas-world-constructor-2026-10-14]].

## The book, rule by rule

The book's rules are Silas policies twice over (2026-10-13). The 21 rule gates of
[[book-study-2026-10-12]] are encoded in `silas/examples/book/gates/`, tested in
`silas/tests/book.rs` and pinned by `silas/tests/book_snapshot.rs` (every point of the eight
narrated deals and of 1,600 random deals): they are the record of what that study priced,
and the published re-price reads them. On the book's own positions at least 10 of those
gates part from the book (#123); a formal reading of the whole book (a private catalog of
every rule and worked play, by id) lists every such mis-encoding.

The rules **as the book means them** are eighteen policies in `silas/examples/book/`,
named by what they say, each header giving its catalog ids, hands and pages, the rule in
our words, how it differs from the gate it replaces, its gaps, and where the book
contradicts itself. `silas/tests/book_rules.rs` asks each at the book's own positions
(`hands.json`, all four seatings): the book's tile is allowed where it plays the rule, the
rule is silent where it declines, and every catalogued mis-encoding has a test, named by
its id, that the gate fails and the rule passes.

| rule | replaces | what it says, in short | gaps |
|---|---|---|---|
| `first-lead` | C10, C12a, C12b | trump first (any of the top sequence); two trumps: the straight off; double-up odds; one off is a permission, never in an 84 | — |
| `bidders-plan` | C1a, C11 | draw with the top trump; the donation lead; bare offs at once while a trump can win back; else winners first, the off's double next-to-last | knowledge (#132) |
| `crisis` | C14, C21 | a trump the bidder cannot draw: the 6-5 bait, a count double, away from the trump holder's suit, its suit the most out | likelihood |
| `donate-when-safe` | C1b, C3 | count, biggest first, on a trick provably the side's; the last seat's donation; none on a trick that can be lost | — |
| `partner-leads` | C9, C23 | a double or a walker; then no count, a five, a six; never trump | likelihood |
| `partner-plays-the-top-trump` | C2 | the worked hand's play (the book's p. 25 reading disagrees) | — |
| `pounce` | C7 | count only on a trick the setters may take (a tile that follows can beat it; a ruff does not count), while able to follow; the double first; no count on a lost trick | — |
| `protect-the-count` | C8, C13b | no count on the bidder's master lead, the top trump too; not in a trump set | — |
| `shed-for-a-void` | C13a | a lone tile, never a double, a winner or a count tile's last guard; on any throw with no count to give, a tile he need not keep, then the guard; points bids only | — |
| `low-from-a-pair` | C13c | as the gate, and the 84 form with count; the spare of a pair whose other suit is held goes, the pair stays (Hand 29, 2026-10-14) | — |
| `setter-leads` | C15, C13d | a double when one point sets; the count that sets; count calling for more; think twice at 35; a low tile that calls for a five and no ten last (Hand 27, 2026-10-14) | — |
| `trump-set` | C22 | the bidder's partner void too; the big doubles; feed a holder who may yet trump; lead high | a belief (closest fact) |
| `dead-double` | new | throw a double no live tile can lead to, on a trick you cannot take, never the 5-5; the bidder cashes one while a setter holds trump | likelihood (a decoy) |
| `helper-stretch` | new | win low with the second tile and keep the double; the bidder wins a trump lead a setter is taking whose loss sets the bid (#245) | — |
| `follow-low` | new | following trump with no way to take it and no count among the trumps, the lowest; the partner likewise in any suit | — |
| `take-the-trick` | new | take the other side's trick with the lowest tile that does: last, following or trumping; void, the lowest trump that beats it; the trump-set holder last trumps only count | — |
| `follow-with-the-off` | new | the bidder following a suit he cannot win plays the off his double does not protect; one that is count, only while his partner is taking the trick | — |
| `defend-the-84` | new | against an 84 (or no trump, keeping count): keep doubles with tiles out, pairs with targets and, once a double is played, a tile that takes a target alone; throw what wins nothing, then a guard, then a pair tile, a double or a top tile last; of two pairs or two doubles, the one with fewer tiles to watch for first | likelihood |

The prelude (`silas/lib/book.silas`) grew the concepts these rules share: the safe trick,
the trick the partner may still take, no setter can hold a trump, the dead double, a count
tile's last guard, the off a double protects and the bare off, a bid of marks, the lead
whose count sets (six literal sums against `to-set`, which closes the aggregate gap for one
called tile), the bidder's crisis, and the 84 defender's watch list, pair targets and the
tiles that guard a pair. Three passages contradict a worked hand (keeping the last trump,
the 6-5 off first, the partner's top trump); each rule encodes the worked hand and records
both. The gaps left, per rule, are in `silas/GAPS.md`: another seat's knowledge now blocks
only the donation lead, since the partner's own knowledge is the viewer's. Beside the
policies, queries state the frame facts the book narrates, checked on its hands
(`silas/tests/book_queries.rs`): what an off can lose and which side its double protects,
what an 84's defender watches for, when a hand is settled. All eighteen are priced under
Zeb on the pour ([[book-study-2026-10-12]]); the defence of the 84 never fires at bid 30.

## The book, second batch (2026-10-13)

Of the 86 rows of the private catalog that Silas could already say and no file had written
down, the batch encoded 71: what an off risks and which side its double protects (7), the
odds and narrated certainties (11), the bidder's plan and claims (8), follow low (8), take
the trick (4), follow with the off (2), the setter's throwaways (11), the defence of the 84
(11), plays the earlier rules already read (5), and the laws of play (4). Three more are
recorded where the book breaks its own stated rule, and twelve were left, each with the
reason (a policy likelihood for a reading, a play-out for a set rate, a frequency over a
fresh deal, or a narrated play the book gives no condition for). Each was read in the
reviewed transcription, written with its anchor and the book's condition in our words, and
asked at the book's own positions: every new rule fires on the book's hands and allows the
book's tile there, at all four seatings, except where the book breaks its own stated rule,
which each header records.

Two earlier rules were read again against the book's hands and repaired: the pounce
counted the partner's possible ruff (Hands 30 and 31 throw a plain tile on the bidder's
partner's double; S-0079-b), and the bidder's plan dumped an off without counting the off's
own count (Hand 24 leads the 5-1, not the 6-4). New odds: three trumps out all in one hand
3/38, an opponent 1/19; Hand 33's "you know" is 17/22; Hand 34's second way to set the 84
is a holding in 563/855 of the bidder's worlds (either way 92101/116280, the defender still
to guess right); the "only way" claims of Hands 16 and 34 are exact (1/15 and 2/15), the
set falling in exactly those deals under double-dummy play. Every new file was checked for
copied prose (7-word runs against the transcription) before commit.

## The engineering pass (2026-10-13)

A peer review through a Lean lens (`scratch/silas-lean/REVIEW.md`, unpublished) found the
query core sound and three structural defects, none yet a wrong number: a policy carried
modes across calls, so one frame could get two decisions; `Exact` rested on a physics's
own fiber methods and a string identity; and a frame had two constructors with two
meanings of `played` and `shown-void`. The pass fixed all three, gave the contract its
kind, stake and declaration (`(bid 84)`, `(stake 2)`), made authority a lattice, made
`trick-number` undefined once the hand is over, and wrote the denotational semantics into
the README (Kleene atoms, `some`/`none`, injective assignment with Bell-number
completeness, existential projection, the admissibility of `uniform_resolving`). For
working with it: `(define ...)` and `(include book)`, the `silas` command (`eval` with
witnesses and the allowed set, `query`, `fmt`, `check`), errors with line, column and
caret, `CompiledPolicy::allowed` (and `SilasPolicy.allowed` in Python).

## Short forms and diagnostics (2026-10-13)

Silas stays an s-expression language with a small exact core; the short forms are
tree-to-tree rewrites read away before the core reader, like `define`. Roles take their
sorts from the slots they fill, and a query may omit `(roles ...)` (its roles are the free
names in order of first use), `(out)` and a lone `(pattern ...)`; `and`, `or` and `not` of
any clause rewrite by Kleene's De Morgan laws (`(or a b)` is `(none (roles) (not a) (not
b))`); a rule says `(rule r (play x) clause ...)`; the fallback may go unsaid. Every book
rule, the prelude and the odds were rewritten (1,380 lines out, 927 in); the 2026-10-12
gates keep their explicit forms. `tests/core_pins.rs` pins each file's core from before
the rewrite, and every pin held. texas-42's Scheme/Fix had no shorthand to bring over
(every copy of its reader takes only the full form). For rules that silently never fire:
warnings read off the core (`check`; an unbound role under a negation, distinct roles
equated, more roles than values, a clause with its negation, an answer never asked to be
playable) and the funnel (`silas coverage`, and `eval`'s "stops at"): each pattern's
clauses in source order, counting where it stops over the book's lines and random deals.
The crate's files raise one warning (a redundant clause in `crisis`); coverage shows the
trump-set ruffs never fire in random play (3,000 deals, 84,205 frames: 29 reach the ruff,
one holds a trump) nor in the book's hands (no narrated position applies them), while
the feed fires 3 times and the lead 41: rare, not mis-guarded (#141). Since 2026-12-27 a
lone trump ruffs too, and they fire twice there ([[lone-trump-set-2026-12-27]]).

## Speed (2026-10-13)

Silas counts a fiber without enumerating it. The c12 odds query (352/969 over 399,072,960
worlds) takes 2.2 ms, against 450 ms for an exact int32 brute force on MPS and 210 ms on 18
CPU threads, so the GPU is not a lever for Silas. What the time had gone to was CPU defects:
the count table rebuilt in full on every call, now built over reachable states (per call
6.6 → 0.6 µs); allocation in clause evaluation (a re-price call 12 → 4.5 µs); and the debug
test profile, now opt-level 1 (the slowest binaries killed at 300 s → 34 s for the suite).
BigRational is under 1% of every profile. The one route that could make a GPU worth revisiting
is compiling guards to bitmask operations, a language-design question.

Collapsing equivalent hidden tiles is not a speed lever: worlds never compress ([[endgame-equivalence-census]]). Pruning interchangeable plays inside one fully specified search is a different operation (§ The double-dummy reference).

## The double-dummy reference

`silas::ClairvoyantSolver` (2026-10-13; renamed and gated behind the non-default `clairvoyant` feature by the [[strategy-fusion-fence]]) is an exact perfect-information solver over any `Physics`:
integer fail-soft alpha-beta with a transposition table at each trick's start, holding
proven bounds on points still to come. The table fixes tile ownership, so the remaining
pool, leader and declaring side are an exact 31-bit key; moving a tile to another hand
clears the table. Equal-count tiles with identical suit behavior and identical rank
comparisons against every tile outside their hand are interchangeable, so the search
keeps one branch; the forced last trick is resolved directly. Independent solvers share
precomputed rules through `fresh()`. Exact margins bisect the remaining-point
interval through null-window queries, reusing the bounds until they meet. It values
every legal move at a fully specified position under two objectives, the declaring side's points margin and make-or-set
against the bid (a null-window search). It **sees all four hands**: a reference, never a
player ([[the-wall]]). It explains a book move only where the book argues from a known
position; elsewhere it bounds what a real seat can achieve. The original 2026-10-13 measurement
was median 1.7 ms per full deal (worst 29 ms over 900 random deals). It agrees with an unpruned
exhaustive search on sampled endings, with an unpruned memoized search of whole game
trees (Hand 28 in the tests; 40 random deals and Hands 34 and 35 in a one-off check),
and under seat rotation. The forge oracle could not referee it on this machine: on MPS
(torch 2.11, macOS 26.5) `torch.sort` and `torch.unique` on int64 lose the high bits of
forge's packed states, so forge's enumeration collapses after two plies.

`clairvoyant_grade_line` grades a line play by play; `silas/examples/book/clairvoyant_grade.rs` grades the
narrated lines of Hands 28–35 in under a second. Of 124 narrated plays with a choice, 21
fall short of the best double-dummy margin and 4 change make-or-set: the bidder's 3-1
lead to trick three of Hand 28 (any of 5-0, 6-1, 6-6 keeps all 42; the 3-1 sets him),
the bidder's opening 5-5 in Hand 34 and the left opponent's 4-3 that hands the 84 back
at trick five, and the bidder's opening 4-4 in Hand 35. Each of those is a bidder or
defender choosing without seeing the hands, so a short grade is a question for the
book's reasoning, not a verdict on it. Hand 33's narrated line breaks follow-suit at
trick six and is graded to there.

## Solved outcomes

The book's claims of certainty (the tournament lay-down rule, "cannot be set") are about
what one player can guarantee without seeing the hidden hands. They are not about
best play by everyone in one world. Three predicates, and a fenced fourth, (2026-10-13, `silas/README.md`
§ Solved outcomes) state them:

- `(lay-down)`: one fixed order of the viewer's tiles wins every trick left, in every world
  and against every play of the other three seats.
- `(certain-make)` and `(certain-set)`: the viewer, choosing from his frame alone, forces his
  side's goal against every play of the other three, his partner's included.
- `(clairvoyant-dd-make)`: the per-world double-dummy outcome, an upper bound on any such
  guarantee; behind the `clairvoyant` feature, refused in a policy at the [[strategy-fusion-fence]].

The first three answer exactly or are refused. A lay-down proves the goal; one
double-dummy counterexample among 10,000 worlds refutes it. Otherwise an and-or search
over the viewer's frames decides it, since every play is public and his information
state is the frame. `tests/outcome.rs` holds them to brute force.

Results:

- Hands 21 and 22 lay down and are certain at every seating. The four-fives 84 of Hand 34
  is refuted at once.
- The book's lay-down shape is sufficient, not necessary.
- Hand 32's claim is of tricks, made already set.
- Hand 26 at the position after trick 2 (all seven trumps played, 17 banked, the bidder to
  lead 3-3 1-1 5-5 2-2 5-2, the other 15 tiles dealt five each in any of 756,756 ways):
  double dummy makes the 35 in every world, but the bidder alone cannot force the make.
  The private adjudication's setting deal (A13) is one of those worlds, not an earlier
  fork: the partner keeps the 3-2 to the last trick and the bidder, seeing all four hands,
  scores 31; double-dummy play has him shed it for 36. The book's "cannot be set" is the
  bound's (#143).

What the partnership can force together with a partner of his own information is open
(`silas/GAPS.md`, 8).

## The match and field-free comparison

The book's cross-game rules (bid only enough; one mark from the game, bid 42 not 84;
the 84 hand; keep the setters honest) compare contracts and policies under a scoring and
a match score. `silas/docs/cross-game.md` sorts the 140 rows of the private coverage
study that cite #130 into seven clusters and plans five slices. Slice 1 (2026-10-13,
`silas/README.md` § The match) is the frame and the comparisons that need no deal:

- **The frame.** Points to 250 (the book's game) and marks to seven (the tournament's),
  the hand's `Outcome`, and `Contract::settle`: under marks the award, under points the
  book's rule (made, each side scores what it took; set, the setters score the bid plus
  their points). The book's "they get 84" for a set 84 is the other `SetReading`; the
  two part only on a set marks bid under points, where a set 42 pays exactly 42, one
  under the floor of 43 every set points bid clears. A `MatchState` keeps its winner,
  since a tie at 250 goes to the deciding hand's bidder.
- **The value.** A match-win value is one on won states, zero on lost ones, and between
  never rises with the other side's score nor falls with its own; Silas checks a table
  and refuses one without those properties. The score-grid programme builds one from a
  hand-outcome model, `exact_given` that model.
- **`dominates`.** Two contracts compared over the hand's 43 outcomes from every state of
  a frame, under both readings, by marks, points or the match-win order (at least as good
  under every value). Exact, with a counterexample when it fails. Needing the last mark,
  42 dominates 84 under marks and, within 42 of 250, under points (S-0170-a, S-0089-b);
  two marks out it does not; a lower point bid dominates a higher one under both
  scorings (the contract half of "bid only enough"). In linear marks the 84 is a belief,
  better exactly when the make is likelier than not.

That closes the scoring definitions (cluster F), states the three dominance rows of
cluster B and the contract half of cluster A, and re-tags the fourteen 84 play rules
(cluster G) to the gaps that hold them.

Slice 2 (2026-10-13, `silas/README.md` § The auction; its choices are
`silas/docs/cross-game.md` § 4, Slice 2 as built) is the bid action:

- **The auction in the record.** Each seat's call, under an `AuctionConfig` (the marks
  cap, the forced bid), legal by construction; the contract is derived from the
  auction, never given. Legality is held to the arena's and the TypeScript engine's on
  all 834 legal prefixes of an auction (five marks included since #142, which found
  the engine refusing it). A hand known only by its contract gets the
  shortest auction its declarer wins.
- **Bidding and declaring in policies.** `(bidding ...)` and `(declaring ...)` rules
  read an auction frame (the hand, the auction so far, the match state, the
  declarations offered); predicates carry a phase, so a bid rule cannot read the play.
- **The bid book as policies** (`silas/examples/book/bidding/`). `bid-only-enough` is
  the arena's `HeuristicBidder`, exactly: call for call on the arena's own auctions and
  on all 1,184,040 hands, bid and declaration. `risk-budget` is the book's count of
  what is at risk as one reading; over all hands its opening call is exact: 54.7% pass
  (the book's "about half"), and 61.5% of its bids are the book's reasoned 30, 31, 35
  and 36. On the study's 30 bid-book hands it makes the book's call on 18 and agrees
  on bid or pass on 22, below always bidding's 23 ([[book-study-2026-10-12]]: Zeb's
  forecast, 25).
- **Cost.** Literal-only numbers made a bid level a rule and a points bound an
  enumeration: the reading cost 150 µs a hand on one core. The aggregate (below) took it
  to 20 µs.

What remains, a deal measure under a named field and the arena's paired ledgers, is
`silas/GAPS.md` gap 2; reading a bid as evidence about the hand (#134) is built (§ The
bid as evidence).

## The aggregate (2026-10-13)

Silas compares sizes and sums (gap 5, #135; `silas/README.md` § Semantics): `(card (roles
...) clause ...)` counts the bindings that satisfy a body, `(points (roles d) clause ...)`
sums their count points, `(+ ...)` adds, and the core's one comparison is `(<= a b)`, with
`<`, `>=`, `>`, `=` and `/=` as short forms. Numbers stay literal-only: nothing binds one,
and a definition's `(number n)` parameter takes the bound. The three-valued semantics is
intervals: a binding whose body is undefined may or may not count, so an aggregate is `[s,
s + u]`, and a comparison is true or false only when every completion agrees. That makes
`some` and `none` the thresholds `card ≥ 1` and `card = 0` in all three values, and makes
an aggregate decided wherever its body is: always over the viewer's own hand, and in each
world over a hidden one, where a belief gives its law. An aggregate is counted once per
decision, even across a policy section's rules, since its value is a function of its text
and the roles it names.

The bid rules were rewritten with it (`suit-at-least`, `exposes-at-most`, `risk-at-most`;
`bid-only-enough` declares by two rules instead of sixteen), and every call and
declaration of the three bidding policies is pinned equal to the old encodings' on all
1,184,040 hands. One core decides the opening in 7.5 µs (13), `risk-budget` in 20 µs (150)
and the arena declaration in 92 µs (210). The crisis rule now keeps only the double whose
suit has the most tiles out (the prelude's `more-out`). Still statable but unwritten: the
84 watch list's double with more out, and C15's sum over several called tiles.

## The bid as evidence (2026-10-13)

A seat that has heard the calls reads them (#134; #128 for the auction; `silas/README.md`
§ The record as evidence): given a bidding policy for each read seat, the belief keeps
exactly the worlds in which every read seat's policy, from its own hand, makes its call
and, for the declarer, its declaration. A policy is deterministic, so each world weighs
zero or one, and whether it is kept depends seat by seat on that seat's hand alone: Silas
runs each read seat's policy once over every hand it could hold (at most 116,280) and
counts the worlds whose read hands all agree, by placement of the tiles the query reads,
never sampling. The number is `exact_given` the policies (one model per seat: its name and
a digest of its identity, the match state, the declarations offered), since another
policy is another number. It is held to brute force over every world of small frames.

From the opening, three seats read under `bid-only-enough` take about a second on 18
cores. C12B's condition, 194/285 from the bidder's hand, moves to 69.4% when the three
passes after his 30 are read as `bid-only-enough`'s and to 67.0% as `risk-budget`'s: the
auction moves it a point either way. In Hand 29 the partner reading the bidder's 30 in
fours puts the 4-4 in his hand at 6,003/8,669 against 1/3. `silas query ... --auction
... --read ...` asks it at the command line. What it cannot yet ask: a reading inside a
policy's guard, and a seat mid-auction (`silas/GAPS.md` 1 and 4).

**A seat's hand law (2026-10-16).** A question of one read seat's whole hand is asked of
his hand law (`Belief::hand_law`, `--law ROLE`; `silas/README.md` § A seat's hand law): a
belief whose points are his agreeing hands, each weighed by its completions, so it never
meets the cap. pp. 53–54 (W42-p054-a), Hands 33 and 32 read from the left setter as
`risk-budget` makes the call: the 35 in fours is two offs 1,587/1,751 (77/646 unread),
the 36 in blanks one off certainly. p. 54's losing 31 (W42-p054-b) under an auction of
ours: a double 2,441/2,584 to 24,033/24,989 read as `bid-only-enough`, to 1 as
`risk-budget`. Each number is `exact_given` the policy; the book's own bidders are among
the agreeing hands.

## The plays as evidence (2026-10-13)

The same reading for the play (#128; `silas/README.md` § The record as evidence): each read
seat's past plays are checked against its play policy at its own frame of the time, built
from its hand in the world and the record before the play. The weight is still a product of
per-seat functions of each seat's hand, so the counting is the bid's; `tests/play_reading.rs`
holds it to brute force over every world of small frames. A play policy allows a set, so
the likelihood is a stated choice: **consistent** by default (one when every read play is
allowed, else zero: an event, the posterior a count, a policy that allows everything no
evidence), **uniform** on request (`1/|allowed|`: the seat picks at random within its set,
an extra hypothesis under which even a random player is evidence). The labels differ (`S3
plays within protect-the-count#…`, `… plays uniformly within …`). A play the fallback
decides is silence. Calls and plays of one seat are read from the one hand.

The book's readings, each beside the uniform deal's ([[w42]]): in Hand 31 the left
setter's "you know the bidder holds both trumps" at trick six (S-0140-e) is 2/15 from his
seat and 1 with the right setter's count trump at trick one read under `protect-the-count`;
the bidder's two readings after trick one (S-0138-e) go 5/22 → 1 and 5/8 → 1; the
partner's top trump in Hand 30 stays 26/57 under the worked hand's sender and goes to 1
under p. 25's; the bait (C21) read under `crisis` is 91/167, not the book's certainty
(1549/1777 under the uniform likelihood). A reading costs 40 ms on average at the book's
positions with three seats read (18 cores; 1.3 s at worst, in trick one), so cost is not
the obstacle.

**A guard that reads (#128, 2026-10-14).** A rule now acts on a reading through
`ReadingPredicate`, a viewer atom `(name)` the host registers. It holds when the named
reading (chairs counted from the bidder, their play policies, a likelihood) puts an event at
a probability of at least a literal bound. It is still a function of the frame, because the
reading is; the viewer's own chair is dropped; an impossible record leaves it undefined; its
answer is remembered by record. The reading's models are in the predicate's version, so a
policy's identity changes with them. `silas/tests/guard_reading.rs` holds a rule that leads
trump into the left setter to firing at Hand 31 trick 2 exactly where the right setter's 3-2,
read under `protect-the-count`, makes it certain (5/22 unread), at every seating. A reading
can now be written in a policy file too (#162): `(reading name (read chair policy) ...
clause ...)`, the reader found by name, compiled with `compile_reading`.
`examples/book/crisis-read.silas` is the book's crisis as Hand 31 reads it: it leads the
bait at Hand 31 trick 2 as `crisis.silas` does, and waits where `crisis.silas` fires on two
trumps out that no setter's play places. It is not yet in the book player's stack, since the
arena compiles each file alone (the gated half of #162); `dead-double`'s and
`defend-the-84`'s decoys are another seat's reading (#132), not a guard's (`silas/GAPS.md`
1). This is the A2 unlock [[book-partners-read-2026-10-14]] named.

## Ergonomics, round 2 (2026-10-14)

The friction met writing #141's bidder populations, fixed without growing the core
(`silas/README.md` § Short forms, The auction, Diagnostics; `silas/GAPS.md` § Closed):

- **A suit's order before the declaration.** `(ranks-above a b q)` (`silas-v5/suit-order`)
  is the suits' face order, a tile fact of both phases: the double, then the other pip down.
  It is held to the trick key of all nine straight declarations on every suit each leaves
  alone, so it is the order every declaration agrees on. The bidding prelude's
  `(top-of-suit d t n)` and `(holds-top t n)` say "the n highest of suit t" with a `card`;
  the optimists' "top two" no longer anchors to the 6-5.
- **The extremum.** `(least t q c ...)` and `(most t q c ...)` are short forms: `c ...` and
  no rival meeting them with a smaller (larger) `q`, the rival a fresh name. The optimist's
  four declaring rules (one per length) are one, pinned to declare alike on every hand.
- **Prelude.** Every bidding bound takes a `(number n)`; what stays a family of literals is
  the frame's own numbers (least-raise ranges, bid levels, `to-set-within-*`), which nothing
  binds; `silas/GAPS.md` names the smallest addition (built since: § Functions as numbers).
- **Populations from Silas files.** `silas coverage --random N --bidders POLICY --play
  POLICY`: the random deals' contracts are a bidding policy's auctions, the play model a
  stated policy (each seat uniform within what it allows: `CompiledPolicy::permits`, the set
  the uniform likelihood reads), and the counts say in how many deals each rule answered.
  #141's study, which needed Rust, is `silas/examples/populations/` and one command: over
  3,000 contracts each, with the bidder drawing trump and the setters keeping theirs, no
  ruff rule of `trump-set` answers under `bid-only-enough` or `risk-budget`, one does once
  under a marginal 30, and under the two-suit optimist `trump-a-double` answers in 19 deals. (That was with the
  clause for a second trump, dropped 2026-12-27: [[lone-trump-set-2026-12-27]].)
- **Kept.** The one lint warning (`crisis`'s redundant `(not (tile his l))`) stays: removing
  it keeps the meaning and changes the pinned core.

## The encoding's repairs (2026-10-14)

The rule-fidelity census of the book player's head-to-head
([[book-investigation-2026-10-14]]) found the encoding firing outside its rules' own headers.
Ten repairs (#146) brought each rule back inside them, each pinned by a `repair_` test of
`tests/book_rules.rs` that fails on the old encoding:
- seven files: low-from-a-pair, first-lead, partner-plays-the-top-trump, follow-with-the-off,
  protect-the-count, dead-double and crisis;
- two prelude definitions: `winner-cannot-be-beaten` (only setters still to play) and
  `crisis` (the partner shown out of trump);
- the arena's stack: the no-count rules forbid count, and the later throws choose.

Twelve core pins moved, listed in `tests/core_pins.rs`. Where the census asked for a choice
the book does not make (which sure trump, which setting lead, a count off), nothing was
encoded; `GAPS.md` § The book's silences records each. Re-measured, the book player scores
−1.41 marks a game against Zeb in our arena, 0.47 better than before, as the census forecast
(read under [[book-authority]]: the arena omits the book's assumptions, [[book-assumptions]]).

## Functions as numbers (2026-10-14)

The frame's own numbers were read only through one-argument predicates, so a range of them
was an `or` of literals (#144; `silas/README.md` § Semantics, Short forms; `silas/GAPS.md`
§ Closed). Now a predicate functional in its last argument, read without it, is that number
in a comparison: `(to-set)`, `(bid)`, `(least-raise)`, `(count d)`, fourteen built-ins in
all. Where it has none (the viewer not to call, no raise left) a comparison reading it is
undefined, so negation stays exact; each built-in's relation is defined by its number, so
the two agree by construction. Comparisons chain as Lisp's do, `(<= 1 (to-set) 6)`.

- **A core form, not a short form.** A rewrite into `or`s of literals cannot see a
  definition's `(number n)` (bound at the call) or a function inside a sum, and is false
  where the function has no number, which would break "a comparison's negation is its
  opposite". Existing pins are untouched by the form itself.
- **What it moved.** `bid-only-enough`'s three least-raise rules are one ("the least raise
  and the count exposed come to 42 at most"), `never-32-or-33`'s four are two, and the book
  prelude's ten `to-set-within-*` and `*-sets-with-*` definitions are gone: `lead-sets` is
  one sum, `every-trick` is `(<= 42 (bid))`. Every call of the raising policies at every
  least raise is pinned equal to the literal ranges' on all 1,184,040 hands, and the prelude
  definitions to their literals in all three truth values on 19,720 frames at every bid.
- **Pins.** Thirteen core pins moved, all meaning-equal rewrites: the two bidding files,
  `setter-leads`, the prelude's `every-trick` and `lead-sets`, and the eight readers of
  `every-trick` (texts unchanged); eleven prelude definitions were removed. Listed in
  `silas/tests/core_pins.rs`; `risk-budget` and every other pin unchanged.
- **Not moved then.** `risk-budget` stayed a rule per level: it jumps (bids 42 less the
  risk), so the number is in the call, not the guard (closed by the computed call, below).

## The computed call (2026-10-14)

A bidding rule's call may be a number of its guard's answer (#148; `silas/README.md` § The
auction): `(rule priced (bid (- 42 (risk t))) (least t (risk t) (suit-at-least t 3)) (<=
(risk t) 12))`. `risk-budget`'s thirteen levels are that one rule.

- **Semantics.** The guard answers the roles the number names; at each answer the number is
  a bid where it is one value the table calls a legal bid, and the rule calls the least
  such, as a play rule plays the least tile it allows. It is the literal rule `(bid n)` with
  `(= N n)` added to its guard, for each legal `n`.
- **Legality: pass, never clamp.** A number that names no bid, no legal bid, or has no value
  gives no call, and the rule passes to the next, as a literal level over a higher bid does.
  Clamping to the least legal bid would bid what the hand is not worth; passing is what the
  levels said, and the later rules and the fallback keep the policy total.
- **Numbers.** Two additions: the difference `(- a b ...)`, an interval over the integers
  (it may fall below zero; no part of it is counted only to a cap), and a definition whose
  body is one number, called where a number goes: the prelude's `(risk t)`, spelled once
  where the risk was spelled twice; `less-at-risk` is gone.
- **Proof.** Every call at every least raise (30 to 42, 84, 126, 168, none left) and every
  declaration won at 30, 42 and 84, equal to the thirteen literal levels' on all 1,184,040
  hands (one digest, 24 million decisions, 2.5 minutes on 18 cores, run once); the suite
  keeps every 8th hand at every raise and every hand at the opening and over 31 and 36,
  and holds the old text to its old pinned core (`silas/tests/bidding.rs`); the semantics
  case by case in `silas/tests/computed.rs`.
- **Pins.** `risk-budget`'s moved; the prelude's `risk` is new and `less-at-risk` removed;
  `risk-at-most` and every other pin unchanged (`silas/tests/core_pins.rs`).
- **Elsewhere.** No other policy computes a call: `never-32-or-33` would need a maximum
  (`(max 34 (least-raise))`) and stays two rules; `marginal-30` could read `(<= 13 (risk t)
  14)`, a re-pin for wording alone, not taken.

## The decision quotient (2026-10-21)

`silas/src/quotient.rs` reduces a solved course of a viewer's decisions to its coarsest
output-keeping right congruence under the raw, shape and fork interfaces, exactly, and
`silas quotient --course FILE` reads a course exported by `lem/quotient.py --export`. On
the Gus maskbreadth course it reproduces the Python report in every count (8,257 raw, 477
shape, 144 fork states). The theorems behind it, and the note's local algebra (two numbers
per decision, the hexagon, 13 sequential classes), are in Lean in `scenario/lean/Stab/`
([[comparison-algebra-2026-10-21]]).

`silas/src/family.rs` solves a course whose atoms are mixed by one probability exactly for
every `p` (piecewise-linear values, thresholds, witnessed thresholds, the parameter-class
controller), and `silas/src/comparison.rs` counts the linear coordinates each decision
reads. `silas/tests/controller.rs` rebuilds the note's 560-deal no-trump ending on Silas's
own frame and rules and reproduces its 767-state controller, ladder 1, 18, 31, 31.

`silas family --courses FILE` reads family courses as JSON lines (`silas-family-course-v1`,
`family::file`). Each choice is a menu, a mass and payoffs, which may be pairs at p = 0 and
p = 1. Its blocks are keyed by the `(seat, tile)` plays seen. For each course the command
reports the root in every parameter class and the controller's states for every reach.
`lem/endgame.py` writes Walt's real endgames in this form. On 27,118 of them, Silas's
BigRational solve equals the Python Fraction reference at every one
([[walt-endgame-probe-2026-10-22]]).

`silas::player` (`silas/src/player/`, `silas exact`) is the exact player of the exact-player
track. It is one seat with a declared library of seat laws under a prior affine in p, and the
exact counted posterior over (world, type). It builds its own family course from a frame and
solves it for every p at once. Each decision is checked by `player::recount`, a second
construction that shares only the rules and the laws. Through its own builder, the note's ending
gives the same 767 states ([[exact-player-s0-2026-10-22]]).

`silas::player::trick1` is the same track's other end: the focal-horizon ladder at trick 1. It
gives a lawful lower bound and a refuting clairvoyant upper bound on each root tile, over the
exact counted belief. Gathers are bytes that merge by shard and join by root tile, and a budget
in plays. At the bidder's lead, k = 2 leaves 75–295‰ unproved on five of seven leads
([[trick1-ladder-2026-10-22]]).

`silas::player::orders` solves trick 1 outright when the other seats play by a *public order* (a
ranking of the tiles that depends only on what the table can see). The posterior is then one mask
of possible tiles per seat, never a list of worlds, and the information state between tricks packs
into 120 bits. All seven leads the ladder left open are solved, every legal tile exact
([[exact-trick1-2026-12-27]]), and so are the sixteen drawn deals of [[lead-sample-2026-12-27]].

`silas::player::hands` does the same for seats that *read their own hand* (a `Reader`: Zeb's field net, a
book policy). The posterior is one list of hands per seat, joined by counting disjoint triples. With the
net in the other seats, S0 is exact from trick 3 in seconds. All seven opening leads of one deal are solved too, in saved shares, for half an
hour to two core-hours each: the best is not the net's own ([[exact-hands-2026-12-27]]). `silas::player::mixed` lets those seats mix
their plays, exactly, in whole weights: seconds with four tricks to go, seconds to hours of one core with five. Seats that play any
legal tile are the widest case. When they are Zeb's net wavering between near ties (about one choice in seven), five tricks take under 20 seconds, six take minutes, and one
opening lead took about 14 thread-hours.

`silas-metal/` is the track's Metal crate on Silas. It holds the field epoch, M3's h8 gate (H
and C equal texas-42's audit) and the trick-1 ladder gather. Each is equal to its CPU twin bit
for bit, and the gather's bytes are the ones Exact-T1's ladder loads. The seven trick-1 lead
roots run at k = 1 in 27–110 s each ([[exact-gpu-2026-10-22]]).

On Apple silicon, `scripts/check --suite silas-metal` runs the crate’s locked release tests. Changes to either `silas/` or `silas-metal/` select them in fast mode (#248).

## Where it sits

- **Origin.** Moved from texas-42 `1c15cc51` (CC0), where it was written as the
  query layer of that repo's walt crate; renamed and cut loose from that repo's rules,
  kernel and solver. texas-42's solver-backed teaching layer stayed behind; its answer
  key here is Zeb ([[scenario-player]]).
- **Zeb's reasons.** The reason report (#124, [[scenario-player]] § The reason report)
  names why Zeb prefers one tile in Silas: a declared space of queries (holdings, voids,
  the open trick's seats still to play, count at risk, the prelude's nouns as holdings,
  and every two of them joined by `and` or `or`, each fact in its own `some` scope),
  each evaluated on Zeb's sampled worlds, with a threshold and a chance level set before
  looking; the prelude's frame-only concepts are constant over one decision's worlds and
  enter as their world forms; the noise bar is Silas's three-valued compare
  on an `Estimate` from `SilasBelief.condition_likelihood` (a binding of Silas's own
  conditioning, added 2026-10-13).
- **Next.** The book's rules as the book means them are written (§ The book, rule by
  rule) and priced under Zeb on the whole pour ([[book-study-2026-10-12]] § The book's
  rules as the book means them: Zeb sides with 3 of 18 and prices against none; the dead
  double's throw and the trump set's feed carry the conditions the book states).
  The arena compiling a policy with its readers, so `crisis-read` joins the book player's
  stack (#162's gated half), and another seat's knowledge (#132) are next ([[w42]]). The cross-game
  slices go on from the auction to comparison over deals (§ The match and field-free
  comparison).
- **Lean.** The intended long-run spec for Silas and Zeb both, starting from texas-42's
  kernel-checked `Texas42` library; Rust is the first implementation it will be held to.
  What the book asks that Silas cannot yet express (cross-game policy comparison, the
  auction) is tracked as issues and becomes that agenda. The first cross-game theorem
  for it is the last mark's dominance, stated in `silas/docs/cross-game.md` § 3 and
  decided in Silas by enumeration.

## Links

[[scenario-player]] · [[w42]] · [[book-study-2026-10-12]] · [[the-wall]] · [[strategy-fusion-fence]]
