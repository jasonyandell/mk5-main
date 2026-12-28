---
title: Clean neurons for 42 — reading Zeb's own net, concept by concept, as it grows
kind: topic
first_seen: 2026-10-15
last_updated: 2026-12-28
status: active
---

> **The neurons gaining concepts. That's what I want for 42.** This recursive generalization is
> exactly the pattern we see with the math of 42.
>
> — Jason, 2026-10-15

## The source

Nick Cammarata, ["Neural Networks Are Already Clean"](https://already-clean.goodfire.com/)
(Goodfire). It is an informal research essay and working hypothesis; a companion technical paper is
announced but not yet published. The essay belongs to its author and Goodfire and states no
license, so this page links to it, summarizes it in our own words and quotes only short phrases.
This page itself is CC0, like the rest of the wiki. It was written from the primary essay
(2026-10-15).

**Its claim.**
- Most of the "polysemantic" mixing that made interpretability look hopeless was an artifact of
  ordinary, fixable problems: weak tools, dated architectures, short data, and generalization not
  yet followed.
- What mixing remains is mostly **recursive generalization**. A neuron forms around one concept,
  then grows offshoots along that concept's facets: "generalization is fractal". Its example is a
  neuron that answers "iy", then "diy", then "do it yourself".
- So a network's own neurons and circuits can be read in place, with no sparse autoencoder needed
  to unfold them.

**Its evidence.**
- Vision models (InceptionV1, and ConvNeXt across about 300× in size), plus a preliminary audit of
  Qwen3-32B. It reports about 90% of neuron poles with one main job, and calls such numbers "a
  broad pointer to the regime".
- Retraining runs that watch neurons form across checkpoints.
- A squeeze test: a layer cut from 480 neurons to 10 grew *coarser* concepts, not mixed ones.

**Its own limits.** The thresholds are judgment calls, some samples are small, the language-model
results are preliminary, and its scaling step is labelled "highly speculative". Treat it as a strong
hypothesis to test here, not a settled result to cite.

## The work: what a day of Lem looks like

This is the part of the card the after-compact hook reloads, beside the essay's own words. It
says what to do, in the essay's terms. The guardrails further down say what to watch for.

**The stance.** We are naturalists in a rainforest, not a court. The network has already prepared
itself to be read by its own downstream readers; our job is to become one more reader. The
network is the answer, and the work is finding the right questions to ask it.

**The day's work is the essay's loop, run on one unit at a time:**
1. **Label a unit.** Both poles, top activations on held-out rows, its untrained twin beside it.
   Read it as a gate: what it lets through, what it keeps out, what it hands to whom. Look for
   the shared pattern (a V, a pose, "late in the trick") before a list of nouns.
2. **Follow the data through its circuit.** The inputs that vote for each pole, the readers that
   take each pole downstream, and where a position like this one goes next.
3. **Find the motif.** Gates, hold-backs, summary units, edges where one distinction feeds the
   next. A motif that recurs across units and nets is worth more than any one label.
4. **Watch it grow.** Formation across checkpoints: where it started, which facet it sprouted
   next, which reader came to depend on it.
5. **Test the explanation by using it.** Steer with matched doses and read where play goes.
   An explanation that can lose, and does not, is the one we keep.
6. **When it looks messy, look harder.** The noise usually points to the explanation: a missing
   word in the list, a missing input, a facet not yet followed. Write which one you checked.

**The artifact is a unit paper**, like the essay's thousand neuron papers for Qwen: one page per
unit, carrying the label, both poles, the circuit in and out, formation, the steering check, the
scope clause, and what it taught us about 42. Registrations and predictions still come before
runs; the question they ask is "what does this unit do, and how did it come to do it?"

**Read the source, not this card.** Before planning Lem work, and after every compaction, read
the essay's own text (the local copy, whole). This card is our summary, and summaries are what
drift.

## Re-read 2026-10-17: what to carry into every test

**Our position (Jason, 2026-10-17; read this before anything else).** We do not claim that
interpretability is about to be solved, and we are in no position to tell the field what to
do. Our claim is narrow: **these particular lessons fit our particular problem unusually
well.** For Texas 42, here, superposition is not the right null, and reading the net is not
hopeless. The bet is local and testable, and every result carries the scope clause below. The
hard part is that the lessons cut against conventional wisdom, so every fresh model has to be
told what we are up to. This is it: important and interesting work for learning more about 42,
not a campaign about interpretability.

**The rhyme with the book.** Jason's brainstorm, and the reason the book desk and Lem share
this card: reading the book and reading the net are the same discipline. The book charter
([[book-authority]]) treats a gap between the book and Zeb as a fact about our instruments; the
essay treats "polysemantic" as "more a claim about the observer than the neuron". Both put the
radical explanation (the book is wrong; the net packs at random) last. The `book-interp` skill
(`.claude/skills/book-interp`) works the rhyme out rule by rule.

**Drift alarm (read this first).** This thesis cuts against most interpretability research a
model has read, so a model will drift back to superposition as the null, often within a few
turns. Jason, 2026-10-17: even a model that accepts it "drift[s] really quickly into the old null
of superposition and related regressions towards the mean". The essay's author was "a staunch
superposition believer" until the evidence moved him, and our own registered prediction (that
small nets mix) was broken by the squeeze. Drift sounds like any of these:
- calling a unit "polysemantic", "mixed" or "superposed" when no list names it (write "not named
  in list vN");
- reaching first for an SAE or dictionary "to find the real features";
- reading a clean share below 1 as evidence of superposition, rather than walking the ladder;
- predicting that a narrower net will be messier;
- softening the thesis into "partly clean" with no test that broke it;
- asking the clean reading for extraordinary proof while superposition goes unexamined (both
  readings carry the same burden).

When you catch it, walk the ladder (tools, explanations, data and inputs, recursive
generalization, then superposition) and write down which rung you checked. A test that breaks the
thesis is the finding. Drifting away from it is not.


The essay's own practices, in our words, beyond the claims above:
- **Superposition is the last hypothesis, not the null.** For a messy unit, suspect bad tools,
  bad explanations, narrow data or old architecture, and generalization not yet followed, in that
  order, before superposition.
- **Growth is local.** A unit forms on a narrow pattern and grows along its facets. Generalization
  groups related things; superposition would group unrelated ones.
- **Read a unit as a gate, a shared pattern, not a list of nouns.** Both poles matter: check the
  negative pole whenever a grouping is claimed.
- **Strong activations carry the work.** In the essay, ablating the weakest 75% of activations
  cost one point of accuracy, and ablating the strongest 7% cost almost all of it. Our audit
  reads the top 1%, which fits.
- **Test an explanation by steering the unit**, and watch formation across checkpoints.
- **Small models are coarse, big ones narrow**; decompositions help most on the small, coarse ones.


**Guardrails that summaries drop** (found by re-reading after a compact, 2026-10-17; a summary
keeps the essay's slogans and loses these, and the slogans misused are worse than none):
- **Don't build Brooklyn out of Tokyo.** A visitor who knows New York may ask "where is the
  Brooklyn of Tokyo?", which is a fine opening question. Assembling Brooklyn out of seventy
  pieces of Tokyo makes Tokyo look messy. "Clean" does not mean every unit matches an idea we
  already had; the essay calls that terrible news. Neither our Silas list nor the book's
  vocabulary is the answer key for the net's units, nor the net's units for the book. Read each
  as its own reader, and treat a disagreement as a question.
- **The net's ideas are often better than ours.** Nobody thought of vision in high-low
  frequency detectors until a net showed them, and finding them improved human thinking. Expect
  Lem to hand us words we did not have (as the declaration detectors did). The book is the same kind of object: a learner's distinctions, written
  down.
- **Reuse, not only interference.** Toy models of superposition price the cost of sharing a
  unit, interference, but not the benefit, reuse. "A representation matters only through what
  reads it." Nothing in a trained net is a predefined feature. A fixed concept list is a
  question we brought, not the net's parts.
- **Where packing would live:** memories that are ends in themselves, related to nothing else.
  The long tail is where it is *least* likely, because a rare fact rides related circuits (the
  umbrella's off-ramp to "bee"). In 42: a rare hand should ride the units for its nearest common
  relatives.
- **Hold-back units.** In the found-wallet graph the biggest single push came from neurons
  holding the answer back; others hedge or write "not". Expect restraint motifs, the shape of
  the book's "don't" rules.
- **The summary motif.** Units fire where the model summarizes (commas), not on the words that
  carry the meaning. In 42, look at trick ends and the lead, not only at a tile.
- **Edge motifs:** recurring connections show how one distinction feeds the next. That is the
  concrete form of "motifs", and the nearest thing in a net to a chain of book reasons.
- **Competence before consolidation.** A net recognizes cars before its car neurons form; a unit
  consolidates later as a sheltered place to build on. Read formation results in that order.
- **Hard to vary.** Recursive generalization predicts a specific shape, a branch grown from one
  local origin in a set order over training. "Mess" predicts nothing.
- **A change of kind, not degree.** About 85% sure that nearly everything comes from
  generalization, which is not "85% of units are clean". The cause matters more than the count.
- **Small, simplified nets are not easier.** The architectural extras exist to help learning, and
  wider nets have narrower units. That is a flag on our h128x64 nets, not a comfort.
- **Humility about the instrument.** Seen through a few electrodes, the cat/car reading would be
  worth almost nothing. Our arena measurements of the book are such electrodes.
- **Smaller items:** simulation scores mostly measure where attention puts information; count
  frequency in pages, not percentiles; a SwiGLU value learns broad and its gate specific; a few
  cases (bow ties with dress shoes) the essay admits it cannot yet explain.

Where 42 stands against it, as of 2026-10-20 (the instrument and the framing both changed that day):
- **The instrument.** Read raw activations and take the play count out in the labeller: a label counts
  only if it beats what the play count alone predicts ([[lem-fixed-conditioning-2026-10-20]], #233).
  Z-scoring activations within each play count was tried and retired, because it amplified near-silent
  strata. Every share is read against untrained twins of the same architecture, under the same
  instrument.
- **The squeeze, against list v2.** 24 neurons average 0.695 clean, against 0.542 at 192, over three
  seeds. One seed pair reverses, and the floors are 0.375 and 0.276. **The essay predicts squeezed
  units grow coarser, not cleaner**, and that bigger nets have narrower neurons. So "narrow reads
  cleaner" measures fit to our 70 concepts. It is not the thesis winning.
- **Coarser or mixed, the live question.** Read by how they grew ([[lem-unit-origin-2026-10-20]]), most
  broadened units sprouted their second concept or were born coarse, and something downstream reads
  the union. The two mixed-unit candidates were artifacts of the instrument
  ([[lem-lead-units-2026-10-20]]). Family-based statistics failed their own calibration and are
  withdrawn ([[lem-family-statistic-2026-10-20]], #229). "Family kept" is mostly the same label
  persisting.
- **Use.** Ablating a named unit hurts the play where its name says, 45 of 45
  ([[lem-causal-2026-10-17]]). Steering, read by cost, is null.
- **Gus**, a transformer, reads 0.312 against a floor of 0.014. Its units' words come with data: from one
  start, 4k deals form none, 50k form some and 500k more ([[lem-words-need-data-2026-10-20]]).
- **Process.** Every registration is reviewed by a fresh reader of the essay's full text before
  sealing (the clean-neuron skill).

## The scope clause: what this net can and cannot tell us

Jason, 2026-10-17: "I believe the recursive generalization is what is needed for 42. I also
believe our tools may be unable to express what they're finding, and it is likely that we haven't
yet tokenized the right concepts." He offers player-behaviour history as one thing we were blind
to. It shows the model is incomplete; it is not a claim that history is the missing piece. "We can
say what we learned from this model. We can't say we learned all of 42. Yet. But we will."

The essay backs this. Most of its "mixed" neurons were the observer's fault:
- short contexts made a comma neuron look polysemantic, until a longer one showed it tracked Colorado;
- narrow data hid another neuron's job;
- a tool that looked only backward missed what the Titanic neuron predicted;
- researchers "looked for the wrong kinds of things".

In Lem, the first three rungs of the essay's ladder have concrete counterparts:
- **the vocabulary** is the 70-concept Silas list;
- **the short context** is the field net's input: one position, in one hand, against uniform beliefs;
- **the narrow data** is the arena, which seats no one who models you across hands ([[book-assumptions]]).

This rhymes with Zeb, which is unbeatable until you exploit its uniform beliefs. A vocabulary as
expressive as [[silas]] can read as complete over the wrong inputs. So every Lem result states its
scope as "this net, these inputs, this vocabulary". A unit we cannot name is reported as "not named
in list vN", never as mixed. The inventory of what is missing is #202.

## Why it fits 42

The game's concepts generalize recursively in exactly this shape.
- **Mastery is recursive.** The double is master of its suit. Once it falls, the highest unplayed
  tile of the suit becomes master, and so on down. "Is the master" is one concept that re-anchors
  as tiles leave the game.
- **Count generalizes.** The 5-5 and 6-4 are worth ten, and the 5-0, 4-1 and 3-2 are worth five.
  "This trick carries count" is one concept with a facet for each count tile.
- **Voids propagate.** "Out of a suit" is learned from a failure to follow. It extends to "out of
  trumps", "can ruff" and "partner can ruff".
- **The suit algebra composes them** ([[texas-42]]). A tile's role depends on trump, on the suit
  led and on what is gone.

If a net trained on 42 grows neurons this way, its neurons *are* the game's concepts, and we can read
Zeb's reasons straight off them.

## Two experiments, cheap one first

**A. Audit the net Zeb already ships (this page).** The model organism is
`zeb/net/margin_d250k_h128x64.fnet`, the CC0 field net behind the published player. Its hidden
layers are 128 and 64 wide: 192 neurons and 384 poles, small enough to audit every one.
1. **Audit in place.** For each pole, take its top-activating positions from the 250k pour (public,
   CC0, on HF), then label it two ways:
   - *exactly*, by its correlation with [[silas]] predicates over the viewer's information (holds
     the master, count on the table, a seat's void, partner winning, trumps left);
   - *cheaply*, by Haiku readers working from short position cards, kept low in context and run
     many at a time.

   Score the share of poles with one main job, and name what the rest mix. Report every share with
   its interval, against a shuffled-label baseline as chance.
2. **Watch neurons form.** Retrain the same small net from the pour, keeping checkpoints. Test
   whether concepts branch as the essay predicts: "trump double", then "highest unplayed trump",
   then "master of any suit". Superposition and recursive generalization predict different growth:
   unrelated concepts sharing a neuron, or one concept spreading along its facets.
3. **Squeeze.** Shrink the hidden layer and ask whether the concepts get coarser or get mixed.
4. **Meet the book.** Match the clean neurons against [[w42]]'s concepts.
   - Where a neuron and a book rule coincide, Zeb holds the book's idea.
   - Where the book names a concept and no neuron carries it, either the net never needed it or the
     arena never asked for it ([[book-authority]], [[book-assumptions]]).

**B. Train a GPT on 42 and read it** ([#175](https://github.com/jasonyandell/mk5-main/issues/175)).
A transformer over the mover's information state, with the 43 margins as its vocabulary and Walt's
weighted per-world margins as its soft labels. It needs more build and more compute, and its
neurons are richer. Experiment A's concept list and probes carry straight over, so A is B's
pre-registration rehearsal.

**Fence.** Every probe and label reads the viewer's information only. Clairvoyant per-world values
never label a concept ([[strategy-fusion-fence]]).

**Cost.** Experiment A is CPU only, minutes per probe through `scripts/cpu-slot`, with Haiku doing
the bulk labelling.

## Prior work here

- [[gus-probe]] and [[gus-strategy-tags-probe]] were the oracle era's interpretability receipts. The
  tags probe found that the book's public-state tags help a tiny model, and it grew into the [[w42]]
  workstream. Those nets learned from the oracle, so their concepts carry its clairvoyance
  ([[the-wall]]). Zeb's field net does not.
- [[silas]] is the exact vocabulary the audit labels with.

## Status

Absorbed into the Lem program as its stage 1 ([[lem-the-teacher]], #176). The audit of the 384
poles (A1) is pre-registered in [[lem-field-net-audit-2026-10-15]], with the concept list, the
statistics, the Haiku readers and a first neuron-count curve; the probe kit is `lem/probe/`.
A2–A4 and experiment B are stages 3 and 4 of that program. **A1's result (2026-10-16):** 0.597
[0.581, 0.608] of live poles clean against a chance of 0.000, in the essay's direction though below its
"about 90%"; the play itself needs 165 of 192 neurons for 0.95 fidelity.

**The squeeze (A3), 2026-10-17:** narrow nets cleaner, not mixed (0.61 → 0.83 at 24 neurons; [[lem-squeeze-2026-10-16]]). The follow-ups are THE ALREADY-CLEAN TEST, #193 (#194–#200), the core thesis of [[lem-the-teacher]].

**The unit papers (#235), 2026-10-20 to 21: ten units of the 16×8 seed-0 net, read whole.** Each was
registered after a raw read, reviewed against the essay's full text by a fresh reader, sealed, and
run. Together they read one circuit: how the net decides what to lead and what to throw.

| paper | unit | its verb, as found | its use (ablated where on, ranked against the layer on the same rows) | held |
|---|---|---|---|---:|
| [[lem-unit-partner-has-it-2026-10-20]] | L1 5 | "I play last", a dial on who has the trick | shares its push with the layer (beats it by 0.005) | 4 / 9 |
| [[lem-unit-big-double-2026-10-20]] | L1 13 | a gate shut when I hold the slot-14 double; its silence plays it | steered: −0.318 beyond the layer | 2 / 5 |
| [[lem-unit-lead-brake-2026-10-20]] | L1 0 | "lead the double, not the 6-5"; the counter-route of 13's bit | steered: −0.378 (6-5) / +0.431 (double) on leads | 0 / 5 |
| [[lem-unit-lead-doubles-2026-10-20]] | L2 3 | "lead an off double", dimmed by trump length | off-double leads −0.686 of 0.757, rank 1 of 8 | 3 / 5 |
| [[lem-unit-no-trump-yet-2026-10-20]] | L1 7 | a counter of trumps on the trick; open means trumping in is open | trumping in −0.411 of 0.797, rank 1 of 16 | 1 / 5 |
| [[lem-unit-theirs-2026-10-20]] | L1 14 | "not partner's trick; keep your count off it" | count given away 0.044 → 0.426, rank 1 of 16 | 3 / 5 |
| [[lem-unit-pull-trump-2026-10-20]] | L1 8 | a dial on trump still out against me, cut by the lead | forced on, trump leads −0.330 beyond the layer; ablated +0.235, rank 2 of 16 | 3 / 5 |
| [[lem-unit-count-on-it-2026-10-21]] | L2 4 | "feed partner's trick", a dial on who holds it; its tail is an opponent's trump | count on partner's trick 0.669 → 0.086 under ones–fours, rank 1 of 8 | 4 / 6 |
| [[lem-unit-top-double-2026-10-21]] | L2 1 | "lead the top off double" under fives and sixes, gated by "slot 14 holds no ten"; on sixes follows it lays the 5-5 on partner's trick | top-double leads 0.633 → 0.197, rank 1 of 8 | 3 / 3 graded (1 confirmatory missed) |
| [[lem-unit-hold-trump-2026-10-21]] | L1 1 | "save the doubles": spend singles and lesser trumps, keep the doubles (the trump double most); shut on leads short of trump and where the trump double must cover the second trump | trump double on trump-led follows +0.427, rank 1 of 16; discards hold doubles back (+0.051) | 4 / 5 |

What carried across them:
- **Read steering by where play goes, against the layer on the same rows.** A unit tied to one
  tile or one decision showed a use specific to it (papers 2 and 4–6). Paper 1's unit, which reads
  a situation, did not.
- **The pole is not the job.** Read R names the deepest 1% (paper 5's `trump-led`, paper 1's
  `partner-winning`). The unit's decision lives at its on/off boundary, which can be a concept
  list v2 lacks (#236, #202).
- **Layer-1 units are graded sums.** Papers 5 and 6 missed predictions by treating them as bits.
  Read them in mean z with intervals, and grade only co-occurrence, use and growth.
- **Growth was never two concepts merging.**
  - Units died and were reborn as gates (paper 3).
  - Units were born whole (paper 4).
  - Facets were present at initialisation and refined by a late gate (paper 6).
- **When two predictions contradict, suspect the premise they share** (paper 3).
- **A unit's job can be split by declaration in the net's own frame** (paper 8). The push is the
  same in canonical slots, and count lands under it only where count sits in those slots. Another
  unit covers the other declarations: composition, not packing.
- **A unit can correct the layer** (paper 9). Three layer-2 units vote for slot 14's double, which is
  the 5-5, a ten, under blanks–fours. One unit, gated open where slot 14 holds no ten, votes for the
  top off double instead. Its gate is a pattern in the net's frame, not a list of declarations.
- **A branch grows from the push, later** (paper 9). The same push that picks the double on a lead
  lays the 5-5 on partner's trick on a sixes follow. That job reached half its final rate about
  120,000 steps after the lead job.
- **A rare off-set is a dial's tail, not a boundary** (papers 7–8). Its κ against a constant reads
  0.00 because the instrument is wrong; a graded word fits it (paper 8: R² 0.640).
- **A dose can masquerade as a boundary** (paper 10). On no-trump leads the unit did nothing measured,
  and the arithmetic said so before sealing. But it is barely on there (mean activation 154 against
  770 on discards). Forced on at a follow dose, it holds doubles back there too. The arithmetic
  settles the rows, not the verb. Report each cell's dose beside its effect.
- **Gates form on the negative side after the job** (paper 10). The trump-lead use was there by step
  1,000. The no-trump lead gate came at step 30,540, and the second-trump kill at 152,700: it shuts
  the unit exactly where its anti-double vote would block the trump double from covering. Where
  the gate is missing (the leader led the second trump), the vote costs the take (+0.242 when
  ablated).
- None of the ten read as mixing. Scope: one net, one position, uniform beliefs, no history.

**A blind weight read, 2026-11-03** ([[lem-blind-read-2026-11-03]]). A frontier model named the shipped
128 × 64 net's 192 units from its raw weights and its own simulator, with no data. Of 14 unseen
predictions, 8 held on real rows, 3 held in part and 3 missed. Its verbs predicted use where our audit's
nouns did not: L1 39 holds the 6-5 back under a live 6-6 (rank 1 of 128), and three units together shut
trump leads once trumps are out. Of its five "packs two things" units, two read as gates with two
poles, two as one pattern, and one is not yet named. The test graded the reader and our instruments, not
the thesis. Its biggest miss looked like a gate the net lacked (Walt stops feeding count once the
contract is decided). It was ours: Walt has no gate, only a tie-break on the lowest tile
([[lem-decided-gate-2026-12-25]]).

**Names that can lose, 2026-12-27** ([[lem-names-that-can-lose-2026-12-27]], `lem/probe/names.py`). A blind writer sees only a name and writes
positions and a predicate. On the hand-written net 19 of 20 true names hold, so this ruler passes where the clean share could not. On the shipped
net 4 of the reader's own 5 circuits hold and 8 of 20 names drawn by seed. Most failures know when a unit is open and miss what drives it hard.
Read AUC with coverage: AUC forgives a name that is too narrow.

**Names from the strongest rows, at two widths, 2026-12-27** ([[lem-names-by-width-2026-12-27]]). A blind namer that sees strong, weak and silent rows named all eight control
dials we wrote, one an unrelated OR it called two jobs. On trained nets its names score 0.54 at 192 neurons and 0.43 at 24, where the best single word of list v2 scores 0.40 and
0.39. So the wide net's units take a sentence better, and the clean-share gap is not a sign that the narrow net is easier to understand. With three nets a width it is borderline. The
missing words are mostly particular tiles in a particular seat.

**A namer that revises, 2026-12-27** ([[lem-names-loop-2026-12-27]]). Three rounds of seeing its own misses and false alarms lift the names from 0.48 to 0.62 on 48 trained units, and past the best pair of our words on
38 of them (17 before). More rows and second tries alone give most of that; seeing the errors adds about 0.04. The width gap above shrinks to +0.043 [−0.041, +0.126], so treat it as open. The idea most often
missing was which tiles are count, which tells the net which pip was trump. Some revised names are patched lists: leads, not jobs.

**Eight rounds, 2026-12-28** ([[lem-names-ceiling-2026-12-28]]). Five more rounds take the same names from 0.62 to 0.64, and they were still climbing, by about 0.006 a round. Five separate tries from the third name do about as well as five in a row. A blind reader found no unit whose main
idea changed after round 3: names got sharper or gained exceptions. Untrained units gained as much. On twelve planted units, each a sum of four to six votes in our words, the reader reached 0.98 of the true rule's score, so trained units are harder for it than such sums. Compare scores only at the same number of rounds.

**Votes as well as rows, 2026-12-28** ([[lem-names-votes-2026-12-28]]). A layer-2 unit's 28 output weights, shown beside its rows, give a slightly better name at the same number of calls: +0.017 [+0.005, +0.031] on 95 new trained units (0.604 to 0.621), nearer 0.01 without two sentences the blind writer misread. We had sealed a tie. Another unit's votes give no gain, and a second try from rows, at twice the calls, does at least as well.
Apart from that, from a name made of rows alone a blind reader picks the unit's own votes among four tables 0.72 of the time (untrained 0.20). Show the votes, and expect little.

**Its named inputs too, 2026-12-28** ([[lem-names-inputs-2026-12-28]]). The twelve first-layer units that do most to make a layer-2 unit strong, named blind first, then shown with their signs: +0.011 [+0.001, +0.021] over rows and votes on 94 new units, sealed, barely clear, and not clear over whole nets. Another unit's inputs give nothing, a second try does as well. On planted two-layer circuits the same list helps clearly.
Why expect little: a trained unit adds up *how much* its feeders are on, and a name says only *when strong*. Give every feeder a perfect strong-or-not answer and their sum scores 0.40, against 0.62 for the true activations. A lead, not sealed: in wide nets training makes brakes. 0.94 of the difference between on and silent comes through negative weights (untrained 0.53), while strong against weak is up to the drivers (0.22, untrained 0.25).

**Gates held shut, 2026-12-28** ([[lem-brakes-2026-12-28]]). Sealed on sixteen fresh nets an arm. In trained nets of 128 and 64 units 0.89 [0.89, 0.90] of the rise from silent to on in a second-layer unit is negative weights letting go (0.39 untrained at the same firing rates; 0.70 against 0.30 between near misses and the weakest firings). Brakes decide whether a unit fires; among the rows where it is on, 0.74 of the variance of its input is the positive weights' (found afterwards). Most of it comes late, after nine tenths of the play is learned, and it is the size of the negative weights, not a special wiring: shuffled weights keep 0.93 of it. With only negative weights between the layers a net loses less than with only positive ones (0.0878 against 0.0950; free signs 0.0850), part of that gap being dead units (0.0044 is left when a centred input keeps them alive); at 32 and 16 units it turns round. So give a unit's name a second half: when it is held shut.

**What holds them shut, in words, 2026-12-28** ([[lem-names-brakes-2026-12-28]]). Sealed on 96 new units of three wide nets. *Held* rows are those where a unit's drive is there and it is silent all the same. One word of our list tells them from on rows at 0.66 (untrained 0.35), a blind-read sentence at 0.78 if the namer saw eight held rows. For 54 units the word is *I am not on lead* or *I hold no trump*. *How much* a unit is on is much harder to say (one readout fitted to each question: 0.80 against 0.53).
The unit's hardest brakes, named first, add only 0.021 [0.012, 0.031] to that sentence and at most 0.02 to the name for *strong*. A brake holds from about 0.035 of its near-maximum up, and our names say when a unit passes 0.5 (found afterwards). So give a unit two names, when it is on and when it is strong, and name a brake by when it is on.

**Watching units grow, 2026-12-27** ([[lem-watch-units-grow-2026-12-27]]). The narrow nets were retrained bit for bit with 90 checkpoints. A unit's new ground is mostly near its old ground through another net's units (unrelated share 0.18 at 24 neurons, 0.11 at 192),
less so on input bits (0.40, 0.25). Part of that comes free: a step of the same length in another unit's direction reads 0.40 and 0.27 in layer 1, where real steps read 0.15 and 0.11. On input bits real and borrowed steps tie. In seven of eleven units
whose name is a list, one job came first and another at least four times later in training. **A shared theme is cheap**: a blind reader found a good one in 13 of 40 shuffled pairs.

**The borrowed step, sealed, 2026-12-27** ([[lem-borrowed-step-2026-12-27]]). On fresh nets, a layer-1 unit's step lands nearer its old ground than a step borrowed from another unit: the unrelated share is lower by 0.29 [0.23, 0.36] at 24 neurons and 0.15
[0.10, 0.21] at 192, also when both take as much new ground. Those are the eyes of a net with the same target. Through a net trained only to say how well a side stands, it is 0.12 [0.07, 0.18] and an open 0.05 [−0.01, 0.10]. Layer 2 is open once the ground is
matched. This supports local steps in layer 1, not yet "one origin", and no locality number stands without naming whose eyes it was read through.

**A second, unrelated job, 2026-12-27** ([[lem-unrelated-job-2026-12-27]]). One net was made to play 42 and name clothes from photos, jobs that never meet in one row. It packs: from a random start its units do both, about as often as
shuffling gives, with arbitrary pairs. When every row carries both jobs, a wide net parts them and a narrow one cannot. Two trained halves glued together cross when narrow (0.20 and 0.32 of 42 by layer) and mostly keep to themselves when wide (0.02 and 0.20). A job grows on units that are awake when it arrives, and related jobs met only where one head read both. So "a squeeze makes units coarser, never mixed" needs conditions.
The essay expects packing in a toy's world like this one; nothing here is about 42's own ideas yet.

**Leading and following, glued, 2026-12-27** ([[lem-lead-follow-2026-12-27]]). The same test inside 42. A net that leads and a net that follows were glued and trained on, and units met the other job either with their meaning kept or with it scrambled. At 24 neurons the finished net gains the same either way
and the sealed contrast finds no reliable difference in crossing, which counts against the essay at that width; other narrow contrasts lean toward meaning in layer 1. At 192 neurons kept meaning triples sharing in layer 1 (0.17 against 0.05). Bidding and defending, closer kin, come to share their votes, and with one set of input weights understandable rows bring far more sharing and a better net (0.030 against 0.019 in code; added after the results). So room and kinship decide whether meaning steers.

**Without glue, 2026-12-27** ([[lem-whole-nets-2026-12-27]]). Nets trained whole, one set of input weights, a head for each job, read by votes and worth against untrained twins and against nets whose second job is in code. Bidding and defending: a unit votes the same in both (0.99, twin 0.60), and a net taught only one of them already shows it.
Leading and following: units are shared, and their votes lean weakly the *opposite* way (−0.13 [−0.20, −0.06], 40 fresh nets), beyond twins (0.03) and equally good coded nets (−0.02). One shared head, as in Zeb's net, forces like votes, and with room it parts the units that lead from those that follow. The same page corrects the line above: the bidding gain of 0.011 is a common language for two kin jobs, not a unit's earlier meaning.

**Why the votes oppose, 2026-12-27** ([[lem-why-votes-oppose-2026-12-27]]). It is the ruff. Take what a unit says of the same seat before the trick, the lead its own: Walt's choices ask that reading for opposite votes in the two jobs (−0.15 [−0.17, −0.13], 40 fresh nets, sealed; twins +0.03, coded −0.04). Split afterwards by kind of hand, it is −0.40 where a ruff is open and +0.73 where trumps are led. A trump that is count is the clearest case: a poor lead, a good ruff; even untrained units get that pull. So "following" is not one job, and an opposite vote is not by itself packing.

**Do the two positions belong together? 2026-12-27** ([[lem-belong-2026-12-27]]). They start as one, and training on both jobs loses a good part of that. Ask which of a net's eight units, reading the same seat as leader, best matches what a unit does as follower: its own, for every untrained unit, for 0.92 of units trained only to follow (off tile led), for about 0.6 trained on both jobs, and for 0.16 with no shared language (sealed, 40 nets an arm; two jobs also have less room than one). The tie that stays is not just the deal's count layout: held fixed, 0.71 off trumps. We have not named it. Blind readers mostly miss it (0.18, chance 0.08; untrained units 0.79), but the control gate failed narrowly, so that is a lead.

**What the tie is made of, 2026-12-28** ([[lem-tie-2026-12-28]]). Training replaces what a unit reads: by step 10,000 it is hardly more like its untrained self than like any other unit's. The tie that stays (own correlation 0.34 on both jobs, 0.55 follow-only) is about what sharing the seat's weights gives by itself, so it is weak evidence of one idea. Its largest single part is the count layout, which also says which pip is trump. Room is not all of the loss: two-job nets with twice the units are still less tied than one-job nets (+0.16 [0.12, 0.20], sealed), and nearly all of that is the "I lead" bit plus less shared use of the layout (post hoc). Ask first whether a unit reads the place bits.

**A unit that reads "I lead", 2026-12-28** ([[lem-lead-bit-2026-12-28]]). One name for leading and following serves such a unit worse: it keeps 0.72 of what two names score, against 0.87 for units that read the bit no more than untrained ones (−0.15 [−0.27, −0.03], sealed; planted one-idea units 0.97, two-idea 0.48). The bit marks these units more than it makes them: it explains about a third of the gap. In the first layer it does something plainer: 63 of 80 nets grow neurons that work only when I follow, and the bit is what shuts them when I lead (post hoc, on both batches).
One watched unit ended as one idea in both jobs: *fours are trump and the 4-4 is still out*.

**Neurons that work only when I follow, 2026-12-28** ([[lem-following-only-2026-12-28]]). Being shut in one job does not make a unit easy to name: 0.59 [0.48, 0.71] of 64 get a good name (the sealed primary failed narrowly), and matched two-job units, read when following, do as well (0.54 against 0.55). They recur in other nets (best match 0.50, untrained 0.21; tiles shuffled 0.47), their gate only weakly.
Found afterwards, one idea of play is one neuron: *I play third, partner led a tile that is not a double, and he is still winning*. It is in 15 of 80 old and 17 of 40 fresh nets, and no untrained one. Walt draws the same line; the neuron makes a trump 0.17 likelier there, and losing it spoils that play and little else.

**Ideas first, neurons second, 2026-12-28** ([[lem-ideas-first-2026-12-28]]). We wrote 19 new ideas of play before looking. A net has a first-layer neuron for one 1.4 times in 100 [0, 3.8] (random rules 0.2, untrained 0), and the broader distinction inside it 55 times in 100, mostly who is winning. What many nets have is a dial for *partner is winning*, turned highest when I play last; it passes for narrower ideas unless each rule is given its own cut (found afterwards). Count coverage as well as precision: our old score passed neurons that caught a tenth of a rule. On that count the partner neuron above is in 6 of 40 new nets, not 17.

**A dial, sealed, 2026-12-28** ([[lem-dial-2026-12-28]]). *Partner is winning* is one neuron in 0.85 [0.71, 0.93] of 40 fresh nets, about twice as high when I play last as when I play third. It adds the two facts at about three to one. The winner is learned first, the seat joins between steps 1,000 and 7,000, and after that the balance holds still while both grow. That is the big distinction before finer ones: right or left winning comes as late as the seat (found afterwards). The height is used: it says how freely to give partner count. Name such a unit by its broad distinction and say what grades it. To ask which part came first, compare the weights at fixed steps; a unit's height can lean further while the balance of its inputs does not move.

**A play without its neuron, 2026-12-28** ([[lem-trace-2026-12-28]]). Positions one fact apart, made by moving tiles on the table, 40 fresh nets, all sealed predictions held. *They have it* and *I cannot beat it* join in the votes: the net raises tiles that beat the one on the table (joint effect -3.33 where only count of mine does, 0.00 where only other tiles do), and swapping my legal tiles matters five times as much as swapping the neurons. The zero is two effects cancelling (found afterwards). A play the nets miss, taking the trick within an off suit (0.53, Walt 0.81), comes to 0.72 with one input bit, *I am out of the suit led*, or with those rows five times as often. Before saying a net cannot, train it with the rare rows made common; and give a hand-swapping test a control hand of the same kind.

**The same play at the field net's size, 2026-12-28** ([[lem-field-net-bit-2026-12-28]]). Nets of 128 and 64 units, 16 an arm, all sealed predictions held. The bit *I am out of the suit led* takes regret from 0.339 to 0.332 points a play, and from 0.33 to 0.23 on the rare play. A quarter more first-layer units help that play little, and we first wrote that room does not mend it; nets of 256 and 128 do (0.24, and 0.279 over all plays; found afterwards). Untold nets have no unit for the fact, not even one for each suit, though a line reads it at 0.96. Before saying room does not help, try twice the room, not a quarter more.

Open: which units are strongly opposite goes mostly with the rest of the following activation, and whether a unit's two positions belong together. Blind readers paired the opposite units' two names (40 of 60, chance 5) and not the alike units' (4); a rehearsal on other nets went the other way.

**Companion method paper, translated for Lem, 2026-12-27** ([[neurons-basis-for-lem]]; a design, two steps run: the mode counter failed its calibration gate, so no trained net has been counted). What *"Neurons as an Interpretable Basis"* (Goodfire, 2026-11-10) would add to our
probe: find which activations matter by ablation, grade a dial's name by how much ablation damage its predicted *degree* repairs, and count a unit's jobs by clustering its firings by circuit and weighing them by damage.
The first step: to keep 95% of the net's own picks, only the weakest 5% (24 units) to 10% (192 units) of firings can be zeroed. By value (added after the results), 192 units keep about 97% of their advantage over a net with every unit off when the weakest quarter goes, and about half when three quarters go. So the essay's near-free cut of weak activations holds here only for a light cut; its measure is task accuracy, ours is stricter. Weak firings are weaker than average ones, but in these small nets they are not idle.

**The instrument, calibrated on a net we wrote (2026-11-02,
[[lem-hand-written-field-net-2026-11-02]]).** A field net written by hand, every unit one named rule,
reads 0.360 clean under read R. That is below a structure-matched random net (0.378) and just above an
untrained one (0.320). A pole the audit leaves unnamed is first a word list v2 lacks; here the missing
words are the per-tile rules. A clean top-set label is no proof against packing either: a decoy that
ORs partner-winning with "fives are trump" was called clean `partner-winning`, and only the on/off
column saw the other half. Read clean shares as fit to the list, and test packing by growth and use.
