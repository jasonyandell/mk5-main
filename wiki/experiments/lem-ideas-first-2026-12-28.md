---
title: "Twenty-one ideas of play, written before looking: hardly any has a neuron of its own, but *partner is winning* does (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). The next step of [[lem-following-only-2026-12-28]].

**The short answer: we wrote down 21 things a 42 player would say when following, before looking for their neurons. Of the 19 we did not already know about, hardly any has a neuron of its own. What many nets have is a broad dial, *partner is winning*, and an idea is at best the top end of it.**

- **New ideas: 1.4 in 100** [0, 3.8]. Take any of the 19 and any of 40 fresh nets: that is how often one first-layer neuron passes for it, 11 times in 760. In 10 of the 11 that neuron fits some other rule better. Rules joined at random pass 0.2 times in 100, untrained nets never.
- **The broader distinction: 55 in 100** [39, 71]. Take words away and neurons appear, mostly for one thing: who is winning. *Partner is winning* has a neuron in 93 nets of 100, *an opponent is winning* in 78. For ideas whose core is something else it is 19 in 100.
- **The dial** (found afterwards, by our second reader). *I play last and partner is winning* passes in 21 of the 40 nets. In 16 of those the same neuron fits plain *partner is winning* better: it is on whenever he is winning, and highest when I play last. The same neurons pass for *partner ruffed*.
- **One idea does have its own neuron, less often than we thought.** *Third, partner winning with a tile that is not a double*: 6 of 40 nets, where the last page's looser count gave 17 of another 40. In all six it is that neuron's best rule, or within 0.01 of it.
- **The nets still make most of these plays** (checked afterwards). Over the 19 ideas they change their play as Walt does (correlation 0.91, about 0.7 of his step). Much of that needs no joined-up idea: simply adding up our words does as well. Beyond adding, the nets make about half of Walt's extra step.

Five of the seven sealed predictions held; two held in part.

## The plan, sealed before the fresh nets were read

**Where we were.** The last page found, after its results, that one idea of play is one neuron: *I play third, partner led a tile that is not a double, and he is still winning.* A blind reader had said it from the neuron's own rows. So we go the other way: write down what a 42 player would say when following, *before looking*, and ask in how many nets one first-layer neuron does each.
This is the essay's "where is the Brooklyn of Tokyo?". It is a fair opening question and a bad verdict: if our ideas have no neuron, that is news about our list, not a mess in the net. So we also ask, in the same words, what the nets do have.

**The ideas.** Twenty-one, each a situation (two or three words of our list joined by *and*) and a play that goes with it (more, or less, of some tiles). Two were known from the last page and are kept apart; 19 are new. They were saved in the desk's repo (4465a96) before any net was asked; after that one idle word was cut from one of them ("left will ruff"), still before any net. We had looked at how often each situation comes up and at what Walt does there. Walt leans our way in 15 of the 19 new ones when set beside rows one word off; not in "partner leads trumps", "the 6-6 is behind me", "one trick sets them" and "one trick makes it".

**Decoys.** For each idea, ten rules made of the same 30 words joined at random: as many words, holding about as often (within 1.4 times), each word doing work, none close to an idea (correlation under 0.5), and, of 40 such, the ten that a single neuron fitted by hand can do about as well (the *ceiling*: a straight-line fit to the 346 inputs). Two ideas have worse-matched decoys: "I hold the boss of the suit" (0.38 against 0.69) and "the 6-6 is behind me" (0.97 against 0.89).

**Nets.** As before: two ReLU layers of 16 and 8, 346 input bits, a head for leading and one for following, target Walt's soft choice. *Old*: 120 nets (seeds 100 to 139, 200 to 239, 300 to 339); everything was built and rehearsed on these. *Fresh*: seeds 340 to 379, of which we have seen the training loss and nothing else. Untrained: the same nets at step 0.

**Rows.** 52,324 following rows with a choice of tiles, from deals no net trained on. A unit and its cut are picked on half of the deals and scored on the other half.

**Has the idea.** Score: the plain correlation of two yes/no columns (MCC), "the unit is above the cut" and "the situation holds": 1 perfect, 0 chance. The unit must cover the situation as well as keep to it. The cut is any of nine levels, from "on at all" to 0.8 of the unit's near-maximum, whichever suits the idea best. A net *has* an idea when its best unit scores 0.5 or more, and no lower than the same unit and cut do with any one word of the idea dropped. The last pages' score, which forgives a unit that covers only a sliver, is printed beside it as *keeps to it*.
The same is asked of every rule of one to three words, 3,714 in all, so an idea can be set beside its own *shorter rules*: the idea with one or two words taken away. For each idea we fixed the shorter rule commonest in the old nets (`short.json`). For the new ideas it is always a single word, and often a single input bit (*partner is winning* is one).

**Held still.** In a net that has an idea, hold that unit at its mean outside the situation. On the scoring half we read how much the unit itself moves the idea's play the way we said, and the loss in the situation, one word off it, and far from it. Beside it the net's 15 other units, and the *busiest* other: the one whose hold changes its own activation most in the situation. The unit was chosen for being on in the situation, so some of this is built in; the busiest other is the fair rival.

### Predictions
- **P1, primary.** The nets hardly ever have a neuron for a player's idea, and often have one for a broader distinction inside it. Over the 19 new ideas: the idea in under 5% of cases, and its shorter rule in at least 0.3 more, both intervals wholly so, nets and ideas both resampled. (Old 0.008 [0.000, 0.023] against 0.536; difference [0.38, 0.67].)
- **P2.** Ideas are not much likelier to have a neuron than random rules: ideas less decoys below 0.05, upper end and all. Both are so rare that this cannot say "no likelier". (Old +0.006 [-0.003, 0.021].)
- **P3.** The two known ideas come back: the first in more than 0.1 of nets, the second in more than 0.3, by the lower ends. (Old 0.26 [0.18, 0.34] and 0.52 [0.43, 0.60].)
- **P4.** Untrained nets have the 21 ideas in at most 1% of cases. (Old 0.)
- **P5.** Neurons speak of the table more than of my hand. Of the working rules of two or three words, those about seats, winner, suit led, count, voids and what is out are had more often than those that also need my hand, at the same ceiling, interval above 0. (Old 0.020 against 0.003, +0.017 [0.015, 0.019].)
- **P6.** The two known ideas, held still: the idea's play moves our way more than when the busiest other unit is held; the loss in the situation is larger than with the busiest other held; the loss far from it is smaller than with the others. Three intervals clear of 0. (Old +0.20, +0.05, -0.015.)
- **P7.** What the whole layer adds to the best single unit, in reading a new idea (a straight-line fit to all 16), is more than it adds in untrained nets, interval above 0. (Old +0.074; decoys +0.053.) If so, part of an idea is spread over the layer.

**No prediction**: the new ideas held still (19 pairs in 120 old nets, 13 of them one idea); whether ideas gain more from the whole layer than decoys do; layer 2; the units' negative sides; which rules are commonest.

### What each outcome says
- P1 holds: these small nets carve following coarsely, and a player's situation is met by several broad units, not one of its own. That is what the essay expects of small nets. It is news about our list, not a mess in the net. It speaks of situations; whether the net makes the *play* is another matter.
- P1 fails with many ideas found: the nets carve following the way players talk.
- P5 holds: what I can do with my hand is worked out later than the first layer, or is spread over it.
- P6 holds: where one neuron does do an idea, it does that play.

**Scope.** Small plain ReLU nets with no residuals or normalization, one position at a time, uniform beliefs, no history, one teacher (Walt), one player's list of ideas (Claude's), in these 30 words.

### Review before sealing
A fresh Opus reader read the essay, the last page, this plan and the code, and ran checks on the old nets. It found that our score forgave a unit that covers a sliver of the idea (over all hits the median unit caught 0.11 of its rule), so the bar is now plain MCC and everything was rehearsed again; that "no likelier than a random rule" could hardly fail; that the word-drop test hides coarse units, which gave us the shorter rules and the new primary; that a fit to 16 units beats one by construction, so P7 is set against untrained nets; and that the held-still test is partly built in. P5 is ours, from the old nets, after its reading. It has not seen this version.

**Sealed files** (sha256, first 16): `ideas.py` 4850f6f49ff0d54e · `decoys.py` 5e2afcc8559f9f16 · `find.py` e5cf3a9b8a5f65f6 · `grade.py` 7944570179368422 · `words.py` 2029a715f470c832 · `ceilings.py` 6ce362888acc408c · `common.py` 9e6e3258de7e7581 · `seat.py` 229810d4bce5d0a1 · `grow.py` 6e3d17a670f96c9b · `train.py` 879f823a873c6b6c · `rules.json` b5f4a4f362860a7b · `short.json` d789cebfd9337e58

## Results
Forty fresh nets. Sealed at ead6e59 (desk repo), before they were read.

| sealed | fresh nets | |
|---|---|---|
| **P1** new ideas under 5% | 0.014 [0.000, 0.038] | holds |
| **P1** their shorter rule, at least 0.3 more | 0.551 [0.391, 0.713]; difference [0.383, 0.692] | holds |
| P2 ideas less random rules, under 0.05 | +0.012 [-0.003, 0.039] | holds |
| P3 *partner's lead can be beaten*, lower end above 0.1 | 0.15 [0.05, 0.28] | **fails** |
| P3 *last, partner has it*, lower end above 0.3 | 0.53 [0.38, 0.68] | holds |
| P4 untrained nets, at most 1% | 0 of 840 | holds |
| P5 table rules less hand rules, same ceiling | +0.012 [0.009, 0.016] | holds |
| P6 the idea's play, against the busiest other unit | +0.25 [0.19, 0.32] | holds |
| P6 loss in the situation, against the busiest other | +0.030 [-0.039, 0.080] | **fails** |
| P6 loss far from it, less the other units' | -0.015 [-0.019, -0.012] | holds |
| P7 what the layer adds to its best unit, less untrained | +0.073 [0.065, 0.081] | holds |

### Idea by idea

| idea (when following) | nets with a neuron | its shorter rule | best unit's score | a fitted neuron's |
|---|---|---|---|---|
| known: third, partner winning, his tile no double | 0.15 | 0.93 partner is winning | 0.38 | 1.00 |
| known: last, partner winning | 0.53 | 0.93 partner is winning | 0.54 | 0.97 |
| partner ruffed (the same neurons as *last, partner winning*) | 0.15 | 0.93 partner is winning | 0.36 | 0.99 |
| partner leads trumps and has it | 0.07 | 0.93 partner is winning | 0.38 | 1.00 |
| they ruffed | 0.05 | 0.78 an opponent is winning | 0.24 | 0.99 |
| they lead trumps | 0 | 0.28 an opponent led | 0.30 | 0.98 |
| last, take it | 0 | 0.78 an opponent is winning | 0.25 | 0.79 |
| last, it is lost | 0 | 0.78 an opponent is winning | 0.31 | 0.86 |
| third, partner cannot be beaten | 0 | 0.93 partner is winning | 0.32 | 0.85 |
| second, out of the suit, with a trump | 0 | 0.40 I play second | 0.25 | 0.81 |
| right beat partner, I can take it | 0 | 0.60 right is winning | 0.21 | 0.80 |
| I hold the boss of the suit led | 0 | 0.33 an off suit was led | 0.16 | 0.38 |
| second and beaten | 0 | 0.40 I play second | 0.37 | 0.82 |
| ten on the table, they have it, I can take it | 0 | 0.78 an opponent is winning | 0.19 | 0.48 |
| nothing to follow with, they have it | 0 | 0.78 an opponent is winning | 0.30 | 0.81 |
| partner has it, left will ruff | 0 | 0.93 partner is winning | 0.12 | 0.43 |
| trumps led, I hold the 6-5, the 6-6 is out | 0 | 0.03 trump was led | 0.13 | 0.97 |
| defending, one trick sets them | 0 | 0 we are defending | 0.09 | 0.78 |
| bidding, one trick makes it | 0 | 0 we are bidding | 0.07 | 0.78 |
| last, bare trick, only a trump takes it | 0 | 0.10 I play last | 0.19 | 0.65 |
| last, two tiles take it | 0 | 0.78 an opponent is winning | 0.21 | 0.74 |

- **The 11 passes are mostly another rule's neuron** (second reader). *Partner ruffed*: six nets, and in all six the neuron already counted for *last, partner winning*; it fits *partner ruffed* at 0.50 to 0.56 and *partner is winning*, with or without *I play last*, at 0.63 to 0.94. *Partner leads trumps*: three nets, each with a better rule. *They ruffed*: two nets, one of them (355/15) the only neuron here whose best rule is one of our new ideas. Our word-drop test missed this because it keeps the idea's cut; each rule has to be given its own.
- **The dial.** Of the 21 neurons for *last, partner winning*, 16 fit plain *partner is winning* better, each at its own cut (0.75 to 0.96, against 0.55 to 0.74). The other five are best at the idea.
- **The shorter rule is mostly about who is winning.** For 11 of the 19 ideas it is, and has a neuron in 0.81 of cases; for the other 8, in 0.19. *Partner* and *an opponent is winning* are complements here, so these are few distinctions counted many times, and resampling ideas treats the repeats as independent. Random rules contain a common word too: the commonest single word inside one has a neuron in 0.32 of cases.
- **It is not that one neuron could not.** The last column is one neuron fitted to the idea by hand. For 16 of the 19 it scores 0.6 or more, and for five of them 0.97 or more.
- **It is not only our bar.** With the last pages' score, which forgives a neuron that catches a sliver of the situation, the new ideas are in 0.053 of cases, the random rules in 0.033.
- **Part of an idea is spread over the layer.** Read from all 16 units by a straight-line fit, a new idea scores 0.39 (untrained 0.19), against 0.23 for the best single unit (untrained 0.10). Random rules gain from the layer too (0.34).
- **Layer 2 has none of the new ideas** at the 0.5 score. It has *last, partner has it* in 0.20 of nets.
- **What the nets do have.** Of 2,920 rules of two or three working words, 28 are in a tenth of the fresh nets or more, none in untrained ones. The commonest are *I play last and partner is winning* (0.53); *right is winning and an opponent led* (0.28); *an opponent is winning, nothing still out can beat his tile, and a trump is still out* (0.28). Of the 28 commonest in the old nets, 0.64 are common again.
- **Table and hand.** The sealed difference is small and comes mostly from rules one neuron could do almost perfectly (ceiling 0.96 or more: 0.036 against 0.004). Between 0.9 and 0.96 it is 0.017 against 0.012, and below that both are under 0.01. Rules about seats, winner and suit led are had at 0.024. Adding *what is still out* brings it to 0.006, near the 0.003 of rules with my hand; in the old nets it had been 0.015. No rule with a contract word (who bid, how near the end is) reaches a tenth of the nets.

### Do the nets make the plays? (after the results)
In each situation, how likely is the idea's play, set beside rows one word off?

| idea | play | Walt's step | the nets' step | our words, added up |
|---|---|---|---|---|
| ten on the table | take it | +0.34 | +0.28 | +0.25 |
| partner ruffed | throw count | +0.26 | +0.21 | +0.11 |
| right beat partner | take it | +0.24 | +0.19 | +0.27 |
| nothing to follow with | throw count | -0.23 | -0.17 | -0.14 |
| last, it is lost | throw count | -0.22 | -0.14 | -0.09 |
| not worth a trump | trump | -0.15 | -0.11 | -0.06 |
| ruff second | trump | +0.14 | +0.14 | +0.13 |
| I hold the boss of the suit | take it | +0.22 | **-0.04** | +0.21 |

Over all 19 new ideas the nets' steps follow Walt's: correlation 0.91, slope 0.7; untrained nets 0.30 and 0.08.
**That does not show an idea at work** (second reader). The last column adds our 30 words up, each with a fixed weight, and joins none: fitted to Walt on the other half of the deals, it follows him as well (0.91, slope 0.66). *Ruff second* and *right beat partner* need nothing more. The nets do go beyond adding, by about half of what Walt does (slope 0.50, correlation 0.51); most clearly in *partner ruffed* (+0.10 of his +0.16) and *partner cannot be beaten* (+0.08 of +0.17).
**One play is missed outright**: *mine is the highest left in the suit led, so play it*. It is also the idea a fitted neuron does worst (0.38), since it needs the led suit, my tiles and every higher tile still out at once.
Walt himself does not always do what we said. He gives partner no more count when partner leads trumps, and he is no keener to take a trick because one trick settles the hand.

### Holding a neuron still
| idea | nets | its play moves our way | busiest other unit | is it the unit that moves the play most? | loss in the situation, one word off, far | share of the neuron's whole loss that falls in the situation |
|---|---|---|---|---|---|---|
| partner's lead can be beaten: trump | 6 | +0.23 | -0.16 | 6 of 6 | 0.106, 0.004, 0.003 | 0.78 |
| last, partner has it: count | 21 | +0.18 | +0.06 | 18 of 21 | 0.144, 0.036, 0.010 | 0.33 |
| partner ruffed: count (same neurons as the row above) | 6 | +0.25 | +0.07 | 5 of 6 | 0.148, 0.051, 0.016 | 0.13 |
| partner leads trumps: count | 3 | -0.03 | +0.02 | 0 of 3 | 0.062, 0.013, 0.001 | 0.59 |
| they ruffed: keep count | 2 | +0.04 | +0.02 | 0 of 2 | 0.047, 0.001, 0.000 | 0.76 |

Hold the neuron still and the idea's play drops by 0.18 to 0.25 for the first three; count, played 0.65 of the time by the nets when last with partner winning, does not vanish. For *partner's lead can be beaten* most of what the neuron is worth lies in its situation (0.78). For *last, partner has it* only a third does, as a dial for *partner is winning* should have it. The neuron was chosen for being on in the situation, so part of this is built in. On the *play* it beats the busiest other unit there; on the *loss* it does not clearly, so P6 fails in part.
The 38 pairs are 31 different neurons.

## What we make of it
- **For reading Lem.** A player's sentences are a poor way in. A blind reader who starts from a neuron's own rows can say what it does more often than not (the last page); our 19 sentences turned up one neuron in forty nets that is best described by one of them. The two tests are scored differently, so this is a direction, not a ratio.
- **For the essay.** It says small nets have broad neurons, and warns against looking for Brooklyn in Tokyo. Both fit. *Partner is winning* is one bit of the input, so a neuron for it is no feat; what is of interest is the dial, one broad distinction graded by a related one (*and I play last*). We have shown it is graded, not how it grew.
- **What this does not say.** That the net is messy, or that it lacks our ideas. Read from the whole layer, they are partly there.
- **Next.** Test the dial on new seeds, sealed: is it one distinction graded by my seat, and does it grow from *partner is winning* outwards? Then follow *they have it, I am last, I cannot beat it* through the net: no neuron passes for it, every net plays some of it, and more than a third of the nets' step (-0.05 of -0.14) is beyond adding words up.

**Later the same day** ([[lem-dial-2026-12-28]]): the dial, sealed, is in 34 of 40 new nets. It adds *partner has it* and *I play last* at about three to one; the winner is learned first and the seat soon after.

**And then** ([[lem-trace-2026-12-28]]): *last, it is lost* traced through the net. In the situation itself the nets do no better than added words (0.22 and 0.23); they vote for tiles that beat the one on the table, and the filter for legal tiles does the rest. *I hold the boss* is mostly missed because the net handles any choice within an off suit poorly: those rows are 2.9% of its lessons, and shown five times as often they are played.

**Evidence:** `scratch/lem/ideas-2026-12-28` on Jason's Mac (scripts, nets, tables); the public upload waits on a Hugging Face login. Sealed at ead6e59.

**Review.** Before sealing, one fresh Opus reader who had read the essay (see the plan). After the results, a second, who also read it and checked the numbers. They were right and five readings were not. We had written that *partner ruffed* was a new neuron, that *last, partner winning* was a neuron of its own, that a held neuron's play goes and little else, and that the nets play our ideas without a neuron, with no test of the plainer rival; and we had not said that the broader distinction is mostly one distinction. The dial is its finding. We ran its scripts again and got its numbers. Nobody has reviewed this version.
