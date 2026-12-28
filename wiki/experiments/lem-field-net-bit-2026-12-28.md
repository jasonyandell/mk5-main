---
title: "One input bit mends a rare play in a net of Zeb's field net's size; so does doubling the net, which mends much else (Lem)"
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

Part of THE ALREADY-CLEAN TEST ([[clean-neurons-42]]). It answers the question left by [[lem-trace-2026-12-28]].

**The short answer: yes, but only a little. Told *I am out of the suit led*, nets of 128 and 64 units lose 0.332 points a play against 0.339, over all plays with a choice. On the rare play the bit was meant for they lose 0.23 against 0.33. Nets twice as wide in both layers, told nothing, reach 0.24 on that play and 0.279 over all (found after the results). The play is missed for want of room and practice, not for want of the fact.**

- **For Zeb's field net.** Averaging the last three saved weights gains at least about as much as the bit, with no change to the net. No game was played here.
- **Zeb's shipped net has much less of the small nets' trouble.** On these rows its best tile takes the trick 0.87 of the time, Walt's 0.88, a 16 by 8 net's 0.74.
- **What a net that is not told lacks there is mostly one number** (after the results): it ranks the tiles nearly as well as a told net, and leans a little too far from taking the trick.
- **No single unit stands for the fact in a net that is not told**, even allowing a different unit for each suit.

## The plan, sealed before the fresh nets were read

### Where we were
Nets of 16 and 8 units often miss a rare play. An off suit is led, I follow suit, they have the trick and I can take it or not: Walt takes it 0.81 of the time, the nets 0.53. One input bit, *I am out of the suit led*, brought 0.72. Zeb's field net (128 and 64 units, 3.9 million rows) has no such bit. Would it help there?

**First look (not sealed).** On 5,997 such rows from deals it never saw, by its best tile, Zeb's shipped net takes the trick 0.87 of the time, Walt 0.88, a 16 by 8 net 0.74. Regret is 0.37 points a play, against 0.33 over all following rows and 1.14 for the small net. The rows hold 2.4% of its regret. So the miss is much smaller there, not gone.

### The nets
128 and 64 ReLU units, one head, the field net's rows (five pours, leading and following in their natural mix) and target, 450,000 steps of 256 rows, about the shipped net's length. Arms:
*plain*; *out*, told *I am out of the suit led*; *noise*, told that bit from another following row; *legal*, told which tiles I may play (28 bits). These four share a start and every batch. *w160* is plain with 160 first-layer units for 128: same batches, own start, a yardstick. *often* is plain with the 1.9% of rows where an off suit is led and I follow with a choice (whoever has the trick) five times as often: same start, own batches.
**Read on** 434,535 held-out rows with a choice (every tenth deal). *Loss*: beyond Walt's own. *Regret*: points of mean margin between Walt's best tile and the net's. *Rare rows*: the 5,997 where they have it. The weights read are the mean of those saved at 400,000, 425,000 and 450,000 steps; the last ones alone are a second reading.
**Can the fact be read in the net?** On following rows with an off suit led: the area under the curve (0.5 a coin) of a straight-line fit on layer 1, for each led suit by itself, and of the best single unit; fitted or picked on half the deals, scored on the rest.
Pilot: seeds 460 to 463. Fresh: sixteen seeds, 490 to 505, training as this is sealed; no net or log of theirs has been opened. Intervals: t over seeds, paired by seed.

### Predictions
- **P1, primary.** The bit helps and a useless bit does not: *out* less *noise*, loss on following rows, upper end below 0. (Pilot -0.0028 of 0.078.)
- **P2.** *Out* less *plain*, loss over all rows, upper end below 0. (Pilot -0.0020 of 0.083.)
- **P3.** Rare rows, regret, upper end below -0.05. (Pilot -0.108 of 0.329. A replication.)
- **P4, primary.** Room and the bit mend different things. *w160* less *plain*: (a) loss over all rows, upper end below 0 (pilot -0.0031); (b) regret on the rare rows, whole interval within 0.05 of 0 (pilot -0.006). (c) *Out* less *w160*, regret on the rare rows, upper end below -0.05 (pilot -0.102).
- **P5.** Over all rows the bit is no better than the 32 units: *out* less *w160*, loss, lower end above -0.0005. (Pilot +0.0011.)
- **P6.** *Often* buys the rare rows with the others: (a) their regret less *plain*, upper end below -0.08 (pilot -0.131); (b) loss over all rows, lower end above 0 (pilot +0.0014).
- **P7.** Averaging the last three saved weights helps a plain net for nothing: loss over all rows, less the last weights alone, upper end below -0.0015. (Pilot -0.0024.)
- **P8.** Training does not sharpen the fact: (a) the fit within a suit, *plain* less its untrained start, upper end below 0 (pilot 0.960 against 0.978); (b) *plain*'s best single unit, upper end below 0.75 (pilot 0.70; in *out* nets 0.93).

### What each outcome says
- P1 or P2 fails: at this size the bit has no use worth showing; leave the inputs alone.
- P1, P2 and P5 hold: a small real gain, which a little width buys as well.
- P4b and P4c hold: more units do not find the rare play; the bit does.
- P8 holds: no unit of a plain net stands for the fact. That is not to say it is absent: a line reads it at 0.96.

**Scope.** Plain ReLU nets, one teacher, imitation of Walt only. No game is played, so nothing is said about strength. Nothing here tests packing.

### Review before sealing
A fresh Opus reader read the essay, the last page, this plan and the code, and tested the pilot. It found that our random keys gave the four groups of fresh seeds the same batches, 4,000 steps apart. Those nets were deleted unread, the keys mended, and new seeds taken. It also showed that training longer gains more than the bit (so 450,000 steps, not 200,000), that averaged weights read steadier, that our margins were as wide as the gain (P1 is new), that we compared two measures in the first look, and that one line across all suits is the wrong test of P8. It has not seen this version.

**Sealed files** (sha256, first 16): `cols.py` 9e1642f13305a03e · `train.py` d803fc9a9b3760c4 · `look.py` 480f54a34bf74292 · `fact.py` 50d5633e763764ac · `grade.py` 3701da9073180167 · `show.py` 01e6f0d306f8eff8 · `ideas.py` 4850f6f49ff0d54e · `common.py` 9e6e3258de7e7581

## Results
Sixteen fresh nets an arm. Sealed at 66183b8 (desk repo), before they were read. Every sealed prediction held.

| sealed | fresh nets | |
|---|---|---|
| **P1** *out* less *noise*, loss on following rows, below 0 | -0.0017 [-0.0024, -0.0010] | holds |
| P2 *out* less *plain*, loss over all rows, below 0 | -0.0017 [-0.0022, -0.0013] | holds |
| P3 the same, regret on the rare rows, below -0.05 | -0.105 [-0.120, -0.090] | holds |
| **P4a** *w160* less *plain*, loss over all rows, below 0 | -0.0029 [-0.0034, -0.0024] | holds |
| **P4b** the same, regret on the rare rows, within 0.05 of 0 | -0.016 [-0.034, 0.002] | holds |
| **P4c** *out* less *w160*, regret on the rare rows, below -0.05 | -0.089 [-0.104, -0.075] | holds |
| P5 *out* less *w160*, loss over all rows, above -0.0005 | +0.0012 [0.0008, 0.0016] | holds |
| P6a *often* less *plain*, regret on the rare rows, below -0.08 | -0.127 [-0.140, -0.115] | holds |
| P6b the same, loss over all rows, above 0 | +0.0008 [0.0003, 0.0014] | holds |
| P7 averaged weights less the last, *plain*, loss, below -0.0015 | -0.0025 [-0.0027, -0.0024] | holds |
| P8a line within a suit, *plain* less untrained, below 0 | -0.020 [-0.023, -0.016] | holds |
| P8b *plain*'s best layer-1 unit, below 0.75 | 0.70 [0.69, 0.71] | holds |

| averaged weights | plain | noise | out | legal | often | w160 | a legal tile at random |
|---|---|---|---|---|---|---|---|
| loss, all rows | 0.0838 | 0.0833 | 0.0820 | 0.0814 | 0.0846 | 0.0809 | |
| regret, all rows (434,535) | 0.339 | 0.338 | 0.332 | 0.330 | 0.342 | 0.329 | 2.45 |
| regret, I lead (150,000) | 0.388 | 0.386 | 0.383 | 0.379 | 0.395 | 0.375 | 2.48 |
| regret, following (284,535) | 0.313 | 0.312 | 0.305 | 0.304 | 0.315 | 0.305 | 2.44 |
| regret, rare rows (5,997) | 0.333 | 0.338 | 0.228 | 0.255 | 0.205 | 0.317 | 3.39 |
| best tile takes, rare rows (Walt 0.877) | 0.862 | 0.856 | 0.924 | 0.887 | 0.899 | 0.861 | |

- **P4 holds and we read it wrongly.** The plan said it would mean that more units do not find the rare play. It meant only that 32 more in the first layer gain less than 0.05 points there. They do help: loss on the rare rows falls by 0.0054 [0.0029, 0.0079], about as large a share as elsewhere. Much more room mends it, as the next table shows.
- **Where the bit's gain lies.** Of *out*'s gain in loss over *plain*, 14% is on the rare rows, 63% on other following rows, and 23% where I lead. There the bit is always off, so that part is no information from the bit; against *noise* it is not clear of 0 (-0.0006 [-0.0020, 0.0007]).
- **A told net leans towards taking.** On the rare rows its best tile takes 0.924 of the time, Walt's 0.877. It gains where Walt takes and loses a little where he does not.
- **One bit against 28.** All the legal bits do no better than the one over all rows (-0.0006 [-0.0014, 0.0002], loss) and worse on the rare rows (+0.028 [0.016, 0.039], regret).
- **The net relies on the bit.** Turned upside down on following rows, it costs 0.63 points a play [0.58, 0.68], and 4.3 on the rare rows, more than a legal tile at random loses.
- **Averaging against the bit.** For *plain* nets averaging takes 0.0094 [0.0086, 0.0103] off the regret, the bit 0.0076 [0.0051, 0.0101]. The difference is clear in loss (0.0008 [0.0003, 0.0013]) and not in regret (0.0018 [-0.0011, 0.0047]). The likely reason is a learning rate that never falls; we have not tried one that does.
- **Can the fact be read?** (Layer 1, last weights.) Within one led suit a straight line tells it at 0.96 in *plain* nets, 0.98 in their untrained starts, 1.00 on the raw inputs. So it is there to be read, and training does not sharpen it. The best single unit reaches 0.70, and 0.92 in *out* nets.

### Found after the results
**Room.** Regret on held-out rows, nets told nothing, but for the row in italics:

| units | nets | rare rows | all rows |
|---|---|---|---|
| 128 and 64 (*plain*) | 16 | 0.333 | 0.339 |
| 160 and 64 | 16 | 0.317 | 0.329 |
| 256 and 128, trained for this table | 4 | 0.238 [0.222, 0.253] | 0.279 [0.276, 0.281] |
| *the bit, 128 and 64* | *16* | *0.228* | *0.332* |
| 128 and 64, Zeb's shipped net (last weights) | 1 | 0.372 | 0.350 |
| 512 and 256, its sister of October (last weights) | 1 | 0.182 | 0.260 |

**One number.** Add one constant to the scores of the tiles that take the trick, on the rare rows only, fitted on half the deals (0.27 on average). On the other half *plain*'s regret there falls from 0.348 to 0.248, *out*'s from 0.241 to 0.227. So the constant closes about nine tenths of the gap. It is a diagnosis, not a repair: our tool knows which rows are rare and which tiles take.

**One unit for each suit.** The best unit picked for each led suit by itself reaches 0.76 in *plain* nets (4 nets), 0.70 untrained, 0.71 for the best input bit, and 0.91 in *out* nets.

## What we make of it
- **For reading Lem.** A net can play by a fact with no unit for it. At this size the fact is spread over the layer, and what was missing on the rare play was mostly the size of a push.
- **For the essay.** It expects a net with less room to be coarser, not tangled. A rare play that improves step by step with room fits that. Nothing here tests packing.
- **For the Players desk.** Leave the field net's inputs alone. If one is trained again, average its last weights: it costs nothing. Width gains far more than the bit in copying Walt, but the arena has already been asked about that: with the 128 by 64 net in the other seats Zeb won 51.0% of 384 games against the same opponent, with the 512 by 256 net 51.6% ([[scenario-player]]). A match that size cannot see a gain ten times the bit's.

**What went otherwise than planned.** The Mac was busy, and all six runs of seeds 498 to 505 stopped at our time limit; they went on from their saved state to 450,000 steps. Seeds 498 to 501 had been read by script before that; those reads were not opened, and were made again.

**Evidence:** `scratch/lem/bigbit-2026-12-28` on Jason's Mac (scripts, nets, tables); the public upload waits on a Hugging Face login. Sealed at 66183b8.

**Review.** Before sealing, one fresh Opus reader who had read the essay (see the plan). After the results, a second, who also read it. The printed numbers were right and the headline was not: we had written that more units do *not* mend the rare play. It found the 512 by 256 net that does, the constant, the test of one unit for each suit, and the arena's earlier answer; it also corrected where the gain lies and how averaging compares. We ran its scripts again, got its numbers, and then trained the four nets of 256 and 128. Nobody has reviewed this version.
