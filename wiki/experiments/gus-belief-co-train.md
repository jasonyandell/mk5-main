---
title: Gus Belief Co-Train + q-bootstrap-belief Mode (§21)
kind: experiment
first_seen: 2026-04-22
last_updated: 2026-12-26
status: complete
---

## Summary

Two findings from §21: (1) belief top-1 equals what the rules alone say (39.184%), which
§21 took for a ceiling and is not one ([[belief-bayes-ceiling]]); (2) joint co-training belief + world_encoder +
Q_head with distribution target slightly worsens q-bootstrap regret; but sampling worlds
from belief at inference (q-bootstrap-belief) gives 0.655 — the closest any look-ahead
has come to the 0.551 direct baseline. (commit messages @ 548d32a, cf8ff79)

## Belief at the rules-only line (§21 — 548d32a)

The argmax of the oracle's own sampled worlds on `corpus_eval_20.pt` names **39.184%** of the
hidden dominoes, and Gus v3's belief head names the same 39.184% there. The commit read that
as a head at its theoretical maximum. The worlds are uniform over the deals the rules allow,
so the number is what the rules alone say. On 200 fresh deals a reader of the plays passes it
by 3.6 points and Gus is 2.1 below it ([[gus-clean-deck-2026-12-26]]).

**Reorientation taken in April**: work on posterior *shape* (calibration), not top-1
accuracy. §15 showed distribution-target training closes 47% of the KL gap. The open
loop is co-training belief + world_encoder + Q_head jointly so that better calibration
propagates to look-ahead value estimates.

## Co-train experiment (cf8ff79)

**Setup**: frozen trunk + π_me + V_head; unfrozen belief + world_encoder + Q_head;
distribution target for belief (not one-hot truth).

**Script**: `gus/train/train_belief_q_joint.py`

**Results**:

| Metric | Before | After | Delta |
|---|---|---|---|
| Belief KL | 0.084 | 0.067 | −20% |
| q-bootstrap regret | 0.685 | 0.718 | +5% (worse) |

Belief KL improvement is real but downstream q-bootstrap regret worsens slightly.
Q_head was already at a sweet spot calibrated to the original belief's output distribution;
perturbing belief upsets that equilibrium. The "co-training propagates calibration"
hypothesis is falsified on this setup. (commit message @ cf8ff79)

## Unexpected win: q-bootstrap-belief mode

**New inference mode**: sample worlds from the belief head at inference, rather than
reading from the oracle corpus.

| Mode | Regret |
|---|---|
| Direct π_me (baseline) | 0.551 |
| **q-bootstrap-belief (original adapter)** | **0.655** |
| q-bootstrap (corpus worlds, original adapter) | 0.685 |
| co-trained adapter (belief-sampled / corpus) | 0.679 / 0.718 |
| Full-rollout look-ahead modes (§20) | 1.645–2.350 |

0.655 is the closest any look-ahead variant has reached to the 0.551 direct baseline —
a 19% gap (belief-sampled worlds beat corpus worlds 0.655 vs 0.685, a 4.4% relative improvement). This mode uses `gus/model/sample_worlds.py` (the symmetry-checker wrote it
off-plan; it turned out to be exactly what this experiment needed). (commit message @ cf8ff79)

Note: `gus/PRACTICALITIES.md` §20 and `gus/MORNING4_STATUS.md` (both @ 233b7dc5) report 0.679 for
original-adapter corpus-worlds q-bootstrap where §21's A/B table says 0.685 —
presumably different runs/configs. The §21 A/B (0.655/0.685 vs 0.679/0.718) is
authoritative for this experiment.

## §22 — "What you do past belief"

With belief taken to be at its limit, §22 asked what 42-craft remains: acting well given
uncertainty that will not resolve. §22 identifies extractable analytics from the existing corpus
(outcome-variance, action-choice fragility, belief-limited high-impact decisions) and the
research question: π_me commits to one meta-strategy ("play for the mode of the marginal")
where humans use several (mode, signal, hedge, gamble). A richer student could output a
meta-strategy distribution; training data already exists in the oracle's per-world tensor.
No code written at the time. (commit message @ 94d8646) The extractable analytics ran
three days later as [[gus-drama-atlas]]; see [[past-belief-future-direction]].

## Links

[[gus]] · [[regret-eval]] · [[gus-lamir1-mode-comparison]] · [[gus-belief-calibration-diagnostic]] · [[joint-world-tensor]]
