---
title: "Neurons as an Interpretable Basis: what it changes for Lem's next instrument"
kind: topic
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Design note from a full read of the companion method paper to [[clean-neurons-42]]: *"Neurons as an Interpretable Basis"* (Tigges, Kowal, McGrath, Lewis, Cammarata; Goodfire, 2026-11-10; local copy only, summarized in our own words with no long quotes).

The paper studies Qwen3.6-35B-A3B (40 layers, SwiGLU MoE, 5.26M neurons) and builds a three-part method: (1) locate the causally active activation band by ablation, (2) count computational modes per neuron-pole by clustering upstream/downstream circuits and weighting modes by ablation KL damage, and (3) grade natural-language descriptions by prediction, mode classification, blind synthesis, and causal simulation recovery. Below is what transfers to Lem's 2-layer integer ReLU field nets (`zeb/net/margin_d250k_h128x64.fnet` at 192 units; squeezed 16×8 at 24 units; hand-written 150×124), what does not, what changes in `lem/probe/names.py`, and a concrete test design for ablation-based mode counting.

**Status: Step 0 measured; the Step 1 and 2 calibration gate has run and failed (both 2026-12-27, below), so no trained net has been mode-counted.** Written by Neon (roster 0052), reviewed against the paper, `lem/` and the experiment pages by Opus (roster 0055). The review changed four things:
- **The calibration gate could not have run (now wired).** The hand net's unrelated-OR decoy is a unit *nothing reads* (`with_decoys` in `lem/handnet.py`), so ablating it does no damage and its damage shares are 0/0. `with_calibration()` and `CALIBRATION_SPECS` in `lem/handnet.py` (roster 0190) now wire both versions of the unrelated-OR decoy (`cal-or-shared` with one shared reader and `cal-or-split` with two disjoint context-gated readers) and all seven graded dials from `lem/probe/names.py` (`CONTROLS`) to explicit layer-2 readers and tile votes, leaving `build()` and `with_decoys()` unchanged.
- **The hand net cannot test activation bands (now covered by wired graded dials).** Its base units are exactly 0 or 1, so every quantile band is the same rows. The seven graded `CONTROLS` wired in `with_calibration()` provide non-degenerate activation bands with exact integer arithmetic and causal downstream damage.
- **Two of the three "known single-job" units were not safe to predict** (L1 13 and L1 14, below).
- **[[lem-names-by-width-2026-12-27]] landed in the meantime.** It already names from strong rows, grades on *strong* rather than *open*, and put graded dials in `names.py` (`CONTROLS`). Section 2 marks what that covers.

The merge cosines and the temperature were chosen by the gate's run, the cosines by a tie-break. The gate's own bars (`N_eff`, shares) are proposals.

## 1. Architectural differences that govern translation

| Axis | Paper (Qwen3.6-35B-A3B) | Lem field nets (`lem/probe/net.py`) |
|---|---|---|
| Nonlinearity | Bipolar SwiGLU (`silu(gate) * up * w_router`); never truly 0 while routed; 4 quadrants including double-negative Q3 | Unipolar ReLU (`a = max(z >> s, 0)`); `a == 0` is a true off state; no Q3/Q4 regime |
| Poles | Both `+` and `−` poles write to the residual stream | Only `+` (`a > 0`) writes downstream; `−` (`z < 0`, `a == 0`) is a shut-off/restraint gate |
| Depth & routing | 40 layers, residual stream, thousands of upstream/downstream neurons per unit | 2 hidden layers, no residual stream: L1 reads ~220–300 binary `field-v2` bits and writes to L2 (8 or 64 units); L2 reads L1 (16 or 128 units) and writes to 28 canonical tile scores |
| Sparsity | ~92.2% of routed activations ablatable (layer top-320/4,096, roughly p97/3) with light fine-tuning recovery | Whole-unit curve (`lem/probe/ablate.py`) needs 165/192 units for 0.95 pick fidelity; about 80% of a trained 192-unit net is already off on a given row, and to keep 0.95 of picks only the weakest 5 to 10% of the remaining firings can go (Step 0) |

Because our nets are 2-layer ReLU MLPs without RMSNorm or attention, **input and reader attributions are exact**—not first-order Taylor approximations. Conversely, any method that relies on SwiGLU quadrants, router weights, or top-50 neuron set overlap must be adapted to our layer widths (8–128) and exact integer arithmetic.

## 2. Method comparison vs. `lem/probe/names.py` and [[lem-names-that-can-lose-2026-12-27]]

### A. Which activations matter (effective causal band)
- **Paper:** First proves empirically that weak activations carry little causal weight and that the extreme tail (p97/3 overall; p99.9+ for ~73% of single-neuron ablation KL damage) carries the work. Every downstream metric (detection, mode classification, simulation) is then reported **stratified by activation band**, showing that precision and mode purity rise sharply with activation strength.
- **In [[lem-names-that-can-lose-2026-12-27]]:** `lem/probe/names.py` graded `Facts.eval` with a single global `auc(midranks(z), mask)` across all 434,535 rows' pre-activations `z`, plus unweighted activation `coverage`, and evaluated `compile_position` drives against a borrowed `0.3 * max_heldout_a` threshold.
- **Where the gap bit us:** In [[lem-names-that-can-lose-2026-12-27]], 5 of 12 failing drawn names (L1 7, 123; L2 23, 35, 58) scored 0.79–0.998 global AUC yet 0/25 strong drive positions. Global AUC over `z` rewards naming where a unit is *open* (`a > 0`) rather than what drives its *causally consequential tail*.
- **Since then:** [[lem-names-by-width-2026-12-27]] names from each unit's strongest rows and scores the predicate against *strong* (half the 99.9th percentile). That closes most of this gap for on/off names. The cut is still a convention, not a causal band.
- **Change for Lem:**
  1. Measure the within-unit activation-band sparsity curve on our 24- and 192-unit nets (extending `lem/probe/ablate.py` from whole-unit zeroing to thresholded activation zeroing) to replace both cuts (`0.3 * max`, half of p99.9) with an empirically grounded causal band. **Done for the whole net (Step 0): a net-wide cut gives no such replacement.** Cutting every unit at 0.3 × its maximum changes over 40% of the picks. One unit's own band is untested. Until it is, *strong* describes what drives a unit hardest, not all that matters.
  2. Report `lem/probe/names.py` metrics (`auc`, `coverage`, drive rates) **stratified by activation band** (all rows vs. active `a > 0` vs. top-10% and top-1% of active rows), so an open-boundary name cannot masquerade as a strong-regime explanation.

### B. Counting modes per unit by ablation
- **Paper:** Computes computational function *before* semantics. It profiles each strong firing by its upstream input contributions (TF-IDF weighted, split into drivers and opposers), clusters firings via kNN + Leiden into subcircuits, merges subcircuits that share both upstream inputs and downstream readers, groups subcircuits into semantic modes, and weights each mode by its **ablation KL damage** (over a sample balanced across the strong bands, so not by how often each band occurs). Raw mode count is misleading: 69% of poles have either one mode (47%) or a single mode causing ≥90% of ablation damage, and many secondary modes do almost no damage per firing (though in only 37% of multi-mode poles is that imbalance beyond the reshuffling noise). It also checks **reader separation**: whether downstream readers actually distinguish the modes via context priming.
- **Lem today:** `lem/probe/names.py` only measures `coverage` (share of total `a` inside one predicate), which [[lem-names-that-can-lose-2026-12-27]] already notes cannot distinguish a narrow name on one job, harmless low-activation spillover, and a true second job. Meanwhile, `lem/probe/causal.py` (`downstream`) and `lem/probe/unit.py` already compute per-row ablation effects (move-pick flips and teacher regret delta) and input/reader weights, but never cluster firings by circuit or attribute ablation damage to modes.
- **Change for Lem:** Add a circuit-first, ablation-weighted mode counter (Section 3–4 below) so we measure effective causal modes (`N_eff`, inverse Simpson index over ablation damage shares) and reader separation directly, rather than guessing from unexplained `coverage`.

### C. Scoring descriptions by predicting and simulating the neuron
- **Paper:** Grades descriptions on four escalating held-out tests: (1) binary detection against random and same-expert controls, (2) mode classification from text vs. downstream readers, (3) iterative input synthesis, from the description plus activation feedback but no examples (beating the 10B-token corpus max on 94% of poles), and (4) **causal simulation**—predicting a 10-level graded activation at each token from the description alone, mapping levels to activations via a disjoint-split isotonic lookup table, splicing simulated activations into the forward pass, and scoring the **fraction of ablation KL damage restored** relative to a 10-level oracle ceiling (73% at p99.9+). Descriptions are generated by an iterative research agent using examples + circuits + dev-split feedback, then frozen for held-out scoring.
- **Lem today:** `lem/probe/names.py` has two graders and a control set:
  - Binary `Facts.eval` + `auc`/`coverage`/`mcc` (closest to detection). It passed on eight control dials, seven of them graded, but only as "is it strong?", never "how strong?".
  - One-shot `compile_position` (5 drive / 5 near / 5 far, no feedback loop; in the first study 0/25 beat the held-out max, and 5 drives per unit is too noisy).
  - **Missing:** causal simulation recovery (`downstream` replacement) and any graded-value language for dials.
- **Change for Lem (`lem/probe/names.py` v2):**
  1. **Add graded causal simulation to `lem/probe/names.py`:** `Facts.eval` already computes integer quantities (`n_hand`, `need`, `slack`, `doubles`, `count_in_hand`, `count_on_trick`, `trick_no`) before `truth()` forces a boolean. Add a graded evaluator (`Facts.eval_level`, returning a bounded integer/float score `0..9` or piecewise predicate levels) + a disjoint-split **isotonic level-to-activation table** (level 0 pinned to 0 for `a == 0`). Extend `lem/probe/causal.py:downstream()` to accept a per-row activation vector `values: np.ndarray` and score **causal damage recovery**:
     $$\text{recovery} = \frac{D_{\text{zero}} - D_{\text{sim}}}{D_{\text{zero}} - D_{\text{oracle-10}}}$$
     using both legal-move policy KL and teacher regret delta (`regret_of(out)`), overall and in the top causal band. This tests the *degree* a dial's name claims, which no Lem test does yet. Use KL as the main score: a unit whose ablation barely moves regret, or improves it, makes the regret denominator zero or negative. The prediction: on graded control units that something reads, a true dial description should recover near 100% of the 10-level oracle ceiling on held-out deals, while a binary-only predicate leaves large residual damage and swapped descriptions recover ~0%.
  2. **Keep `compile_position` blind, raise drives to 10–15/unit, and separate one-shot from iterative synthesis:** Keep one-shot blind drives/near/far as the strict name-only check (no feedback); optionally add a bounded iterative-feedback synthesis check only to test whether a description locates the true activation peak on discrete `field-v2` inputs.
  3. **Give the namer circuits and strong bands, keep the grader blind:** The width study's namer already reads top-band rows, and the desk's next step lets it revise. What the paper adds is the circuit: show it those rows alongside exact input votes (`w1 * x` or `w2 * a1`) and downstream push (`w2`, `w3`) on a fit split, then freeze the name for the blind `names.py` grader on unseen deals.

## 3. Does ablation-based mode counting apply to our 24- and 192-unit 42 nets?

**Yes—with three concrete adaptations for 2-layer ReLU MLPs.** In fact, attribution is cleaner here than in a 40-layer transformer because there is no attention or RMSNorm between adjacent layers:

1. **Exact input and reader profiles (no Taylor approximation):**
   - **Layer 1 unit `j`** (on active rows `a1[i, j] > 0`):
     - *Input profile `u_in(i)`*: exact per-feature contribution `w1[:, j] * x[i, :]`, split into positive drivers and negative opposers, TF-IDF weighted across the unit's active rows, L2-normalized.
     - *Reader profile `u_out(i)`*: exact Layer-2 activation shift under zero-ablation, `Δa2[i, :] = a2_base[i, :] - a2_abl(j)[i, :]`, L2-normalized.
   - **Layer 2 unit `j`** (on active rows `a2[i, j] > 0`):
     - *Input profile `u_in(i)`*: exact L1 contribution `w2[j, :] * a1[i, :]`, same driver/opposer split + TF-IDF + L2-norm.
     - *Reader/output profile `u_out(i)`*: `w3[:, j]` is fixed across rows, so the **legal-move mask** acts as the contextual primer selecting which tile logits matter. Use the exact legal-masked probability shift `Δp[i, :] = softmax(out_base_legal / T) - softmax(out_abl_legal / T)` (zeroed on illegal slots, L2-normalized).
2. **Adaptation for 192-unit (128×64) vs. 24-unit (16×8) width:**
   - **192-unit (128×64):** 220+ inputs → 128 L1 → 64 L2 → 28 tiles is wide enough for kNN + Leiden clustering on `u_in` and cosine-based cluster merging on `(u_in, u_out)`.
   - **24-unit (16×8):** L2 has only 8 readers and L1 has only 16 inputs to L2, so the paper's "top-50 overlap ≥ 30%" merge rule is impossible. Replace top-50 set overlap with **centroid cosine similarity** on full `u_in` and `u_out` vectors (`cos_in ≥ τ_in` and `cos_out ≥ τ_out`, calibrated on hand-net controls). This makes the exact same pipeline run unchanged on both 24- and 192-unit nets.
3. **ReLU `−` poles require clamping, not zeroing:**
   - Zero-ablation only acts on `+` pole rows (`a > 0`). For `−` poles (restraint/shut-off gates, such as L1 13 and L1 1's second-trump kill in the unit papers), cluster the `z < 0` negative input profiles and weight modes by **clamp-on damage** (setting `a` to its p90 active value or `+σ` via `lem/probe/causal.py:downstream`), keeping `+` and `−` mode counts separate.

## 4. Concrete test design: ablation-based mode counting on 24- and 192-unit nets

Settle thresholds on the controls and seal them before scoring trained nets (per `desks/lem/CARD.md`).

### Step 0 — Effective activation band (sparsity check): measured 2026-12-27
**To keep 95 of 100 picks, only the weakest 5% (24 units) to 10% (192 units) of firings can go. By value the nets forgive more: with the weakest quarter cut, 192 units keep about 97% of their advantage over a net with every unit off, and 24 units keep 86 to 94%.**

`lem.probe band` gives every unit its own cut and sets its activations below the cut to 0, in all units of both layers at once, with the second layer recomputed from the cut first. Cuts are exact integers taken from 70% of the deals and graded on the other 30% (7,500 deals, about 130,000 rows, every one a real choice). *Same pick* is how often the net still plays the same tile. *Regret rise* is the relative rise in the teacher's regret. The effective band starts at the highest cut that keeps 95% of picks and raises regret by at most 5%.

| Net | Band starts at, % of max | Band starts at, active percentile | Weakest 25% cut: same pick | regret rise | Cut at 30% of max: same pick | regret rise |
|---|---|---|---|---|---|---|
| 24 units (16×8), seed 0 | 3 | 5 | 0.801 | +29% | 0.551 | +103% |
| 24 units, seed 1 | 3 | 5 | 0.766 | +27% | 0.576 | +83% |
| 24 units, seed 2 | 3 | 10 | 0.821 | +16% | 0.557 | +112% |
| 192 units (128×64), seed 0 | 3 | 10 | 0.868 | +14% | 0.579 | +142% |
| 192 units, seed 1 | 3 | 10 | 0.879 | +10% | 0.557 | +181% |
| 192 units, seed 2 | 3 | 10 | 0.865 | +15% | 0.543 | +180% |
| 192 units, shipped (margin target) | 5 | 10 | 0.866 | +10% | 0.569 | +151% |

Deal intervals are at most ±0.003 on picks and ±0.07 on the regret rises shown (relative), so the seeds are the real spread. The percentile grid jumps from 10 to 25, so each edge lies somewhere above the number shown. The shipped net's 5 is a knife edge, not a difference: it keeps 0.952 there, and the others 0.943 to 0.950. With every unit off, a net keeps 0.35 to 0.40 of its picks: that is the floor. The grid asked for (5, 10, 20, 30, 50% of maximum; active quantiles 25, 50, 75, 90) would have reported a band for the shipped net only, at 5%; we added the lower cuts (1, 2, 3%; 2, 5, 10) before running.

Share of the net's advantage over all-units-off that survives the cut (added after the results):

| Weakest firings cut | 192 units (4 nets) | 24 units (3 nets) |
|---|---|---|
| 25% | 0.96 to 0.97 | 0.86 to 0.94 |
| 50% | 0.82 to 0.85 | 0.64 to 0.70 |
| 75% | 0.40 to 0.52 | 0.29 to 0.37 |

- **Is the 24-unit net less activation-sparse? Yes, on both counts.** On an average row 10 to 12 of 24 units are on (about 45%), against 38 to 41 of 192 (about 20%). And at the same share of firings cut, 192 units keep more picks in all three seed pairs (by 0.04 to 0.11 at 25%, 0.07 to 0.11 at 50%). Untrained nets of the two sizes show part of that second gap (0.02 to 0.03 at 25%, 0.04 to 0.07 at 50%), so some of it is only having more units to absorb a cut. On this grid both widths start at 3% of maximum, but at 5% and 10% of maximum 192 again keeps more in all three pairs.
- **Strong firings matter more than average ones.** Dropping the same share of each unit's firings at random costs far more (0.54 to 0.64 of picks kept at 25%, against 0.77 to 0.88). The gap closes only at the deepest cuts.
- **Keeping picks under a cut does not by itself separate trained from untrained nets.** Untrained twins keep 0.82 to 0.88 of their own picks at 25%, more than the trained net in 4 of 6 pairs. Training shows elsewhere. An untrained 192-unit net has 88 to 96 units on per row, a trained one about 40. And at 24 units, choosing the weakest firings over random ones saves 0.23 to 0.27 of picks after training, 0.09 to 0.16 before.
- **What a light cut breaks is mostly close calls, more so in the wide nets** (checked after the results, 30,000 rows). At the 10th percentile, 68 to 71% of the changed picks at 192 units fall in the fifth of rows where the net's own top two tiles were closest, against 42 to 58% at 24 units; chance is 20%.
- **Against the essay** in [[clean-neurons-42]]. It reports that almost all weak activations can go at almost no cost, and that what is lost is near-ties. It scores accuracy at the task; our 95% rule scores agreement with the net's own pick, which is stricter. On value, the weakest quarter does go nearly free at 192 units, and near-ties are what breaks. "Almost all" does not hold: cutting three quarters loses about half the advantage or more. The essay names its own exceptions, early layers that act as dials in vision models and the last layer in language models. Our nets have only two layers and no residual path around them. We did not test which of these is the cause.

**Sealed predictions, 2 of 6 held.** Held: no band as high as 30% of maximum; 192 units keep more picks than 24. Missed: weakest-first beats random at every level (it ties or loses at the deepest cuts in two nets); regret fails before picks (picks fail first, or both together, in all seven); layer 1 costs more than layer 2 in all seven (six of seven, by active quantile); untrained twins keep fewer picks than trained nets in all six (true in two).

**Limits.** The cut is to zero, not to the unit's average, so it also shifts what the next layer sees. It hits every unit at once: how much of *one* unit's own damage sits in its weak firings is a different question, still open. Relative regret has different bases (about 0.008 at 192 units, 0.013 at 24), so compare widths by picks. The random baseline matches each layer-2 unit's drop to the uncut net, so at deep cuts the shares differ a little.

**What it changes below:** assign and weigh *all* active firings in Step 2, not only a strong band; the damage weights will say which firings matter.

**Evidence:** `scratch/lem/band-2026-12-27` on Jason's Mac (every curve, `grade.txt`, the sealed predictions). The public upload waits on a Hugging Face login.

### Step 1 — Deal-grouped split and controls
Split the 434,535-row held-out pour by **deal ID** into 70% fit deals (clustering, centroids, isotonic tables) and 30% eval deals (mode assignment, reader classification, ablation damage). Run the identical pipeline on four groups:
- **Positive control (known 2-mode unit), built in `lem/handnet.py:with_calibration`:** a layer-1 unit that is an unrelated OR (`partner-winning OR fives-are-trump`, the decoy of [[lem-hand-written-field-net-2026-11-02]]) **wired to layer-2 readers**, in two versions: `cal-or-shared` (one shared reader `cal-read:or-shared` voting `+5000` on even canonical tiles; coarse), and `cal-or-split` (two disjoint context-gated readers `cal-read:or-split-partner` and `cal-read:or-split-fives` voting `+5000` on even vs. odd canonical tiles; multiplexed). Because we write the wiring, the true damage share of each branch can be computed from the key.
- **Negative control (known 1-mode units), built in `lem/handnet.py:with_calibration`:** 10 single-rule hand-net units that rules read, for mode counts only (they are 0 or 1, so they have no bands); plus all seven graded dials from `lem/probe/names.py:CONTROLS` wired in `with_calibration()` (four exact L1 units with dedicated L2 readers: `cal-ctrl:lead-trump-len`, `cal-ctrl:second-trump-lead`, `cal-ctrl:bid-nearly-home`, `cal-ctrl:lead-trumps-gone`; and three exact L2 units over L1 helpers: `cal-ctrl:opp-count-on-trick`, `cal-ctrl:fives-led-55`, `cal-ctrl:doubles-early`) with documented downstream tile votes and non-degenerate activation bands.
- **Untrained twins:** 3 untrained twins each of `16×8` and `128×64` (our analogue of the paper's random-direction baselines).
- **Trained nets:** `16×8` seed-0 (all 24 units, cross-checked against the 10 existing unit papers in [[clean-neurons-42]]) and `128×64` (the 5 circuits + 20 drawn units from [[lem-names-that-can-lose-2026-12-27]], then all live units).

### Step 2 — Subcircuit clustering and ablation-damage mode count
For each live unit `j` (`(a > 0).sum() >= 200`):
1. **Stratified sampling (fit split; skip the bands for 0/1 units):** Sample up to `M = 2,000` active firings across 4 activation bands (`[band_min, p50)`, `[p50, p90)`, `[p90, p99)`, `≥p99` of active rows; 500 per band).
2. **Cluster `u_in`:** Build a `k = 15` cosine kNN graph on `u_in` and run Leiden community detection (fixed seed and resolution). Merge clusters whose fit-split centroids satisfy both `cos(u_in) ≥ τ_in` and `cos(u_out) ≥ τ_out`.
3. **Assign eval firings & measure causal damage:** Assign every eval-split active firing (Step 0 found no strong band to restrict to) to its nearest fit-split `u_in` centroid. Zero unit `j` via `lem/probe/causal.py:downstream` and record per-firing:
   - continuous policy KL `kl(i) = KL(softmax(out_base_legal / T) || softmax(out_abl_legal / T))` (the nets are trained and played by argmax and their score scales differ, so `T` is a free choice: fix one rule for it per net before sealing, and check the mode shares at `T/2` and `2T`),
   - discrete move flip `flip(i) = (pick_abl[i] != pick_base[i])`,
   - teacher regret rise `dregret(i) = regret(out_abl[i]) - regret(out_base[i])`.
4. **Summary metrics per unit:**
   - **Mode damage share** `S_m = sum_{i in m} kl(i) / sum_i kl(i)` (reported alongside `flip` and `max(dregret, 0)` shares).
   - **Effective mode count (inverse Simpson index):** `N_eff = 1 / sum_m S_m^2`, and **dominant-mode share** `max_m S_m`.
   - **Reader separation (macro-F1 and 1-vs-rest AUROC):** Predict eval firing's `u_in`-assigned mode using *only* nearest-centroid `u_out` similarity (held out from clustering), compared against a shuffled-label null.
   - **Damage-per-firing inequality:** Reshuffle `kl(i)` across modes 1,000 times (preserving mode counts) to test whether secondary modes carry significantly less damage per firing than the primary mode.
   - **Activation-band narrowing:** Track `N_eff` and primary-mode share across the 4 activation bands; real neurons should narrow toward their primary mode at `≥p99`, while untrained twins stay flat/heterogeneous.

### Step 3 — Separating coarse generalization from multiplexed packing
A unit with `N_eff > 1.2` and `max_m S_m < 0.90` is flagged for inspection, not automatically called "mixed":
- **High `u_in` separation, low `u_out` (reader) separation:** Different input patterns driving the *same* downstream push (convergent / coarse generalization, e.g., two ways to hold a master or L2 1's shared slot-14 push across leads and sixes follows).
- **High `u_in` AND high `u_out` separation:** Genuinely distinct downstream computations multiplexed through one unit (candidate packing, like the OR decoy). Only these require semantic inspection (and formation-checkpoint checks) to test whether they are unrelated jobs or branched facets.

### Calibration gate (must pass before grading trained nets): run 2026-12-27, failed
**As designed, the counter finds the ways a unit can be switched on, not its jobs. On units we wrote ourselves it called 11 of 17 one-job units one job; the bar was 16. Do not read `N_eff` as a job count on a trained net.** `lem/probe/modes.py`, run by `python -m lem.probe modes`, on the hand net with calibration units only: 304,254 rows of fit deals, 130,281 rows of other deals for the grades, all active firings.

| Bar | Result | |
|---|---|---|
| One-job units (7 dials, 10 one-rule units drawn by seed): median `N_eff` ≤ 1.15, and ≥ 90% with a dominant share ≥ 0.90 | median 1.00; 11 of 17 (0.65) | **missed** |
| `cal-or-shared`: exactly two branches, shares within 0.10 of the key | two branches; partner 0.42 against 0.26, fives 0.58 against 0.74 | **missed** |
| `cal-or-split`: the same | two branches; 0.16 and 0.84, equal to the key | met |
| Readers separate `cal-or-split`, AUROC ≥ 0.85 | 1.00 (shuffled 0.50) | met |
| Readers do not separate `cal-or-shared` | 0.50 (shuffled 0.50) | met |

The verdicts are the same at `T/2` and `2T`, for three other clustering seeds, and on the fit deals at all 25 pairs of merge cosines tried (0.5 to 0.9 each).

- **Why one-job units split.** Six of the 17 do: three dials (second to a trump lead, `N_eff` 6.6, one mode per trump led; an opponent winning a trick with count on it, 4.1, one per count layout; fives led, 5.8, by who led and whether I hold the 5-5) and three one-rule units (`led-4@3`, 3.7, by the tile led; `walker:1-0`, 4.0, and `walker:4-2`, 2.6, by whether each higher tile is gone or in my hand). Each is one rule with several alternative inputs. Alternatives share no input, so the merge rule, which wants alike inputs *and* alike effects, never joins them.
- **Alternatives can be told from the shared OR (found by the reviewer, after the results).** Where a rule has alternatives, two of them are never on together; the shared OR's two inputs are both on in 14% of its firings. A rule that also joins modes with like effects (cosine ≥ 0.7) whose telltale inputs never meet makes 16 of the 17 one job, enough for the bar, and leaves both ORs at two. Fives led still splits (0.54). It was written knowing the answers, and it would wrongly join two unrelated jobs that never meet, which is just how [[lem-unrelated-job-2026-12-27]] packs them. A control of that kind is missing.
- **Why the shared OR's shares miss.** Both branches are on in 0.32 of its damage. The key gives half of that to each; the counter gives each whole firing to one mode, so it is off by 0.16 whichever it picks. Halving those firings gives the key exactly.
- **Two of the three bars met were easy.** `cal-or-shared` has one reader, so its effect always points the same way and separation can only be 0.50. In `cal-or-split`, firings with both branches on push every tile equally and do no damage, so the trouble that sinks the shared version cannot arise.
- **Many one-rule units pass by construction.** 142 one-rule layer-1 units are alive and move a score, and 130 of them change the legal policy on the graded deals. 93 of the 130 (0.72) show one dominant mode, but many of those read a single input, always the same inputs, or none (a *none of these* rule is driven by its bias).
- **The two measures together look better, on thin evidence (after the results).** Step 3's flag for a multiplexed unit is `N_eff` > 1.2, a dominant share < 0.90 *and* reader separation. With separation set at 0.85 it catches `cal-or-split`, not `cal-or-shared`, no dial, and 3 of the 130 one-rule units (`led-3@1`, `led-4@1`, `led-5@1`: the suit right led). But units with one reader cannot be flagged at all, so only two dials and about half of the units with several modes put it to the test. And its one true catch is narrow: at `T/2`, `cal-or-split` has `N_eff` 1.23 and a dominant share of 0.897.

**Thresholds in use:** merge cosines 0.7 and 0.7. All 25 pairs meet the same three bars, so a tie-break chose them (most one-job units kept whole, then the highest cosines); 0.5 to 0.7 is a plateau, and at 0.8 one more one-job unit splits. `T` is the median over fit positions of the standard deviation of the legal scores (1,690 on this net). Use smoothed IDF: plain IDF deletes an input that is on in every firing, such as *I lead*, and then only 7 of 17 one-job units show one mode.

**Sealed predictions, 6 of 7 held.** Held: the one-job bar fails at every threshold pair (the reason given, that nothing in the two profiles could tell the cases apart, was wrong); the count and fives dials split; three dials with one common input do not; the split OR's shares; both separation bars; no bar changes with `T`. Missed: the shared OR's shares.

Two earlier runs were thrown out: scikit-network's Leiden ignored its seed, so they were not repeatable. The bars came out the same. The code now seeds it.

**How it differs from the plan above.** Inputs are never negative, so an input's sign is its weight's sign and the driver/opposer split needs no extra columns. Merging joins the closest pair first and recomputes, so two branches are not chained together through the firings where both are on. Ablation reuses the stored activations and is tested equal to `causal.downstream`. Reader separation leaves out firings that change nothing downstream. Not built: the reshuffled damage-per-firing test, the band-by-band track, and `−` poles.

**Before any trained net:** share a two-mode firing between its modes; join alternatives that never meet and act alike; wire more two-job controls, above all two unrelated jobs that never meet, with one reader and with two, and a split OR whose overlap does damage. Seal that gate before it runs, and grade it on units this one did not use.

**Evidence:** `scratch/lem/modes-2026-12-27` on Jason's Mac (every unit, the threshold sweep, the sealed predictions). The public upload waits on a Hugging Face login.

On `16×8` seed-0, read a later result against the unit papers, as a comparison and not part of the gate:
- **L2 3** ([[lem-unit-lead-doubles-2026-10-20]]) is the fairest single-job case: on for 0.942 of leads and seldom elsewhere.
- **L1 13** ([[lem-unit-big-double-2026-10-20]]) does its job when *shut* (I hold the slot-14 double). Its `+` side is "everything else", so read the `−` pole by clamping; a high `+` count would not be news.
- **L1 14** ([[lem-unit-theirs-2026-10-20]]) is on in 0.658 of rows, on lead and when opponents win. One verb, several input patterns: no `N_eff ≈ 1` prediction.
- **L2 1** ([[lem-unit-top-double-2026-10-21]]): do its two uses split on `u_out`, and how much damage does each carry?

## Scope & Links

Applies to Lem's 2-layer ReLU field nets (`16×8`, `128×64`, hand-written `150×124`) over `field-v2` single-position inputs. If Lem moves to a transformer ([[gpt-on-42]] / Gus), the paper's full multi-layer residual-stream and SwiGLU/MLP methods carry over even more directly.

[[clean-neurons-42]] · [[lem-names-that-can-lose-2026-12-27]] · [[lem-names-by-width-2026-12-27]] · [[lem-hand-written-field-net-2026-11-02]] · [[lem-blind-read-2026-11-03]] · [[lem-the-teacher]]

## Second calibration gate (0235)

The [sealed predictions](../../lem/probe/modes2.md) count what the readers can
distinguish. Partner winning and sitting second never coincide. Sending their
sum to one reader is observationally identical to a single rule with two
alternatives. Giving each its own reader makes two jobs identifiable in
principle. The counter joins exclusive alternatives by the reviewer's rule on
fit deals and divides a firing's damage equally across matching signatures.

**Verdict: failed calibration.** The one-rule prediction was wrong in a good
way. Among 120 policy-moving rules outside the first draw, 119 put ≥90% of
damage in one mode (median effective count 1). Only `partner-led-top:6-0`
missed. Of 20 rewired twin units, ten were gradeable and seven of those also
cleared 90%. Concentration alone says little about meaning.

| Control | Before joining → after | Smaller keyed damage share | Verdict |
| --- | --- | --- | --- |
| Second or partner, shared | 2 → 1 | — | pass |
| Second or partner, split | 2 → 2 | 0.00620% | fail |
| Lead or partner, split | 2 → 2 | 0.00299% | fail |
| Fives trump or partner, split | 2 → 2 | 0.00390% | fail |

**The positive controls failed to qualify.** Every split recovered two
clusters, but the answer key itself gives the smaller branch less than the
2% floor. The readers vote into the same policy and the partner vote stacks
with other even-tile votes. The overlap carried 0.00162% of damage across
8,318 eval firings. That is too little to test sharing at ±10 percentage
points. We learned neither that the counter can recover two substantial
jobs nor that it misses them. Keep trained nets out. Next time isolate the
votes and verify both branches clear the floor on fit deals before sealing.

Run `python -m lem.probe.modes2 SAMPLE FIRST_GATE_JSON`; local evidence in
`scratch/lem/modes-0235/gate.json`. The first scoring attempt included the
bias column in the both-on test. The corrected run uses the two inputs only,
with the original bars. The sample is the October 15 audit sample.
