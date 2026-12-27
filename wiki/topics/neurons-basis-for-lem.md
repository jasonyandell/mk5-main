---
title: "Neurons as an Interpretable Basis: what it changes for Lem's next instrument"
kind: topic
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Design note from a full read of the companion method paper to [[clean-neurons-42]]: *"Neurons as an Interpretable Basis"* (Tigges, Kowal, McGrath, Lewis, Cammarata; Goodfire, 2026-11-10; local copy only, summarized in our own words with no long quotes).

The paper studies Qwen3.6-35B-A3B (40 layers, SwiGLU MoE, 5.26M neurons) and builds a three-part method: (1) locate the causally active activation band by ablation, (2) count computational modes per neuron-pole by clustering upstream/downstream circuits and weighting modes by ablation KL damage, and (3) grade natural-language descriptions by prediction, mode classification, blind synthesis, and causal simulation recovery. Below is what transfers to Lem's 2-layer integer ReLU field nets (`zeb/net/margin_d250k_h128x64.fnet` at 192 units; squeezed 16×8 at 24 units; hand-written 150×124), what does not, what changes in `lem/probe/names.py`, and a concrete test design for ablation-based mode counting.

## 1. Architectural differences that govern translation

| Axis | Paper (Qwen3.6-35B-A3B) | Lem field nets (`lem/probe/net.py`) |
|---|---|---|
| Nonlinearity | Bipolar SwiGLU (`silu(gate) * up * w_router`); never truly 0 while routed; 4 quadrants including double-negative Q3 | Unipolar ReLU (`a = max(z >> s, 0)`); `a == 0` is a true off state; no Q3/Q4 regime |
| Poles | Both `+` and `−` poles write to the residual stream | Only `+` (`a > 0`) writes downstream; `−` (`z < 0`, `a == 0`) is a shut-off/restraint gate |
| Depth & routing | 40 layers, residual stream, thousands of upstream/downstream neurons per unit | 2 hidden layers, no residual stream: L1 reads ~220–300 binary `field-v2` bits and writes to L2 (8 or 64 units); L2 reads L1 (16 or 128 units) and writes to 28 canonical tile scores |
| Sparsity | ~92.2% of routed activations ablatable (layer top-320/4,096, roughly p97/3) with light fine-tuning recovery | Whole-unit curve (`lem/probe/ablate.py`) needs 165/192 units for 0.95 pick fidelity; within-unit activation-band sparsity is unmeasured |

Because our nets are 2-layer ReLU MLPs without RMSNorm or attention, **input and reader attributions are exact**—not first-order Taylor approximations. Conversely, any method that relies on SwiGLU quadrants, router weights, or top-50 neuron set overlap must be adapted to our layer widths (8–128) and exact integer arithmetic.

## 2. Method comparison vs. `lem/probe/names.py` and [[lem-names-that-can-lose-2026-12-27]]

### A. Which activations matter (effective causal band)
- **Paper:** First proves empirically that weak activations carry little causal weight and that the extreme tail (p97/3 overall; p99.9+ for ~73% of single-neuron ablation KL damage) carries the work. Every downstream metric (detection, mode classification, simulation) is then reported **stratified by activation band**, showing that precision and mode purity rise sharply with activation strength.
- **Lem today:** `lem/probe/names.py` grades `Facts.eval` with a single global `auc(midranks(z), mask)` across all 434,535 rows' pre-activations `z`, plus unweighted activation `coverage`, and evaluates `compile_position` drives against a borrowed `0.3 * max_heldout_a` threshold.
- **Where the gap bit us:** In [[lem-names-that-can-lose-2026-12-27]], 5 of 12 failing drawn names (L1 7, 123; L2 23, 35, 58) scored 0.79–0.998 global AUC yet 0/25 strong drive positions. Global AUC over `z` rewards naming where a unit is *open* (`a > 0`) rather than what drives its *causally consequential tail*.
- **Change for Lem:**
  1. Measure the within-unit activation-band sparsity curve on our 24- and 192-unit nets (extending `lem/probe/ablate.py` from whole-unit zeroing to thresholded activation zeroing) to replace `0.3 * max` with an empirically grounded causal band.
  2. Report `lem/probe/names.py` metrics (`auc`, `coverage`, drive rates) **stratified by activation band** (all rows vs. active `a > 0` vs. top-10% and top-1% of active rows), so an open-boundary name cannot masquerade as a strong-regime explanation.

### B. Counting modes per unit by ablation
- **Paper:** Computes computational function *before* semantics. It profiles each strong firing by its upstream input contributions (TF-IDF weighted, split into drivers and opposers), clusters firings via kNN + Leiden into subcircuits, merges subcircuits that share both upstream inputs and downstream readers, groups subcircuits into semantic modes, and weights each mode by its **ablation KL damage**. Raw mode count is misleading: 69% of poles have either one mode (47%) or a single mode causing ≥90% of ablation damage, and secondary modes often have negligible damage per firing. It also checks **reader separation**: whether downstream readers actually distinguish the modes via context priming.
- **Lem today:** `lem/probe/names.py` only measures `coverage` (share of total `a` inside one predicate), which [[lem-names-that-can-lose-2026-12-27]] already notes cannot distinguish a narrow name on one job, harmless low-activation spillover, and a true second job. Meanwhile, `lem/probe/causal.py` (`downstream`) and `lem/probe/unit.py` already compute per-row ablation effects (move-pick flips and teacher regret delta) and input/reader weights, but never cluster firings by circuit or attribute ablation damage to modes.
- **Change for Lem:** Add a circuit-first, ablation-weighted mode counter (Section 3–4 below) so we measure effective causal modes (`N_eff`, inverse Simpson index over ablation damage shares) and reader separation directly, rather than guessing from unexplained `coverage`.

### C. Scoring descriptions by predicting and simulating the neuron
- **Paper:** Grades descriptions on four escalating held-out tests: (1) binary detection against random and same-expert controls, (2) mode classification from text vs. downstream readers, (3) iterative blind input synthesis (beating the 10B-token corpus max on 94% of poles), and (4) **causal simulation**—predicting a 10-level graded activation at each token from the description alone, mapping levels to activations via a disjoint-split isotonic lookup table, splicing simulated activations into the forward pass, and scoring the **fraction of ablation KL damage restored** relative to a 10-level oracle ceiling (73% at p99.9+). Descriptions are generated by an iterative research agent using examples + circuits + dev-split feedback, then frozen for held-out scoring.
- **Lem today:** `lem/probe/names.py` has only two pieces:
  - Binary `Facts.eval` + `auc`/`coverage` (closest to detection; assumes on/off units, unproven on graded dials).
  - One-shot `compile_position` (5 drive / 5 near / 5 far, no feedback loop; 0/25 beat held-out max, and 5 drives per unit is too noisy).
  - **Missing:** causal simulation recovery (`downstream` replacement) and any graded-value language for dials.
- **Change for Lem (`lem/probe/names.py` v2):**
  1. **Add graded causal simulation to `lem/probe/names.py`:** `Facts.eval` already computes integer quantities (`n_hand`, `need`, `slack`, `doubles`, `count_in_hand`, `count_on_trick`, `trick_no`) before `truth()` forces a boolean. Add a graded evaluator (`Facts.eval_level`, returning a bounded integer/float score `0..9` or piecewise predicate levels) + a disjoint-split **isotonic level-to-activation table** (level 0 pinned to 0 for `a == 0`). Extend `lem/probe/causal.py:downstream()` to accept a per-row activation vector `values: np.ndarray` and score **causal damage recovery**:
     $$\text{recovery} = \frac{D_{\text{zero}} - D_{\text{sim}}}{D_{\text{zero}} - D_{\text{oracle-10}}}$$
     using both legal-move policy KL and teacher regret delta (`regret_of(out)`), overall and in the top causal band. This directly resolves the graded-dial gap noted in `desks/lem/STATE.md` ("Next action"): a true dial description should recover near 100% of the 10-level oracle ceiling on graded hand-net control units, while a binary-only predicate leaves large residual damage and swapped descriptions recover ~0%.
  2. **Keep `compile_position` blind, raise drives to 10–15/unit, and separate one-shot from iterative synthesis:** Keep one-shot blind drives/near/far as the strict name-only check (no feedback); optionally add a bounded iterative-feedback synthesis check only to test whether a description locates the true activation peak on discrete `field-v2` inputs.
  3. **Give the namer circuits and strong bands, keep the grader blind:** Replace global-correlation naming with a circuit-informed namer that reads top-band rows alongside exact input votes (`w1 * x` or `w2 * a1`) and downstream push (`w2`, `w3`) on a fit split, then freezes the name for the blind `names.py` grader on unseen deals.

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

Pre-register and seal thresholds on the hand-net controls before scoring trained nets (per `desks/lem/CARD.md`).

### Step 0 — Effective activation band (sparsity check)
Extend `lem/probe/ablate.py` to zero activations `a < τ` per unit across thresholds `τ = f * max(a)` (`f ∈ {0.05, 0.1, 0.2, 0.3, 0.5}`) and per-unit active quantiles (`q ∈ {0.25, 0.50, 0.75, 0.90}`) on `16×8` seed-0 and `128×64`. Measure move-pick fidelity and mean teacher regret rise (`lem/probe/causal.py`). Define the **effective band** as the highest cutoff preserving ≥95% pick fidelity (and ≤5% relative regret rise). Report whether the 24-unit net is less activation-sparse than 192.

### Step 1 — Deal-grouped split and controls
Split the 434,535-row held-out pour by **deal ID** into 70% fit deals (clustering, centroids, isotonic tables) and 30% eval deals (mode assignment, reader classification, ablation damage). Run the identical pipeline on four groups:
- **Positive control (known 2-mode mixed unit):** the hand-written net's unrelated-OR decoy (`partner-winning OR fives-are-trump`, [[lem-hand-written-field-net-2026-11-02]]) plus a synthetic 2-mode L1 unit wired to two disjoint L2 readers.
- **Negative control (known 1-mode units):** 10 single-rule hand-net units + 5 newly added **graded hand-net dials** (e.g., linear in `n_hand(6)`, `count_in_hand`, `slack`).
- **Untrained twins:** 3 untrained twins each of `16×8` and `128×64` (our analogue of the paper's random-direction baselines).
- **Trained nets:** `16×8` seed-0 (all 24 units, cross-checked against the 10 existing unit papers in [[clean-neurons-42]]) and `128×64` (the 5 circuits + 20 drawn units from [[lem-names-that-can-lose-2026-12-27]], then all live units).

### Step 2 — Subcircuit clustering and ablation-damage mode count
For each live unit `j` (`(a > 0).sum() >= 200`):
1. **Stratified sampling (fit split):** Sample up to `M = 2,000` active firings across 4 activation bands (`[band_min, p50)`, `[p50, p90)`, `[p90, p99)`, `≥p99` of active rows; 500 per band).
2. **Cluster `u_in`:** Build a `k = 15` cosine kNN graph on `u_in` and run Leiden community detection (fixed seed and resolution). Merge clusters whose fit-split centroids satisfy both `cos(u_in) ≥ τ_in` and `cos(u_out) ≥ τ_out`.
3. **Assign eval firings & measure causal damage:** Assign every eval-split active firing in the effective band to its nearest fit-split `u_in` centroid. Zero unit `j` via `lem/probe/causal.py:downstream` and record per-firing:
   - continuous policy KL `kl(i) = KL(softmax(out_base_legal / T) || softmax(out_abl_legal / T))` (with `T` calibrated so mean softmax entropy matches realistic move uncertainty),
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

### Calibration gate (must pass before grading trained nets)
- Hand-net single-rule units and graded dials: median `N_eff ≤ 1.15`, and ≥90% have dominant-mode damage share `≥ 0.90`.
- Hand-net unrelated-OR decoy (and synthetic 2-reader unit): `N_eff ≥ 1.70`, dominant-mode share `≤ 0.65`, reader separation `≥ 0.85` (for the 2-reader unit).
- On `16×8` seed-0, check against the 10 unit papers: known single-job gates (e.g., L1 13, L1 14, L2 3) should read `N_eff ≈ 1`, while branched-push units (L2 1) should show whether the two uses split on `u_out` (legal-move mask) and how much damage each carries.

## Scope & Links

Applies to Lem's 2-layer ReLU field nets (`16×8`, `128×64`, hand-written `150×124`) over `field-v2` single-position inputs. If Lem moves to a transformer ([[gpt-on-42]] / Gus), the paper's full multi-layer residual-stream and SwiGLU/MLP methods carry over even more directly.

[[clean-neurons-42]] · [[lem-names-that-can-lose-2026-12-27]] · [[lem-hand-written-field-net-2026-11-02]] · [[lem-blind-read-2026-11-03]] · [[lem-the-teacher]]
