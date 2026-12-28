// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! First test of "one tiny model per hand" on unseen beliefs (logbook 2026-11-03).
//!
//! Fixes one opening hand and declaration for seat 0 (bidder), walks reachable non-forced
//! positions of that hand, pairs each position with a family of distinct void-mask beliefs
//! split into train beliefs and held-out unseen beliefs (both compositional unseen pairs and
//! novel single-seat-suit voids), labels each (position, belief) with Walt's level-1 per-move
//! splats (make probability per legal move), and compares a tiny belief-conditioned MLP
//! against a belief-blind (position-only) MLP baseline.
//!
//! Usage:
//!   cargo run --release --example one_model_per_hand -- [--seed 20261227] [--worlds 128] [--positions 80] [--epochs 300]

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use walt::rng::{derive, Rng};
use walt::rules::{tile_id, Rules, State, ALL_TILES, PIPS};
use walt::sampler::{OuterSampler, World};
use walt::solver::{Alive, Field, Memo, Minds, Solver, Table};

const DECL: u8 = 6; // sixes trump
const BID: u8 = 30;
const SEAT: u8 = 0;
const BIDDER: u8 = 0;
const N0: usize = 8;

/// Fixed 7-tile opening hand for seat 0:
/// Trumps (sixes): 6-6 (27), 6-4 (25, 10 pts), 6-1 (22)
/// Off-suit: 5-5 (20, 10 pts), 5-2 (17), 4-1 (11, 5 pts), 3-0 (6)
const HAND_TILES: [u8; 7] = [
    tile_id(3, 0), // 6
    tile_id(4, 1), // 11
    tile_id(5, 2), // 17
    tile_id(5, 5), // 20
    tile_id(6, 1), // 22
    tile_id(6, 4), // 25
    tile_id(6, 6), // 27
];

fn hand_mask() -> u32 {
    HAND_TILES.iter().fold(0u32, |acc, &t| acc | (1u32 << t))
}

fn non_hand_tiles() -> [u8; 21] {
    let hm = hand_mask();
    let mut out = [0u8; 21];
    let mut k = 0;
    for t in 0..28u8 {
        if hm >> t & 1 == 0 {
            out[k] = t;
            k += 1;
        }
    }
    assert_eq!(k, 21);
    out
}

/// Tile mask for suit `su` under `DECL` (su == DECL is trump; otherwise non-trump tiles with pip `su`).
fn suit_mask(decl: u8, su: u8) -> u32 {
    let is_trump = |t: usize| PIPS[t].0 == decl || PIPS[t].1 == decl;
    let mut m = 0u32;
    for t in 0..28 {
        if su == decl {
            if is_trump(t) {
                m |= 1u32 << t;
            }
        } else if !is_trump(t) && (PIPS[t].0 == su || PIPS[t].1 == su) {
            m |= 1u32 << t;
        }
    }
    m
}

#[derive(Clone, Debug)]
struct Position {
    st: State,
    hand: u32,
    public_forbidden: [u32; 4],
    legal_idx: Vec<usize>, // indices into HAND_TILES (0..7)
    trick_num: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BeliefSplit {
    Train,
    UnseenCompositional,
    UnseenNovelVoid,
}

#[derive(Clone, Debug)]
struct BeliefSpec {
    name: String,
    extra_forbidden: [u32; 4],
    split: BeliefSplit,
    is_uniform: bool,
}

#[derive(Clone)]
struct Sample {
    pos_idx: usize,
    belief_idx: usize,
    pos_feat: Vec<f32>,
    bel_feat: Vec<f32>, // 21 * 3 = 63 tile marginals for other seats
    legal_mask: [bool; 7],
    splats: [f32; 7], // make probability in [0, 1] for legal moves
}

/// Build the family of beliefs:
/// - 1 uniform (train)
/// - 21 single-void beliefs: 15 train, 6 held-out novel-void (2 per other seat, covering 6 suits incl. trump)
/// - 24 double-void beliefs formed from the 15 train single-voids: 12 train, 12 held-out compositional
fn build_beliefs(seed: u64) -> Vec<BeliefSpec> {
    let mut beliefs = Vec::new();
    beliefs.push(BeliefSpec {
        name: "uniform".into(),
        extra_forbidden: [0; 4],
        split: BeliefSplit::Train,
        is_uniform: true,
    });

    // 6 held-out novel (seat, suit) voids — never voided in any training belief.
    // Covers all 3 other seats (1, 2, 3) and 6 distinct suits including trump (6).
    let novel_voids: [(u8, u8); 6] = [
        (1, 5), // LHO void in 5s
        (1, 2), // LHO void in 2s
        (2, 6), // Partner void in trumps (6s)
        (2, 3), // Partner void in 3s
        (3, 4), // RHO void in 4s
        (3, 1), // RHO void in 1s
    ];
    let novel_set: HashSet<(u8, u8)> = novel_voids.iter().copied().collect();

    let mut train_singles: Vec<(u8, u8)> = Vec::new();
    for seat in 1..=3u8 {
        for su in 0..7u8 {
            let mut extra = [0u32; 4];
            extra[seat as usize] = suit_mask(DECL, su);
            let is_novel = novel_set.contains(&(seat, su));
            if !is_novel {
                train_singles.push((seat, su));
            }
            beliefs.push(BeliefSpec {
                name: format!("s{seat}_void_{su}"),
                extra_forbidden: extra,
                split: if is_novel {
                    BeliefSplit::UnseenNovelVoid
                } else {
                    BeliefSplit::Train
                },
                is_uniform: false,
            });
        }
    }

    // All valid pairs of distinct train single-voids (preferring different seats or different suits).
    let mut pairs: Vec<((u8, u8), (u8, u8))> = Vec::new();
    for i in 0..train_singles.len() {
        for j in (i + 1)..train_singles.len() {
            let a = train_singles[i];
            let b = train_singles[j];
            // Avoid voiding the exact same suit for two seats only if we want higher compatibility,
            // though both are valid; keep all distinct pairs and sample deterministically.
            pairs.push((a, b));
        }
    }
    let mut rng = Rng::new(derive(seed, 0xBEEF));
    for i in (1..pairs.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        pairs.swap(i, j);
    }

    // 12 train double-voids + 12 held-out compositional double-voids.
    for (idx, &(a, b)) in pairs.iter().take(24).enumerate() {
        let mut extra = [0u32; 4];
        extra[a.0 as usize] |= suit_mask(DECL, a.1);
        extra[b.0 as usize] |= suit_mask(DECL, b.1);
        beliefs.push(BeliefSpec {
            name: format!("s{}_v{}+s{}_v{}", a.0, a.1, b.0, b.1),
            extra_forbidden: extra,
            split: if idx < 12 {
                BeliefSplit::Train
            } else {
                BeliefSplit::UnseenCompositional
            },
            is_uniform: false,
        });
    }

    beliefs
}

/// Walk reachable non-forced positions of seat 0's fixed hand.
fn collect_positions(
    rules: &Rules,
    minds: &mut Minds,
    target_n: usize,
    seed: u64,
) -> Vec<Position> {
    let hm = hand_mask();
    let root = State::start(BIDDER);
    let root_sampler = OuterSampler::new(SEAT, hm, &root, &[0; 4]).unwrap();
    let mut rng = Rng::new(derive(seed, 0x9051));

    let mut seen: HashSet<u64> = HashSet::new();
    let mut positions: Vec<Position> = Vec::new();

    // Always include the trick-0 opening position.
    seen.insert(root.key());
    positions.push(Position {
        st: root,
        hand: hm,
        public_forbidden: [0; 4],
        legal_idx: (0..7).collect(),
        trick_num: 0,
    });

    let mut deals = 0usize;
    while positions.len() < target_n && deals < 2000 {
        deals += 1;
        let world = root_sampler.draw(&mut rng);
        let mut st = root;
        let mut forbidden = [0u32; 4];
        // On half the deals, pick one random trick where seat 0 explores a random legal move.
        let explore_trick = if deals % 2 == 0 {
            Some(rng.below(5) as u8)
        } else {
            None
        };

        while st.played != ALL_TILES {
            if st.pts[0] >= BID || st.pts[1] > 42 - BID {
                break;
            }
            let seat = st.to_act();
            let hand = world[seat as usize] & !st.played;
            let legal = rules.legal(hand, &st);
            let trick_num = (st.played.count_ones() / 4) as u8;

            if seat == SEAT && legal.count_ones() >= 2 {
                let key = st.key();
                if seen.insert(key) {
                    let mut legal_idx = Vec::new();
                    for (idx, &t) in HAND_TILES.iter().enumerate() {
                        if legal >> t & 1 == 1 {
                            legal_idx.push(idx);
                        }
                    }
                    positions.push(Position {
                        st,
                        hand,
                        public_forbidden: forbidden,
                        legal_idx,
                        trick_num,
                    });
                    if positions.len() >= target_n {
                        break;
                    }
                }
            }

            let tile = if legal.count_ones() == 1 {
                legal.trailing_zeros() as u8
            } else if seat == SEAT && explore_trick == Some(trick_num) {
                let k = rng.below(legal.count_ones() as u64) as u32;
                let mut m = legal;
                for _ in 0..k {
                    m &= m - 1;
                }
                m.trailing_zeros() as u8
            } else {
                minds.field_move(0, hand, legal, &st, st.key())
            };

            // Track public voids shown by other seats.
            if seat != SEAT && st.len > 0 && rules.follow[st.trick[0] as usize] >> tile & 1 == 0 {
                forbidden[seat as usize] |= rules.follow[st.trick[0] as usize];
            }
            st = st.play(rules, tile);
        }
    }
    positions
}

fn encode_position(pos: &Position) -> Vec<f32> {
    let mut feat = Vec::with_capacity(112);
    // 28: played tiles
    for t in 0..28u8 {
        feat.push(((pos.st.played >> t) & 1) as f32);
    }
    // 7: seat 0 tiles still in hand
    for &t in &HAND_TILES {
        feat.push(((pos.hand >> t) & 1) as f32);
    }
    // 7: seat 0 currently legal tiles
    let mut legal_flags = [0.0f32; 7];
    for &idx in &pos.legal_idx {
        legal_flags[idx] = 1.0;
    }
    feat.extend_from_slice(&legal_flags);
    // 4: trick length one-hot
    for l in 0..4u8 {
        feat.push(if pos.st.len == l { 1.0 } else { 0.0 });
    }
    // 4: leader one-hot
    for s in 0..4u8 {
        feat.push(if pos.st.leader == s { 1.0 } else { 0.0 });
    }
    // 28: tiles in current trick
    let mut in_trick = [0.0f32; 28];
    for i in 0..(pos.st.len as usize) {
        in_trick[pos.st.trick[i] as usize] = 1.0;
    }
    feat.extend_from_slice(&in_trick);
    // 28: lead tile one-hot (all zero if len == 0)
    let mut lead = [0.0f32; 28];
    if pos.st.len > 0 {
        lead[pos.st.trick[0] as usize] = 1.0;
    }
    feat.extend_from_slice(&lead);
    // 3: points features
    feat.push(pos.st.pts[0] as f32 / 42.0);
    feat.push(pos.st.pts[1] as f32 / 42.0);
    feat.push((BID as f32 - pos.st.pts[0] as f32) / 42.0);
    // 3: remaining hand sizes of seats 1, 2, 3
    for s in 1..=3u8 {
        feat.push(pos.st.hand_size(s) as f32 / 7.0);
    }
    debug_assert_eq!(feat.len(), 112);
    feat
}

/// Compute the 21x3 marginal belief map P(seat s holds tile t) for s in {1,2,3}
/// by drawing `n_est` worlds from the exact `OuterSampler`.
fn encode_belief_map(sampler: &OuterSampler, non_hand: &[u8; 21], seed: u64) -> Vec<f32> {
    const N_EST: usize = 512;
    let mut rng = Rng::new(seed);
    let mut counts = [[0u32; 3]; 21];
    for _ in 0..N_EST {
        let w = sampler.draw(&mut rng);
        for (ti, &t) in non_hand.iter().enumerate() {
            let bit = 1u32 << t;
            if w[1] & bit != 0 {
                counts[ti][0] += 1;
            } else if w[2] & bit != 0 {
                counts[ti][1] += 1;
            } else if w[3] & bit != 0 {
                counts[ti][2] += 1;
            }
        }
    }
    let inv = 1.0 / (N_EST as f32);
    let mut feat = Vec::with_capacity(63);
    for row in &counts {
        feat.push(row[0] as f32 * inv);
        feat.push(row[1] as f32 * inv);
        feat.push(row[2] as f32 * inv);
    }
    feat
}

fn evaluate_splats(
    table: Table,
    minds: &mut Minds,
    pos: &Position,
    worlds: &[World],
) -> [f32; 7] {
    let mut splats = [0.0f32; 7];
    let n = worlds.len();
    assert!(n <= 256);
    let mut solver = Solver {
        table,
        me: SEAT,
        worlds,
        field: minds,
        memo: Memo::<[u64; 4]>::default(),
    };
    let full = <[u64; 4]>::full(n);
    for &idx in &pos.legal_idx {
        let t = HAND_TILES[idx];
        let makes = solver.value(&pos.st.play(table.rules, t), full);
        splats[idx] = makes as f32 / n as f32;
    }
    splats
}

// ------------------------------------------------------------------ Tiny MLP with Adam

struct Linear {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f32>, // out_dim * in_dim
    b: Vec<f32>, // out_dim
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
    gw: Vec<f32>,
    gb: Vec<f32>,
}

impl Linear {
    fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / in_dim as f32).sqrt();
        let mut w = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            // Box-Muller-ish uniform [-1, 1] scaled by sqrt(3) -> unit variance
            let u = (rng.next() >> 11) as f32 * (1.0 / ((1u64 << 53) as f32));
            w.push((u * 2.0 - 1.0) * 1.7320508 * scale * 0.5);
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
            mw: vec![0.0; out_dim * in_dim],
            vw: vec![0.0; out_dim * in_dim],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
            gw: vec![0.0; out_dim * in_dim],
            gb: vec![0.0; out_dim],
        }
    }

    fn zero_grad(&mut self) {
        self.gw.fill(0.0);
        self.gb.fill(0.0);
    }

    fn forward(&self, x: &[f32], out: &mut [f32]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.b[o];
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
        }
    }

    fn backward(&mut self, x: &[f32], d_out: &[f32], d_x: &mut [f32]) {
        d_x.fill(0.0);
        for o in 0..self.out_dim {
            let g = d_out[o];
            self.gb[o] += g;
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let grow = &mut self.gw[o * self.in_dim..(o + 1) * self.in_dim];
            for i in 0..self.in_dim {
                grow[i] += g * x[i];
                d_x[i] += g * row[i];
            }
        }
    }

    fn step_adam(&mut self, lr: f32, wd: f32, t: f32, inv_batch: f32) {
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);
        for i in 0..self.w.len() {
            let g = self.gw[i] * inv_batch;
            self.mw[i] = beta1 * self.mw[i] + (1.0 - beta1) * g;
            self.vw[i] = beta2 * self.vw[i] + (1.0 - beta2) * g * g;
            let m_hat = self.mw[i] / bc1;
            let v_hat = self.vw[i] / bc2;
            self.w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * self.w[i]);
        }
        for i in 0..self.b.len() {
            let g = self.gb[i] * inv_batch;
            self.mb[i] = beta1 * self.mb[i] + (1.0 - beta1) * g;
            self.vb[i] = beta2 * self.vb[i] + (1.0 - beta2) * g * g;
            let m_hat = self.mb[i] / bc1;
            let v_hat = self.vb[i] / bc2;
            self.b[i] -= lr * (m_hat / (v_hat.sqrt() + eps));
        }
    }
}

struct TinyMlp {
    l1: Linear,
    l2: Linear,
    l3: Linear,
    h1: usize,
    h2: usize,
    step: u32,
}

impl TinyMlp {
    fn new(in_dim: usize, h1: usize, h2: usize, out_dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Self {
            l1: Linear::new(in_dim, h1, &mut rng),
            l2: Linear::new(h1, h2, &mut rng),
            l3: Linear::new(h2, out_dim, &mut rng),
            h1,
            h2,
            step: 0,
        }
    }

    fn num_params(&self) -> usize {
        self.l1.w.len()
            + self.l1.b.len()
            + self.l2.w.len()
            + self.l2.b.len()
            + self.l3.w.len()
            + self.l3.b.len()
    }

    fn predict(&self, x: &[f32]) -> [f32; 7] {
        let mut z1 = vec![0.0; self.h1];
        let mut z2 = vec![0.0; self.h2];
        let mut z3 = [0.0f32; 7];
        self.l1.forward(x, &mut z1);
        for v in &mut z1 {
            *v = v.max(0.0);
        }
        self.l2.forward(&z1, &mut z2);
        for v in &mut z2 {
            *v = v.max(0.0);
        }
        self.l3.forward(&z2, &mut z3);
        for v in &mut z3 {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
        z3
    }

    fn train(
        &mut self,
        xs: &[Vec<f32>],
        ys: &[[f32; 7]],
        masks: &[[bool; 7]],
        epochs: usize,
        batch_size: usize,
        lr: f32,
        wd: f32,
        seed: u64,
    ) {
        let n = xs.len();
        let mut order: Vec<usize> = (0..n).collect();
        let mut rng = Rng::new(seed);
        let mut z1 = vec![0.0; self.h1];
        let mut a1 = vec![0.0; self.h1];
        let mut z2 = vec![0.0; self.h2];
        let mut a2 = vec![0.0; self.h2];
        let mut z3 = [0.0f32; 7];
        let mut d_z3 = [0.0f32; 7];
        let mut d_a2 = vec![0.0; self.h2];
        let mut d_z2 = vec![0.0; self.h2];
        let mut d_a1 = vec![0.0; self.h1];
        let mut d_z1 = vec![0.0; self.h1];
        let mut d_x = vec![0.0; self.l1.in_dim];

        for epoch in 0..epochs {
            // Cosine LR schedule
            let frac = epoch as f32 / epochs.max(1) as f32;
            let cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));

            for i in (1..n).rev() {
                let j = rng.below(i as u64 + 1) as usize;
                order.swap(i, j);
            }

            for chunk in order.chunks(batch_size) {
                self.l1.zero_grad();
                self.l2.zero_grad();
                self.l3.zero_grad();
                let mut active_moves = 0usize;

                for &idx in chunk {
                    let x = &xs[idx];
                    let y = &ys[idx];
                    let mask = &masks[idx];

                    self.l1.forward(x, &mut z1);
                    for i in 0..self.h1 {
                        a1[i] = z1[i].max(0.0);
                    }
                    self.l2.forward(&a1, &mut z2);
                    for i in 0..self.h2 {
                        a2[i] = z2[i].max(0.0);
                    }
                    self.l3.forward(&a2, &mut z3);

                    // Binary cross-entropy on soft probabilities: dL/dz3 = (sigmoid(z3) - y)
                    for m in 0..7 {
                        if mask[m] {
                            let p = 1.0 / (1.0 + (-z3[m]).exp());
                            d_z3[m] = p - y[m];
                            active_moves += 1;
                        } else {
                            d_z3[m] = 0.0;
                        }
                    }

                    self.l3.backward(&a2, &d_z3, &mut d_a2);
                    for i in 0..self.h2 {
                        d_z2[i] = if z2[i] > 0.0 { d_a2[i] } else { 0.0 };
                    }
                    self.l2.backward(&a1, &d_z2, &mut d_a1);
                    for i in 0..self.h1 {
                        d_z1[i] = if z1[i] > 0.0 { d_a1[i] } else { 0.0 };
                    }
                    self.l1.backward(x, &d_z1, &mut d_x);
                }

                if active_moves > 0 {
                    self.step += 1;
                    let inv = 1.0 / active_moves as f32;
                    let t = self.step as f32;
                    self.l1.step_adam(cur_lr, wd, t, inv);
                    self.l2.step_adam(cur_lr, wd, t, inv);
                    self.l3.step_adam(cur_lr, wd, t, inv);
                }
            }
        }
    }
}

#[derive(Default, Debug)]
struct Metrics {
    n_pairs: usize,
    n_moves: usize,
    mae: f64,
    rmse: f64,
    shift_mae: f64,
    shift_r: f64,
    big_shift_n: usize,
    big_shift_r: f64,
    top1_acc: f64,
    mean_regret: f64,
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() < 2 {
        return f64::NAN;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx = 0.0;
    let mut dy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let a = x - mx;
        let b = y - my;
        num += a * b;
        dx += a * a;
        dy += b * b;
    }
    let denom = (dx * dy).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        num / denom
    }
}

fn eval_subset(
    samples: &[Sample],
    indices: &[usize],
    model: &TinyMlp,
    use_belief: bool,
    uniform_by_pos: &HashMap<usize, usize>,
) -> Metrics {
    let mut abs_err = 0.0;
    let mut sq_err = 0.0;
    let mut n_moves = 0usize;
    let mut shift_abs_err = 0.0;
    let mut act_shifts = Vec::new();
    let mut pred_shifts = Vec::new();
    let mut big_act = Vec::new();
    let mut big_pred = Vec::new();
    let mut top1_hits = 0usize;
    let mut regret_sum = 0.0;

    let make_input = |s: &Sample| -> Vec<f32> {
        if use_belief {
            let mut v = Vec::with_capacity(s.pos_feat.len() + s.bel_feat.len());
            v.extend_from_slice(&s.pos_feat);
            v.extend_from_slice(&s.bel_feat);
            v
        } else {
            s.pos_feat.clone()
        }
    };

    for &idx in indices {
        let s = &samples[idx];
        let pred = model.predict(&make_input(s));

        let uni_idx = uniform_by_pos[&s.pos_idx];
        let uni_s = &samples[uni_idx];
        let uni_pred = model.predict(&make_input(uni_s));

        let mut best_true = -1.0f64;
        let mut best_pred_val = -1.0f64;
        let mut best_pred_m = 0usize;
        for m in 0..7 {
            if !s.legal_mask[m] {
                continue;
            }
            let t = s.splats[m] as f64;
            let p = pred[m] as f64;
            let err = p - t;
            abs_err += err.abs();
            sq_err += err * err;
            n_moves += 1;

            let a_sh = t - uni_s.splats[m] as f64;
            let p_sh = p - uni_pred[m] as f64;
            shift_abs_err += (p_sh - a_sh).abs();
            act_shifts.push(a_sh);
            pred_shifts.push(p_sh);
            if a_sh.abs() >= 0.05 {
                big_act.push(a_sh);
                big_pred.push(p_sh);
            }

            if t > best_true {
                best_true = t;
            }
            if p > best_pred_val {
                best_pred_val = p;
                best_pred_m = m;
            }
        }
        let chosen_true = s.splats[best_pred_m] as f64;
        if (best_true - chosen_true) <= 1e-6 {
            top1_hits += 1;
        }
        regret_sum += best_true - chosen_true;
    }

    let n_pairs = indices.len();
    Metrics {
        n_pairs,
        n_moves,
        mae: if n_moves > 0 { abs_err / n_moves as f64 } else { 0.0 },
        rmse: if n_moves > 0 { (sq_err / n_moves as f64).sqrt() } else { 0.0 },
        shift_mae: if n_moves > 0 { shift_abs_err / n_moves as f64 } else { 0.0 },
        shift_r: pearson(&pred_shifts, &act_shifts),
        big_shift_n: big_act.len(),
        big_shift_r: pearson(&big_pred, &big_act),
        top1_acc: if n_pairs > 0 { top1_hits as f64 / n_pairs as f64 } else { 0.0 },
        mean_regret: if n_pairs > 0 { regret_sum / n_pairs as f64 } else { 0.0 },
    }
}

fn print_metrics(label: &str, m: &Metrics) {
    println!(
        "{label:<42} pairs={:<4} moves={:<5} MAE={:.4} RMSE={:.4} shiftMAE={:.4} shift_r={:+.4} big_r={:+.4} (n={:<4}) top1={:.3} regret={:.4}",
        m.n_pairs,
        m.n_moves,
        m.mae,
        m.rmse,
        m.shift_mae,
        m.shift_r,
        m.big_shift_r,
        m.big_shift_n,
        m.top1_acc,
        m.mean_regret
    );
}

fn main() {
    let mut seed: u64 = 20261227;
    let mut n_worlds: usize = 128;
    let mut n_positions: usize = 80;
    let mut epochs: usize = 300;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                seed = args[i].parse().expect("invalid --seed");
            }
            "--worlds" => {
                i += 1;
                n_worlds = args[i].parse().expect("invalid --worlds");
            }
            "--positions" => {
                i += 1;
                n_positions = args[i].parse().expect("invalid --positions");
            }
            "--epochs" => {
                i += 1;
                epochs = args[i].parse().expect("invalid --epochs");
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let rules = Rules::new(DECL).unwrap();
    let table = Table { rules: &rules, bid: BID, bid_team: BIDDER & 1 };
    let mut minds = Minds::new(table, N0);
    let non_hand = non_hand_tiles();

    println!("=== One tiny model per hand: unseen-belief generalization test ===");
    println!(
        "seed={seed} decl={DECL} bid={BID} seat={SEAT} hand={HAND_TILES:?} worlds={n_worlds} n0={N0} positions={n_positions} epochs={epochs}"
    );

    let positions = collect_positions(&rules, &mut minds, n_positions, seed);
    let beliefs = build_beliefs(seed);

    let mut trick_hist = [0usize; 7];
    for p in &positions {
        trick_hist[p.trick_num as usize] += 1;
    }
    println!(
        "Collected {} reachable non-forced positions (trick histogram 0..6: {:?}), {} beliefs ({} train, {} unseen-comp, {} unseen-novel)",
        positions.len(),
        trick_hist,
        beliefs.len(),
        beliefs.iter().filter(|b| b.split == BeliefSplit::Train).count(),
        beliefs.iter().filter(|b| b.split == BeliefSplit::UnseenCompositional).count(),
        beliefs.iter().filter(|b| b.split == BeliefSplit::UnseenNovelVoid).count(),
    );

    // Split positions: 80% seen (always including trick-0 root at idx 0), 20% unseen.
    let mut pos_order: Vec<usize> = (1..positions.len()).collect();
    let mut pos_rng = Rng::new(derive(seed, 0xABCD));
    for i in (1..pos_order.len()).rev() {
        let j = pos_rng.below(i as u64 + 1) as usize;
        pos_order.swap(i, j);
    }
    let n_unseen_pos = (positions.len() / 5).max(1);
    let unseen_pos_set: HashSet<usize> = pos_order.iter().take(n_unseen_pos).copied().collect();

    // Label all compatible (position, belief) pairs with Walt.
    let t_label = Instant::now();
    let mut samples: Vec<Sample> = Vec::new();
    let mut uniform_by_pos: HashMap<usize, usize> = HashMap::new();

    // Also measure Walt's Monte Carlo label repeatability on a deterministic subset.
    let mut noise_abs = 0.0;
    let mut noise_moves = 0usize;
    let mut noise_s1 = Vec::new();
    let mut noise_s2 = Vec::new();

    for (pi, pos) in positions.iter().enumerate() {
        let pos_feat = encode_position(pos);
        let mut legal_mask = [false; 7];
        for &idx in &pos.legal_idx {
            legal_mask[idx] = true;
        }
        let mut uni_splat = [0.0f32; 7];

        for (bi, bel) in beliefs.iter().enumerate() {
            let mut forbidden = [0u32; 4];
            for s in 0..4 {
                forbidden[s] = pos.public_forbidden[s] | bel.extra_forbidden[s];
            }
            let Some(sampler) = OuterSampler::new(SEAT, pos.hand, &pos.st, &forbidden) else {
                continue;
            };
            let pair_seed = derive(derive(seed, pi as u64), bi as u64);
            let mut wrng = Rng::new(pair_seed);
            let worlds: Vec<World> = (0..n_worlds).map(|_| sampler.draw(&mut wrng)).collect();
            let splats = evaluate_splats(table, &mut minds, pos, &worlds);
            let bel_feat = encode_belief_map(&sampler, &non_hand, derive(pair_seed, 0x7777));

            if bel.is_uniform {
                uniform_by_pos.insert(pi, samples.len());
                uni_splat = splats;
            } else if pi % 5 == 0 && bi % 4 == 1 {
                // Second independent Walt draw to measure Monte Carlo repeatability.
                let mut wrng2 = Rng::new(derive(pair_seed, 0x9999));
                let worlds2: Vec<World> = (0..n_worlds).map(|_| sampler.draw(&mut wrng2)).collect();
                let splats2 = evaluate_splats(table, &mut minds, pos, &worlds2);
                for &m in &pos.legal_idx {
                    noise_abs += (splats[m] as f64 - splats2[m] as f64).abs();
                    noise_moves += 1;
                    noise_s1.push(splats[m] as f64 - uni_splat[m] as f64);
                    noise_s2.push(splats2[m] as f64 - uni_splat[m] as f64);
                }
            }

            samples.push(Sample {
                pos_idx: pi,
                belief_idx: bi,
                pos_feat: pos_feat.clone(),
                bel_feat,
                legal_mask,
                splats,
            });
        }
    }

    let label_sec = t_label.elapsed().as_secs_f64();
    let mc_pair_mae = noise_abs / noise_moves.max(1) as f64;
    // With approximately Gaussian errors, two independent draws have diff SD = sqrt(2) * single-draw SD -> single-draw MAE ≈ pair_mae / sqrt(2).
    let mc_single_mae = mc_pair_mae / std::f64::consts::SQRT_2;
    let mc_shift_r = pearson(&noise_s1, &noise_s2);
    println!(
        "Labeled {} (pos, belief) pairs in {:.2}s (minds solved: {}); Walt MC repeatability: estimated single-draw MAE≈{:.4}, shared-uniform shift_r={:+.4} (n_moves={})",
        samples.len(),
        label_sec,
        minds.solved,
        mc_single_mae,
        mc_shift_r,
        noise_moves
    );

    // Partition indices.
    let mut train_idx = Vec::new();
    let mut seen_pos_unseen_all = Vec::new();
    let mut seen_pos_unseen_comp = Vec::new();
    let mut seen_pos_unseen_novel = Vec::new();
    let mut unseen_pos_seen_bel = Vec::new();
    let mut unseen_pos_unseen_all = Vec::new();

    for (idx, s) in samples.iter().enumerate() {
        let pos_unseen = unseen_pos_set.contains(&s.pos_idx);
        let split = beliefs[s.belief_idx].split;
        match (pos_unseen, split) {
            (false, BeliefSplit::Train) => train_idx.push(idx),
            (false, BeliefSplit::UnseenCompositional) => {
                seen_pos_unseen_all.push(idx);
                seen_pos_unseen_comp.push(idx);
            }
            (false, BeliefSplit::UnseenNovelVoid) => {
                seen_pos_unseen_all.push(idx);
                seen_pos_unseen_novel.push(idx);
            }
            (true, BeliefSplit::Train) => unseen_pos_seen_bel.push(idx),
            (true, BeliefSplit::UnseenCompositional | BeliefSplit::UnseenNovelVoid) => {
                unseen_pos_unseen_all.push(idx);
            }
        }
    }

    // Check how much beliefs actually bend splats in the held-out set!
    let mut raw_shifts = Vec::new();
    for &idx in &seen_pos_unseen_all {
        let s = &samples[idx];
        let u = &samples[uniform_by_pos[&s.pos_idx]];
        for m in 0..7 {
            if s.legal_mask[m] {
                raw_shifts.push((s.splats[m] as f64 - u.splats[m] as f64).abs());
            }
        }
    }
    raw_shifts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean_abs_shift = raw_shifts.iter().sum::<f64>() / raw_shifts.len().max(1) as f64;
    let p90_shift = raw_shifts[raw_shifts.len() * 9 / 10];
    let max_shift = *raw_shifts.last().unwrap_or(&0.0);
    let frac_ge_05 = raw_shifts.iter().filter(|&&v| v >= 0.05).count() as f64 / raw_shifts.len().max(1) as f64;
    println!(
        "Held-out belief shift magnitude (seen pos x unseen bel): mean|shift|={:.4}, p90={:.4}, max={:.4}, frac(|shift|>=0.05)={:.3}",
        mean_abs_shift, p90_shift, max_shift, frac_ge_05
    );

    // Build training tensors for both models.
    let xs_blind: Vec<Vec<f32>> = train_idx.iter().map(|&i| samples[i].pos_feat.clone()).collect();
    let xs_cond: Vec<Vec<f32>> = train_idx
        .iter()
        .map(|&i| {
            let mut v = Vec::with_capacity(112 + 63);
            v.extend_from_slice(&samples[i].pos_feat);
            v.extend_from_slice(&samples[i].bel_feat);
            v
        })
        .collect();
    let ys_train: Vec<[f32; 7]> = train_idx.iter().map(|&i| samples[i].splats).collect();
    let masks_train: Vec<[bool; 7]> = train_idx.iter().map(|&i| samples[i].legal_mask).collect();

    let t_train = Instant::now();
    let mut blind_net = TinyMlp::new(112, 64, 32, 7, derive(seed, 0x1111));
    let mut cond_net = TinyMlp::new(112 + 63, 64, 32, 7, derive(seed, 0x2222));

    blind_net.train(&xs_blind, &ys_train, &masks_train, epochs, 32, 3e-3, 1e-4, derive(seed, 0x3333));
    cond_net.train(&xs_cond, &ys_train, &masks_train, epochs, 32, 3e-3, 1e-4, derive(seed, 0x4444));
    let train_sec = t_train.elapsed().as_secs_f64();

    println!(
        "Trained both tiny MLPs in {:.2}s (blind params={}, belief-cond params={})",
        train_sec,
        blind_net.num_params(),
        cond_net.num_params()
    );
    println!();
    println!("--- Results: Belief-blind (position-only) baseline ---");
    print_metrics("train (seen pos x train bel)", &eval_subset(&samples, &train_idx, &blind_net, false, &uniform_by_pos));
    print_metrics("HELD-OUT seen pos x ALL unseen bel", &eval_subset(&samples, &seen_pos_unseen_all, &blind_net, false, &uniform_by_pos));
    print_metrics("  seen pos x unseen COMPOSITIONAL", &eval_subset(&samples, &seen_pos_unseen_comp, &blind_net, false, &uniform_by_pos));
    print_metrics("  seen pos x unseen NOVEL-VOID", &eval_subset(&samples, &seen_pos_unseen_novel, &blind_net, false, &uniform_by_pos));
    print_metrics("HELD-OUT unseen pos x train bel", &eval_subset(&samples, &unseen_pos_seen_bel, &blind_net, false, &uniform_by_pos));
    print_metrics("HELD-OUT unseen pos x ALL unseen bel", &eval_subset(&samples, &unseen_pos_unseen_all, &blind_net, false, &uniform_by_pos));

    println!();
    println!("--- Results: Belief-conditioned tiny MLP ---");
    print_metrics("train (seen pos x train bel)", &eval_subset(&samples, &train_idx, &cond_net, true, &uniform_by_pos));
    print_metrics("HELD-OUT seen pos x ALL unseen bel", &eval_subset(&samples, &seen_pos_unseen_all, &cond_net, true, &uniform_by_pos));
    print_metrics("  seen pos x unseen COMPOSITIONAL", &eval_subset(&samples, &seen_pos_unseen_comp, &cond_net, true, &uniform_by_pos));
    print_metrics("  seen pos x unseen NOVEL-VOID", &eval_subset(&samples, &seen_pos_unseen_novel, &cond_net, true, &uniform_by_pos));
    print_metrics("HELD-OUT unseen pos x train bel", &eval_subset(&samples, &unseen_pos_seen_bel, &cond_net, true, &uniform_by_pos));
    print_metrics("HELD-OUT unseen pos x ALL unseen bel", &eval_subset(&samples, &unseen_pos_unseen_all, &cond_net, true, &uniform_by_pos));

    println!();
    println!("--- Per-belief breakdown on unseen NOVEL-VOID beliefs (seen positions) ---");
    for (bi, bel) in beliefs.iter().enumerate() {
        if bel.split != BeliefSplit::UnseenNovelVoid {
            continue;
        }
        let sub: Vec<usize> = seen_pos_unseen_novel
            .iter()
            .copied()
            .filter(|&idx| samples[idx].belief_idx == bi)
            .collect();
        let m_blind = eval_subset(&samples, &sub, &blind_net, false, &uniform_by_pos);
        let m_cond = eval_subset(&samples, &sub, &cond_net, true, &uniform_by_pos);
        println!(
            "  {:<12} pairs={:<3} blind_MAE={:.4} -> cond_MAE={:.4} (shift_r={:+.4}, big_r={:+.4}, n_big={})",
            bel.name, m_cond.n_pairs, m_blind.mae, m_cond.mae, m_cond.shift_r, m_cond.big_shift_r, m_cond.big_shift_n
        );
    }

    println!();
    println!("Total elapsed: {:.2}s", t0.elapsed().as_secs_f64());
}
