// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! Count-flow zone census and early-cutoff measurement under Zeb/Walt play
//! across the 22 Count Terrain hands (`scratch/count-flow/hands/d*.json`).
//!
//! Run from `zeb/`:
//!   cargo run --release --locked --example count_flow_drop -- \
//!     --data-dir /Users/jason/code/mk5-main/scratch/count-flow \
//!     --out /tmp/count-flow-zeb-results.json

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::path::{Path, PathBuf};

use scenario_core::field::FieldNet;
use scenario_core::planner::{
    analyze_line, decide, fsum, splitmix, Config, Decision, Draw, Reading, Rec, Tie, ALL_TILES,
    DRAW_BUDGET, HAND_TOTAL, MAX_WORLDS,
};
use scenario_core::rules::{pips, Rules};
use serde::{Deserialize, Serialize};

/// Zeb's embedded field net weights (identical to `zeb/src/lib.rs`).
pub const NET: &[u8] = include_bytes!("../net/margin_d250k_h128x64.fnet");

/// Zeb's cell floor below the root (identical to `zeb/src/lib.rs`).
pub const FLOOR: usize = 16;

/// Zeb's soft reading parameters (identical to `zeb/src/lib.rs`).
pub const READING: Reading = Reading { uniform: true, margin: 1 << 22, eps: 0.28 };

/// Default worlds per decision (matches `scratch/count-flow/zeb/qs.mjs`).
pub const DEFAULT_WORLDS: usize = 512;

/// Total count points in Texas 42 (3-2=5, 4-1=5, 5-0=5, 5-5=10, 6-4=10).
pub const TOTAL_COUNT: u8 = 35;

/// The five count tiles and their point values.
pub const COUNT_TILES: [(u8, u8); 5] = [
    (8, 5),   // 3-2
    (11, 5),  // 4-1
    (15, 5),  // 5-0
    (20, 10), // 5-5
    (25, 10), // 6-4
];

/// Mask of the five count tiles.
pub const COUNT_MASK: u32 = (1 << 8) | (1 << 11) | (1 << 15) | (1 << 20) | (1 << 25);

/// The four count-flow zones from `scratch/count-flow/zones.py` (for a 30 bid).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Zone {
    /// Safe is locked: `theirs_count + out_count <= 5` (guaranteed make at bid 30).
    Locked = 0,
    /// Still open: `theirs_count <= 5` and `theirs_count + out_count > 5`.
    Open = 1,
    /// Contested: `theirs_count == 10` (set iff defenders take 3+ tricks).
    Contested = 2,
    /// Dead: `theirs_count >= 15` (guaranteed set at bid 30).
    Dead = 3,
}

/// Classify a count state `(theirs_count, out_count)` into the four count-flow zones
/// from `zones.py` (for a 30 bid).
#[inline]
pub fn classify_zone(theirs_count: u8, out_count: u8) -> Zone {
    if theirs_count >= 15 {
        Zone::Dead
    } else if theirs_count >= 10 {
        Zone::Contested
    } else if theirs_count + out_count <= 5 {
        Zone::Locked
    } else {
        Zone::Open
    }
}

/// Exact decided-by-points status for a contract `bid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactStatus {
    Undecided,
    Make,
    Set,
}

/// Classify exact decided-by-points: `ours >= bid` => Make, `theirs > 42 - bid` => Set.
#[inline]
pub fn classify_exact(ours_banked: u8, theirs_banked: u8, bid: u8) -> ExactStatus {
    if ours_banked >= bid {
        ExactStatus::Make
    } else if theirs_banked > (HAND_TOTAL as u8) - bid {
        ExactStatus::Set
    } else {
        ExactStatus::Undecided
    }
}

/// Count points carried by a single tile id (0, 5, or 10).
#[inline]
pub fn tile_count_pts(tile: u8) -> u8 {
    let (h, l) = pips(tile);
    match h + l {
        5 => 5,
        10 => 10,
        _ => 0,
    }
}

/// Count points carried by a 4-tile trick (0..=25).
#[inline]
pub fn trick_count_pts(trick: &[u8; 4]) -> u8 {
    trick.iter().map(|&t| tile_count_pts(t)).sum()
}

/// Parse a tile string like `"6-4"` into its triangular tile id `0..=27`.
pub fn parse_tile(s: &str) -> u8 {
    let mut parts = s.split('-');
    let a: u8 = parts.next().expect("high pip").parse().expect("pip u8");
    let b: u8 = parts.next().expect("low pip").parse().expect("pip u8");
    let (h, l) = if a >= b { (a, b) } else { (b, a) };
    h * (h + 1) / 2 + l
}

/// Format a tile id `0..=27` as `"h-l"`.
pub fn fmt_tile(t: u8) -> String {
    let (h, l) = pips(t);
    format!("{h}-{l}")
}

/// Build a hand bitmask from 7 tile ids.
pub fn hand_mask(tiles: &[u8]) -> u32 {
    tiles.iter().fold(0u32, |m, &t| m | (1 << t))
}

/// Build Zeb's pip-trump `Config` (matches `zeb/src/lib.rs`).
pub fn zeb_config(field: FieldNet, worlds: usize, seed: u64, reading: bool) -> Config {
    let reading_cfg = reading.then_some(READING);
    Config {
        rungs: vec![(worlds, None, FLOOR)],
        make: true,
        seed,
        field: Some(field),
        field_eps: 0.0,
        draw: if reading_cfg.is_some() { Draw::Posterior } else { Draw::Uniform },
        draw_budget: DRAW_BUDGET,
        convention: None,
        reading: reading_cfg,
        tie: Tie::Margin { band: 0.0 },
        void_miss: 0.0,
        cohort: None,
    }
}

// -- Count-flow & exact-decided cutoff ablation planner ----------------------

/// Early-cutoff mode tested inside the Zeb rung-0 planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutoffMode {
    /// Never stop early in `compute`; evaluate all cells down to trick 7.
    None,
    /// Stop when count-flow zone is Locked (`theirs_count + out_count <= 5` -> 1.0)
    /// or Dead (`theirs_count >= 15` -> 0.0).
    CountFlow,
    /// Stop when exact points decide the contract (`ours_banked >= bid` -> 1.0
    /// or `theirs_banked > 42 - bid` -> 0.0), matching `scenario_core::planner::Inv::settled`.
    ExactPoints,
}

const WORDS: usize = MAX_WORLDS / 64;

#[derive(Default)]
struct Fx(u64);
impl Fx {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
impl Hasher for Fx {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.add(v as u64);
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.add(v as u64);
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
}
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Bits([u64; WORDS]);
impl Hash for Bits {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for w in self.0 {
            state.write_u64(w);
        }
    }
}
impl Bits {
    fn none() -> Self {
        Bits([0; WORDS])
    }
    fn everyone(n: usize) -> Self {
        let mut b = Bits::none();
        for r in 0..n {
            b.set(r);
        }
        b
    }
    #[inline]
    fn set(&mut self, r: usize) {
        self.0[r / 64] |= 1 << (r % 64);
    }
    fn count(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(i, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    None
                } else {
                    let b = w.trailing_zeros() as usize;
                    w &= w - 1;
                    Some(i * 64 + b)
                }
            })
        })
    }
}

#[inline]
fn mask_tiles(mut mask: u32) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if mask == 0 {
            None
        } else {
            let t = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            Some(t)
        }
    })
}

fn mix(parts: &[u64]) -> u64 {
    let mut h = 0u64;
    for &p in parts {
        h = splitmix(h ^ p);
    }
    h
}

fn best_tile(q: &[(u8, f64)], maximize: bool) -> u8 {
    let mut it = q.iter();
    let (mut bt, mut bv) = *it.next().expect("a legal play exists");
    for &(t, v) in it {
        if (maximize && v > bv) || (!maximize && v < bv) {
            bt = t;
            bv = v;
        }
    }
    bt
}

/// Compute `(theirs_count, out_count)` from a public `Rec` (only exact at trick boundaries
/// or by tracking count; note `banked[t] = count[t] + tricks[t]`, and since `count` is a
/// multiple of 5 while `tricks <= 7`, we track `theirs_count` and `out_count` explicitly
/// alongside `Rec` in our cutoff planner).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CountState {
    pub theirs_count: u8,
    pub out_count: u8,
}

impl CountState {
    fn from_plays(rules: &Rules, bidder: u8, plays: &[(u8, u8)]) -> Self {
        let bt = (bidder % 2) as usize;
        let mut rec = Rec::opening(bidder);
        let mut theirs_count = 0u8;
        let mut played_count = 0u8;
        for &(_, tile) in plays {
            if rec.n == 3 {
                let t4 = [rec.trick[0], rec.trick[1], rec.trick[2], tile];
                let winner = (rec.leader + rules.winner_offset(&t4)) % 4;
                let c = trick_count_pts(&t4);
                played_count += c;
                if (winner % 2) as usize != bt {
                    theirs_count += c;
                }
            }
            rec = rec.advance(tile, rules);
        }
        CountState { theirs_count, out_count: TOTAL_COUNT - played_count }
    }

    #[inline]
    fn advance(&self, rec: &Rec, tile: u8, rules: &Rules, bt: usize) -> Self {
        if rec.n < 3 {
            return *self;
        }
        let t4 = [rec.trick[0], rec.trick[1], rec.trick[2], tile];
        let winner = (rec.leader + rules.winner_offset(&t4)) % 4;
        let c = trick_count_pts(&t4);
        let mut next = *self;
        next.out_count -= c;
        if (winner % 2) as usize != bt {
            next.theirs_count += c;
        }
        next
    }
}

/// Result of running our cutoff-ablated rung-0 planner on a decision.
#[derive(Debug, Clone)]
pub struct CutoffRun {
    pub tile: u8,
    pub q: Vec<(u8, f64)>,
    pub nodes: u64,
    pub settled_hits: u64,
}

pub struct CutoffPlanner<'a> {
    rules: &'a Rules,
    field: &'a FieldNet,
    viewer: u8,
    bt: usize,
    bid: i32,
    maximize: bool,
    floor: usize,
    mode: CutoffMode,
    worlds: &'a [[u32; 4]],
    weights: &'a [f64],
    tapes: Vec<u64>,
    pi: Map<(u8, u32, Rec), u8>,
    memo: Map<(Rec, Bits), f64>,
    nodes: u64,
    settled_hits: u64,
}

impl<'a> CutoffPlanner<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        rules: &'a Rules,
        field: &'a FieldNet,
        viewer: u8,
        bidder: u8,
        bid: i32,
        root: Rec,
        root_cs: CountState,
        seed: u64,
        exact_fiber: bool,
        mode: CutoffMode,
        worlds: &'a [[u32; 4]],
        weights: &'a [f64],
    ) -> CutoffRun {
        let bt = (bidder % 2) as usize;
        let own = worlds[0][viewer as usize] & !root.played;
        let inv_seed = mix(&[
            seed,
            viewer as u64,
            own as u64,
            root.pack(),
            root.forbid[0] as u64,
            root.forbid[1] as u64,
            root.forbid[2] as u64,
            root.forbid[3] as u64,
        ]);
        let tapes = (0..worlds.len()).map(|i| mix(&[inv_seed, i as u64])).collect();
        let mut p = CutoffPlanner {
            rules,
            field,
            viewer,
            bt,
            bid,
            maximize: (viewer as usize) % 2 == bt,
            floor: if exact_fiber { 1 } else { FLOOR },
            mode,
            worlds,
            weights,
            tapes,
            pi: Map::default(),
            memo: Map::default(),
            nodes: 0,
            settled_hits: 0,
        };
        let everyone = Bits::everyone(worlds.len());
        let total = p.mass(&everyone);
        let q: Vec<(u8, f64)> = mask_tiles(rules.legal(own, root.led()))
            .map(|t| {
                let nr = root.advance(t, rules);
                let nc = root_cs.advance(&root, t, rules, bt);
                (t, p.value(nr, nc, everyone) / total)
            })
            .collect();
        let tile = p.choose(&root, root_cs, &q);
        CutoffRun { tile, q, nodes: p.nodes, settled_hits: p.settled_hits }
    }

    fn choose(&mut self, root: &Rec, root_cs: CountState, q: &[(u8, f64)]) -> u8 {
        let tile = best_tile(q, self.maximize);
        let top = q.iter().find(|&&(t, _)| t == tile).unwrap().1;
        let tied: Vec<u8> = q
            .iter()
            .filter(|&&(_, v)| if self.maximize { v >= top } else { v <= top })
            .map(|&(t, _)| t)
            .collect();
        if tied.len() < 2 {
            return tile;
        }
        let m: Vec<(u8, f64)> = tied
            .into_iter()
            .map(|t| {
                let mut leaf = vec![0.0; self.worlds.len()];
                let nr = root.advance(t, self.rules);
                let nc = root_cs.advance(root, t, self.rules, self.bt);
                self.trace(nr, nc, Bits::everyone(self.worlds.len()), &mut leaf);
                let mm = fsum((0..self.worlds.len()).map(|r| self.weights[r] * leaf[r]));
                (t, mm)
            })
            .collect();
        best_tile(&m, self.maximize)
    }

    fn value(&mut self, rec: Rec, cs: CountState, alive: Bits) -> f64 {
        if let Some(&v) = self.memo.get(&(rec, alive)) {
            return v;
        }
        let v = self.compute(rec, cs, alive);
        self.memo.insert((rec, alive), v);
        v
    }

    fn settled(&self, rec: &Rec, cs: CountState) -> Option<f64> {
        match self.mode {
            CutoffMode::None => {}
            CutoffMode::CountFlow => {
                if self.bid == 30 {
                    match classify_zone(cs.theirs_count, cs.out_count) {
                        Zone::Locked => return Some(1.0),
                        Zone::Dead => return Some(0.0),
                        Zone::Open | Zone::Contested => {}
                    }
                }
            }
            CutoffMode::ExactPoints => {
                if rec.banked[self.bt] as i32 >= self.bid {
                    return Some(1.0);
                }
                if rec.banked[1 - self.bt] as i32 > HAND_TOTAL - self.bid {
                    return Some(0.0);
                }
            }
        }
        if rec.finished() {
            let u = if rec.banked[self.bt] as i32 >= self.bid { 1.0 } else { 0.0 };
            return Some(u);
        }
        None
    }

    fn compute(&mut self, rec: Rec, cs: CountState, alive: Bits) -> f64 {
        self.nodes += 1;
        if let Some(u) = self.settled(&rec, cs) {
            if !rec.finished() {
                self.settled_hits += 1;
            }
            return u * self.mass(&alive);
        }
        let seat = rec.seat();
        if seat == self.viewer {
            if alive.count() < self.floor {
                let hand = self.worlds[0][seat as usize] & !rec.played;
                let t = self.net_move(seat, hand, &rec);
                let nc = cs.advance(&rec, t, self.rules, self.bt);
                return self.value(rec.advance(t, self.rules), nc, alive);
            }
            let hand = self.worlds[0][seat as usize] & !rec.played;
            let mut best = if self.maximize { f64::NEG_INFINITY } else { f64::INFINITY };
            for t in mask_tiles(self.rules.legal(hand, rec.led())) {
                let nc = cs.advance(&rec, t, self.rules, self.bt);
                let v = self.value(rec.advance(t, self.rules), nc, alive);
                best = if self.maximize { best.max(v) } else { best.min(v) };
            }
            return best;
        }
        let buckets = self.partition(seat, &rec, &alive);
        let values: Vec<f64> = buckets
            .into_iter()
            .map(|(t, cell)| {
                let nc = cs.advance(&rec, t, self.rules, self.bt);
                self.value(rec.advance(t, self.rules), nc, cell)
            })
            .collect();
        fsum(values.into_iter())
    }

    fn trace(&mut self, rec: Rec, cs: CountState, alive: Bits, leaf: &mut [f64]) {
        if rec.finished() {
            let m = rec.banked[self.bt] as f64 - rec.banked[1 - self.bt] as f64;
            for r in alive.iter() {
                leaf[r] = m;
            }
            return;
        }
        if self.settled(&rec, cs).is_some() {
            for r in alive.iter() {
                leaf[r] = self.playout_margin(r, &rec);
            }
            return;
        }
        let seat = rec.seat();
        if seat == self.viewer {
            let hand = self.worlds[0][seat as usize] & !rec.played;
            let t = if alive.count() < self.floor {
                self.net_move(seat, hand, &rec)
            } else {
                let q: Vec<(u8, f64)> = mask_tiles(self.rules.legal(hand, rec.led()))
                    .map(|t| {
                        let nc = cs.advance(&rec, t, self.rules, self.bt);
                        (t, self.value(rec.advance(t, self.rules), nc, alive))
                    })
                    .collect();
                best_tile(&q, self.maximize)
            };
            let nc = cs.advance(&rec, t, self.rules, self.bt);
            self.trace(rec.advance(t, self.rules), nc, alive, leaf);
            return;
        }
        for (t, cell) in self.partition(seat, &rec, &alive) {
            let nc = cs.advance(&rec, t, self.rules, self.bt);
            self.trace(rec.advance(t, self.rules), nc, cell, leaf);
        }
    }

    fn playout_margin(&self, r: usize, rec: &Rec) -> f64 {
        let world = self.worlds[r];
        let tape = self.tapes[r];
        let mut played = rec.played;
        let mut leader = rec.leader;
        let mut n = rec.n as usize;
        let mut trick = [rec.trick[0], rec.trick[1], rec.trick[2], 0u8];
        let mut banked = rec.banked;
        while played != ALL_TILES {
            let seat = (leader as usize + n) % 4;
            let hand = world[seat] & !played;
            let legal = if n > 0 {
                let f = hand & self.rules.followers(trick[0]);
                if f != 0 { f } else { hand }
            } else {
                hand
            };
            let tile = if legal & (legal - 1) == 0 {
                legal.trailing_zeros() as u8
            } else {
                let mut key = played as u64 | (leader as u64) << 28 | (n as u64) << 30;
                for (i, &t) in trick[..n].iter().enumerate() {
                    key |= (t as u64) << (32 + 5 * i);
                }
                key |= (banked[0] as u64) << 47 | (banked[1] as u64) << 53;
                let cnt = legal.count_ones() as u64;
                let idx = (splitmix(tape ^ key) % cnt) as usize;
                mask_tiles(legal).nth(idx).unwrap()
            };
            played |= 1 << tile;
            trick[n] = tile;
            n += 1;
            if n == 4 {
                leader = (leader + self.rules.winner_offset(&trick)) % 4;
                banked[(leader % 2) as usize] += self.rules.trick_points(&trick);
                n = 0;
                trick = [0; 4];
            }
        }
        banked[self.bt] as f64 - banked[1 - self.bt] as f64
    }

    fn partition(&mut self, seat: u8, rec: &Rec, alive: &Bits) -> Vec<(u8, Bits)> {
        let mut buckets: Vec<(u8, Bits)> = Vec::with_capacity(8);
        for r in alive.iter() {
            let hand = self.worlds[r][seat as usize] & !rec.played;
            let tile = self.net_move(seat, hand, rec);
            match buckets.iter_mut().find(|(t, _)| *t == tile) {
                Some((_, cell)) => cell.set(r),
                None => {
                    let mut cell = Bits::none();
                    cell.set(r);
                    buckets.push((tile, cell));
                }
            }
        }
        buckets
    }

    fn net_move(&mut self, seat: u8, hand: u32, rec: &Rec) -> u8 {
        let key = (seat, hand, *rec);
        if let Some(&t) = self.pi.get(&key) {
            return t;
        }
        let legal = self.rules.legal(hand, rec.led());
        let t = if legal & (legal - 1) == 0 {
            legal.trailing_zeros() as u8
        } else {
            self.field.decide(self.rules, seat, hand, rec, self.bid, self.bt)
        };
        self.pi.insert(key, t);
        t
    }

    fn mass(&self, alive: &Bits) -> f64 {
        fsum(alive.iter().map(|r| self.weights[r]))
    }
}

// -- Replay & zone census on Zeb's planned line ------------------------------

/// Per-trick zone and exact-decided shares for one arm (k = 0..=7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmZones {
    pub decl: u8,
    pub lead: String,
    pub pmake: f64,
    /// For each k in 0..=7: `[locked, open, contested, dead]`.
    pub bands: Vec<[f64; 4]>,
    /// For each k in 0..=7: `locked + dead` (droppable by count-flow).
    pub droppable_cf: Vec<f64>,
    /// For each k in 0..=7: `[exact_make, exact_set, exact_decided]`.
    pub exact: Vec<[f64; 3]>,
    /// At k = 7: contested worlds that made vs set.
    pub contested_made: f64,
    pub contested_set: f64,
}

/// Replay a set of worlds under Zeb's contingent line (from `analyze_line`) for a fixed
/// root `lead` tile, falling back to `FieldNet` once a world leaves the planned line
/// (i.e. after `settled()` stopped the planner). Returns trick-by-trick zone & exact-decided stats.
pub fn measure_arm_zones(
    rules: &Rules,
    field: &FieldNet,
    bidder: u8,
    bid: u8,
    lead: u8,
    worlds: &[[u32; 4]],
    weights: &[f64],
    steps: &[scenario_core::planner::Step],
) -> ArmZones {
    let bt = (bidder % 2) as usize;
    let total_w = fsum(weights.iter().copied());
    // Index Zeb's planned moves by the exact play history reaching each viewer cell.
    let mut plan_map: HashMap<Vec<(u8, u8)>, u8> = HashMap::with_capacity(steps.len());
    for s in steps {
        plan_map.insert(s.plays.clone(), s.tile);
    }

    let mut zone_w = [[0.0f64; 4]; 8];
    let mut exact_w = [[0.0f64; 3]; 8]; // [make, set, decided]
    let mut make_w = 0.0f64;
    let mut contested_made_w = 0.0f64;
    let mut contested_set_w = 0.0f64;

    for (r, world) in worlds.iter().enumerate() {
        let w = weights[r];
        let mut rec = Rec::opening(bidder);
        let mut path: Vec<(u8, u8)> = Vec::with_capacity(28);
        let mut theirs_count = 0u8;
        let mut played_count = 0u8;

        // k = 0 (before trick 1)
        let z0 = classify_zone(0, TOTAL_COUNT);
        zone_w[0][z0 as usize] += w;
        match classify_exact(0, 0, bid) {
            ExactStatus::Make => {
                exact_w[0][0] += w;
                exact_w[0][2] += w;
            }
            ExactStatus::Set => {
                exact_w[0][1] += w;
                exact_w[0][2] += w;
            }
            ExactStatus::Undecided => {}
        }

        let mut locked_seen = false;
        let mut dead_seen = false;
        let mut exact_make_seen = false;
        let mut exact_set_seen = false;

        for trick_idx in 1..=7 {
            let mut t4 = [0u8; 4];
            let leader = rec.leader;
            for pos in 0..4 {
                let seat = rec.seat();
                let tile = if trick_idx == 1 && pos == 0 {
                    lead
                } else if seat == bidder {
                    if let Some(&t) = plan_map.get(&path) {
                        t
                    } else {
                        let hand = world[seat as usize] & !rec.played;
                        let legal = rules.legal(hand, rec.led());
                        if legal & (legal - 1) == 0 {
                            legal.trailing_zeros() as u8
                        } else {
                            field.decide(rules, seat, hand, &rec, bid as i32, bt)
                        }
                    }
                } else {
                    let hand = world[seat as usize] & !rec.played;
                    let legal = rules.legal(hand, rec.led());
                    if legal & (legal - 1) == 0 {
                        legal.trailing_zeros() as u8
                    } else {
                        field.decide(rules, seat, hand, &rec, bid as i32, bt)
                    }
                };
                t4[pos] = tile;
                path.push((seat, tile));
                rec = rec.advance(tile, rules);
            }
            let winner = (leader + rules.winner_offset(&t4)) % 4;
            let c = trick_count_pts(&t4);
            played_count += c;
            if (winner % 2) as usize != bt {
                theirs_count += c;
            }
            let out_count = TOTAL_COUNT - played_count;
            let z = classify_zone(theirs_count, out_count);
            zone_w[trick_idx][z as usize] += w;

            if z == Zone::Locked {
                locked_seen = true;
            }
            if z == Zone::Dead {
                dead_seen = true;
            }

            let ours_b = rec.banked[bt];
            let theirs_b = rec.banked[1 - bt];
            match classify_exact(ours_b, theirs_b, bid) {
                ExactStatus::Make => {
                    exact_make_seen = true;
                    exact_w[trick_idx][0] += w;
                    exact_w[trick_idx][2] += w;
                }
                ExactStatus::Set => {
                    exact_set_seen = true;
                    exact_w[trick_idx][1] += w;
                    exact_w[trick_idx][2] += w;
                }
                ExactStatus::Undecided => {}
            }

            if trick_idx == 7 {
                let made = ours_b >= bid;
                assert!(
                    !locked_seen || made,
                    "invariant violated: locked world did not make (ours={ours_b}, theirs={theirs_b})"
                );
                assert!(
                    !dead_seen || !made,
                    "invariant violated: dead world made (ours={ours_b}, theirs={theirs_b})"
                );
                assert!(!exact_make_seen || made, "invariant violated: exact_make did not make");
                assert!(!exact_set_seen || !made, "invariant violated: exact_set made");
                if made {
                    make_w += w;
                }
                if z == Zone::Contested {
                    if made {
                        contested_made_w += w;
                    } else {
                        contested_set_w += w;
                    }
                }
            }
        }
    }

    let bands: Vec<[f64; 4]> = (0..=7)
        .map(|k| [0, 1, 2, 3].map(|j| zone_w[k][j] / total_w))
        .collect();
    let droppable_cf: Vec<f64> = bands.iter().map(|b| b[0] + b[3]).collect();
    let exact: Vec<[f64; 3]> = (0..=7)
        .map(|k| [0, 1, 2].map(|j| exact_w[k][j] / total_w))
        .collect();

    ArmZones {
        decl: rules.decl,
        lead: fmt_tile(lead),
        pmake: make_w / total_w,
        bands,
        droppable_cf,
        exact,
        contested_made: contested_made_w / total_w,
        contested_set: contested_set_w / total_w,
    }
}

// -- Input JSON schemas from scratch/count-flow ------------------------------

#[derive(Debug, Deserialize)]
struct HandFile {
    #[allow(dead_code)]
    deal: u32,
    hand: Vec<String>,
    bid: u8,
    arms: Vec<HandArm>,
}

#[derive(Debug, Deserialize)]
struct HandArm {
    decl: u8,
    #[allow(dead_code)]
    lead: String,
    #[allow(dead_code)]
    pmake: f64,
}

#[derive(Debug, Deserialize)]
struct ZonesFile {
    #[allow(dead_code)]
    deal: u32,
    arms: Vec<UniformZoneArm>,
}

#[derive(Debug, Deserialize)]
struct UniformZoneArm {
    decl: u8,
    lead: String,
    pmake: f64,
    bands: Vec<[f64; 4]>,
    contested_made: f64,
    contested_set: f64,
}

// -- Output JSON schemas -----------------------------------------------------

#[derive(Debug, Serialize)]
struct CutoffComparison {
    deal: u32,
    decl: u8,
    zeb_tile: String,
    tile_none: String,
    tile_cf: String,
    tile_exact: String,
    tile_matches_all: bool,
    max_q_diff_cf_vs_none: f64,
    max_q_diff_exact_vs_none: f64,
    max_q_diff_exact_vs_core: f64,
    nodes_none: u64,
    nodes_cf: u64,
    nodes_exact: u64,
    nodes_core: u64,
    settled_hits_cf: u64,
    settled_hits_exact: u64,
    zeb_pmake: f64,
    uniform_same_lead_pmake: f64,
    zeb_zones: ArmZones,
    uniform_zones: [Vec<[f64; 4]>; 1],
    uniform_droppable_cf: Vec<f64>,
    uniform_contested_made: f64,
    uniform_contested_set: f64,
}

#[derive(Debug, Serialize)]
struct MidHandTrickStats {
    trick: usize,
    hands_total: usize,
    hands_already_locked: usize,
    hands_already_dead: usize,
    hands_already_exact_decided: usize,
    hands_open_planned: usize,
    /// Among planned (undecided, non-forced) mid-hand decisions:
    tile_mismatches_cf: usize,
    tile_mismatches_exact: usize,
    max_q_diff_cf: f64,
    max_q_diff_exact: f64,
    nodes_none_total: u64,
    nodes_cf_total: u64,
    nodes_exact_total: u64,
}

#[derive(Debug, Serialize)]
struct ExperimentReport {
    worlds: usize,
    seed: u64,
    deals: usize,
    hand_trumps: usize,
    root_comparisons: Vec<CutoffComparison>,
    /// Mean across all 44 hand-trump pairs (Zeb's chosen lead) for k = 0..=7.
    mean_zeb_bands: Vec<[f64; 4]>,
    mean_zeb_droppable_cf: Vec<f64>,
    mean_zeb_exact: Vec<[f64; 3]>,
    mean_uniform_bands: Vec<[f64; 4]>,
    mean_uniform_droppable_cf: Vec<f64>,
    /// Mean across the 22 deals' top trump (Zeb's preferred trump) for k = 0..=7.
    top_trump_zeb_droppable_cf: Vec<f64>,
    top_trump_zeb_exact_decided: Vec<f64>,
    top_trump_uniform_droppable_cf: Vec<f64>,
    /// Totals for node savings at root (44 hand-trump pairs).
    root_nodes_none_total: u64,
    root_nodes_cf_total: u64,
    root_nodes_exact_total: u64,
    root_tile_mismatches_cf: usize,
    root_tile_mismatches_exact: usize,
    root_max_q_diff_cf: f64,
    root_max_q_diff_exact: f64,
    midhand_by_trick: Vec<MidHandTrickStats>,
}

/// Run the full measurement on a given `data_dir` containing `hands/index.json`,
/// `hands/d*.json`, and `zones/d*.json`.
fn run_experiment(data_dir: &Path, worlds: usize, seed: u64) -> ExperimentReport {
    let field = FieldNet::from_bytes(NET).expect("embedded field net parses");
    let idx_path = data_dir.join("hands/index.json");
    let deals: Vec<u32> = serde_json::from_str(&fs::read_to_string(&idx_path).expect("read index.json"))
        .expect("parse index.json");

    let mut root_comparisons = Vec::new();
    // Track top trump per deal (highest Zeb pmake of the 2 candidate trumps).
    let mut top_indices = Vec::new();
    // Also collect (deal, decl, hand_tiles, first_world) for mid-hand trick 2..6 replay.
    let mut midhand_seeds: Vec<(u32, u8, Vec<u8>, [u32; 4])> = Vec::new();

    for &deal in &deals {
        let hf: HandFile = serde_json::from_str(
            &fs::read_to_string(data_dir.join(format!("hands/d{deal}.json"))).expect("read hand"),
        )
        .expect("parse hand");
        let zf: ZonesFile = serde_json::from_str(
            &fs::read_to_string(data_dir.join(format!("zones/d{deal}.json"))).expect("read zones"),
        )
        .expect("parse zones");
        assert_eq!(hf.bid, 30, "expected bid 30 for deal {deal}");

        let hand_tiles: Vec<u8> = hf.hand.iter().map(|s| parse_tile(s)).collect();
        let own = hand_mask(&hand_tiles);

        // Preserve order of distinct candidate declarations in hands/d*.json.
        let mut decls = Vec::new();
        for a in &hf.arms {
            if !decls.contains(&a.decl) {
                decls.push(a.decl);
            }
        }

        let start_idx = root_comparisons.len();
        let mut best_pmake = -1.0f64;
        let mut best_offset = 0usize;

        for (di, &decl) in decls.iter().enumerate() {
            let rules = Rules::new(decl).expect("valid pip trump");
            let cfg = zeb_config(field.clone(), worlds, seed, true);
            let rec = Rec::opening(0);
            let decision = Decision {
                rules: &rules,
                viewer: 0,
                own,
                rec,
                bid: 30,
                bidder: 0,
                plays: &[],
                auction: None,
            };

            let analysis = analyze_line(&cfg, &decision, None);
            let (core_tile, core_q, core_nodes, _) = decide(&cfg, &decision, None);
            assert_eq!(analysis.tile, core_tile);
            assert_eq!(analysis.q, core_q);
            assert_eq!(analysis.nodes, core_nodes);

            let root_cs = CountState { theirs_count: 0, out_count: TOTAL_COUNT };
            let run_none = CutoffPlanner::run(
                &rules,
                &field,
                0,
                0,
                30,
                rec,
                root_cs,
                seed,
                false,
                CutoffMode::None,
                &analysis.worlds,
                &analysis.weights,
            );
            let run_cf = CutoffPlanner::run(
                &rules,
                &field,
                0,
                0,
                30,
                rec,
                root_cs,
                seed,
                false,
                CutoffMode::CountFlow,
                &analysis.worlds,
                &analysis.weights,
            );
            let run_exact = CutoffPlanner::run(
                &rules,
                &field,
                0,
                0,
                30,
                rec,
                root_cs,
                seed,
                false,
                CutoffMode::ExactPoints,
                &analysis.worlds,
                &analysis.weights,
            );

            let max_diff = |a: &[(u8, f64)], b: &[(u8, f64)]| -> f64 {
                a.iter()
                    .zip(b.iter())
                    .map(|((ta, va), (tb, vb))| {
                        assert_eq!(ta, tb);
                        (va - vb).abs()
                    })
                    .fold(0.0f64, f64::max)
            };

            let max_q_diff_cf_vs_none = max_diff(&run_cf.q, &run_none.q);
            let max_q_diff_exact_vs_none = max_diff(&run_exact.q, &run_none.q);
            let max_q_diff_exact_vs_core = max_diff(&run_exact.q, &core_q);

            // Extract Zeb's planned line for its chosen opening lead.
            let line = analysis.line.as_ref().expect("analyze_line returns line");
            let (_, steps) = line.iter().find(|(t, _)| *t == analysis.tile).expect("chosen lead in line");
            let zeb_zones = measure_arm_zones(
                &rules,
                &field,
                0,
                30,
                analysis.tile,
                &analysis.worlds,
                &analysis.weights,
                steps,
            );

            let zeb_lead_str = fmt_tile(analysis.tile);
            let uni = zf
                .arms
                .iter()
                .find(|a| a.decl == decl && a.lead == zeb_lead_str)
                .expect("matching arm in zones/d*.json");
            let uni_drop: Vec<f64> = uni.bands.iter().map(|b| b[0] + b[3]).collect();

            let zeb_q_chosen = core_q.iter().find(|&&(t, _)| t == core_tile).unwrap().1;
            if zeb_q_chosen > best_pmake {
                best_pmake = zeb_q_chosen;
                best_offset = di;
            }

            // Save first world for mid-hand replay (tricks 2..6).
            midhand_seeds.push((deal, decl, hand_tiles.clone(), analysis.worlds[0]));

            root_comparisons.push(CutoffComparison {
                deal,
                decl,
                zeb_tile: zeb_lead_str.clone(),
                tile_none: fmt_tile(run_none.tile),
                tile_cf: fmt_tile(run_cf.tile),
                tile_exact: fmt_tile(run_exact.tile),
                tile_matches_all: core_tile == run_none.tile
                    && core_tile == run_cf.tile
                    && core_tile == run_exact.tile,
                max_q_diff_cf_vs_none,
                max_q_diff_exact_vs_none,
                max_q_diff_exact_vs_core,
                nodes_none: run_none.nodes,
                nodes_cf: run_cf.nodes,
                nodes_exact: run_exact.nodes,
                nodes_core: core_nodes,
                settled_hits_cf: run_cf.settled_hits,
                settled_hits_exact: run_exact.settled_hits,
                zeb_pmake: zeb_zones.pmake,
                uniform_same_lead_pmake: uni.pmake,
                zeb_zones,
                uniform_zones: [uni.bands.clone()],
                uniform_droppable_cf: uni_drop,
                uniform_contested_made: uni.contested_made,
                uniform_contested_set: uni.contested_set,
            });
        }
        top_indices.push(start_idx + best_offset);
    }

    // Mid-hand decision points across tricks 1..6 (playing out 1 deterministic deal per hand-trump
    // = 44 full hands, where seat 0 uses Zeb with reading=true and seats 1..3 use FieldNet).
    let mut midhand_acc: BTreeMap<usize, MidHandTrickStats> = BTreeMap::new();
    for trick in 1..=6 {
        midhand_acc.insert(
            trick,
            MidHandTrickStats {
                trick,
                hands_total: 0,
                hands_already_locked: 0,
                hands_already_dead: 0,
                hands_already_exact_decided: 0,
                hands_open_planned: 0,
                tile_mismatches_cf: 0,
                tile_mismatches_exact: 0,
                max_q_diff_cf: 0.0,
                max_q_diff_exact: 0.0,
                nodes_none_total: 0,
                nodes_cf_total: 0,
                nodes_exact_total: 0,
            },
        );
    }

    for &(_deal, decl, ref hand_tiles, world) in &midhand_seeds {
        let rules = Rules::new(decl).expect("valid decl");
        let cfg = zeb_config(field.clone(), worlds, seed, true);
        let mut rec = Rec::opening(0);
        let mut plays: Vec<(u8, u8)> = Vec::with_capacity(28);
        let mut own = hand_mask(hand_tiles);

        for trick in 1..=6 {
            for _pos in 0..4 {
                let seat = rec.seat();
                if seat == 0 {
                    let cs = CountState::from_plays(&rules, 0, &plays);
                    let z = classify_zone(cs.theirs_count, cs.out_count);
                    let ex = classify_exact(rec.banked[0], rec.banked[1], 30);
                    let st = midhand_acc.get_mut(&trick).unwrap();
                    st.hands_total += 1;
                    if z == Zone::Locked {
                        st.hands_already_locked += 1;
                    }
                    if z == Zone::Dead {
                        st.hands_already_dead += 1;
                    }
                    if ex != ExactStatus::Undecided {
                        st.hands_already_exact_decided += 1;
                    }

                    let legal = rules.legal(own, rec.led());
                    let tile = if legal & (legal - 1) == 0 {
                        legal.trailing_zeros() as u8
                    } else {
                        let d = Decision {
                            rules: &rules,
                            viewer: 0,
                            own,
                            rec,
                            bid: 30,
                            bidder: 0,
                            plays: &plays,
                            auction: None,
                        };
                        let a = analyze_line(&cfg, &d, None);
                        if ex == ExactStatus::Undecided {
                            st.hands_open_planned += 1;
                            let exact_fiber = a.worlds.len() < worlds;
                            let rn = CutoffPlanner::run(
                                &rules, &field, 0, 0, 30, rec, cs, seed, exact_fiber,
                                CutoffMode::None, &a.worlds, &a.weights,
                            );
                            let rc = CutoffPlanner::run(
                                &rules, &field, 0, 0, 30, rec, cs, seed, exact_fiber,
                                CutoffMode::CountFlow, &a.worlds, &a.weights,
                            );
                            let re = CutoffPlanner::run(
                                &rules, &field, 0, 0, 30, rec, cs, seed, exact_fiber,
                                CutoffMode::ExactPoints, &a.worlds, &a.weights,
                            );
                            if rc.tile != rn.tile {
                                st.tile_mismatches_cf += 1;
                            }
                            if re.tile != rn.tile {
                                st.tile_mismatches_exact += 1;
                            }
                            for ((_, va), (_, vb)) in rc.q.iter().zip(rn.q.iter()) {
                                st.max_q_diff_cf = st.max_q_diff_cf.max((va - vb).abs());
                            }
                            for ((_, va), (_, vb)) in re.q.iter().zip(rn.q.iter()) {
                                st.max_q_diff_exact = st.max_q_diff_exact.max((va - vb).abs());
                            }
                            st.nodes_none_total += rn.nodes;
                            st.nodes_cf_total += rc.nodes;
                            st.nodes_exact_total += re.nodes;
                        }
                        a.tile
                    };
                    own &= !(1 << tile);
                    plays.push((seat, tile));
                    rec = rec.advance(tile, &rules);
                } else {
                    let hand = world[seat as usize] & !rec.played;
                    let legal = rules.legal(hand, rec.led());
                    let tile = if legal & (legal - 1) == 0 {
                        legal.trailing_zeros() as u8
                    } else {
                        field.decide(&rules, seat, hand, &rec, 30, 0)
                    };
                    plays.push((seat, tile));
                    rec = rec.advance(tile, &rules);
                }
            }
        }
    }

    // Aggregate means across all 44 hand-trump pairs and top 22.
    let n = root_comparisons.len() as f64;
    let nt = top_indices.len() as f64;
    let mut mean_zeb_bands = vec![[0.0; 4]; 8];
    let mut mean_zeb_droppable_cf = vec![0.0; 8];
    let mut mean_zeb_exact = vec![[0.0; 3]; 8];
    let mut mean_uniform_bands = vec![[0.0; 4]; 8];
    let mut mean_uniform_droppable_cf = vec![0.0; 8];
    for c in &root_comparisons {
        for k in 0..=7 {
            for j in 0..4 {
                mean_zeb_bands[k][j] += c.zeb_zones.bands[k][j] / n;
                mean_uniform_bands[k][j] += c.uniform_zones[0][k][j] / n;
            }
            mean_zeb_droppable_cf[k] += c.zeb_zones.droppable_cf[k] / n;
            mean_uniform_droppable_cf[k] += c.uniform_droppable_cf[k] / n;
            for j in 0..3 {
                mean_zeb_exact[k][j] += c.zeb_zones.exact[k][j] / n;
            }
        }
    }

    let mut top_trump_zeb_droppable_cf = vec![0.0; 8];
    let mut top_trump_zeb_exact_decided = vec![0.0; 8];
    let mut top_trump_uniform_droppable_cf = vec![0.0; 8];
    for &idx in &top_indices {
        let c = &root_comparisons[idx];
        for k in 0..=7 {
            top_trump_zeb_droppable_cf[k] += c.zeb_zones.droppable_cf[k] / nt;
            top_trump_zeb_exact_decided[k] += c.zeb_zones.exact[k][2] / nt;
            top_trump_uniform_droppable_cf[k] += c.uniform_droppable_cf[k] / nt;
        }
    }

    let root_nodes_none_total = root_comparisons.iter().map(|c| c.nodes_none).sum();
    let root_nodes_cf_total = root_comparisons.iter().map(|c| c.nodes_cf).sum();
    let root_nodes_exact_total = root_comparisons.iter().map(|c| c.nodes_exact).sum();
    let root_tile_mismatches_cf = root_comparisons.iter().filter(|c| c.tile_cf != c.tile_none).count();
    let root_tile_mismatches_exact = root_comparisons.iter().filter(|c| c.tile_exact != c.tile_none).count();
    let root_max_q_diff_cf = root_comparisons.iter().map(|c| c.max_q_diff_cf_vs_none).fold(0.0, f64::max);
    let root_max_q_diff_exact = root_comparisons.iter().map(|c| c.max_q_diff_exact_vs_none).fold(0.0, f64::max);

    ExperimentReport {
        worlds,
        seed,
        deals: deals.len(),
        hand_trumps: root_comparisons.len(),
        root_comparisons,
        mean_zeb_bands,
        mean_zeb_droppable_cf,
        mean_zeb_exact,
        mean_uniform_bands,
        mean_uniform_droppable_cf,
        top_trump_zeb_droppable_cf,
        top_trump_zeb_exact_decided,
        top_trump_uniform_droppable_cf,
        root_nodes_none_total,
        root_nodes_cf_total,
        root_nodes_exact_total,
        root_tile_mismatches_cf,
        root_tile_mismatches_exact,
        root_max_q_diff_cf,
        root_max_q_diff_exact,
        midhand_by_trick: midhand_acc.into_values().collect(),
    }
}

#[allow(dead_code)]
fn main() {
    let args: Vec<String> = env::args().collect();
    let mut data_dir = PathBuf::from("../scratch/count-flow");
    let mut out_path: Option<PathBuf> = None;
    let mut worlds = DEFAULT_WORLDS;
    let mut seed = 0u64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--data-dir" => {
                i += 1;
                data_dir = PathBuf::from(&args[i]);
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(&args[i]));
            }
            "--worlds" => {
                i += 1;
                worlds = args[i].parse().expect("worlds usize");
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse().expect("seed u64");
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let report = run_experiment(&data_dir, worlds, seed);

    println!(
        "Count-flow Zeb/Walt early-drop census: {} deals, {} hand-trumps, {} worlds/decision, seed {}",
        report.deals, report.hand_trumps, report.worlds, report.seed
    );
    println!("\nMean shares across 44 hand-trumps (Zeb chosen lead vs Uniform same lead):");
    println!("k | Zeb: Locked  Open   Cont   Dead  | CF-drop Exact-drop | Uni CF-drop");
    for k in 0..=7 {
        let zb = report.mean_zeb_bands[k];
        println!(
            "{k} |      {:6.3} {:6.3} {:6.3} {:6.3} |  {:6.3}    {:6.3}  |   {:6.3}",
            zb[0], zb[1], zb[2], zb[3], report.mean_zeb_droppable_cf[k], report.mean_zeb_exact[k][2],
            report.mean_uniform_droppable_cf[k]
        );
    }
    println!(
        "\nRoot cutoff ablation (44 decisions, 512 worlds): nodes None={} CF={} ({:.1}% saved) Exact={} ({:.1}% saved)",
        report.root_nodes_none_total,
        report.root_nodes_cf_total,
        100.0 * (1.0 - report.root_nodes_cf_total as f64 / report.root_nodes_none_total as f64),
        report.root_nodes_exact_total,
        100.0 * (1.0 - report.root_nodes_exact_total as f64 / report.root_nodes_none_total as f64),
    );
    println!(
        "Root parity: tile mismatches CF={} Exact={}; max |dq| CF={:.3e} Exact={:.3e}",
        report.root_tile_mismatches_cf,
        report.root_tile_mismatches_exact,
        report.root_max_q_diff_cf,
        report.root_max_q_diff_exact,
    );

    if let Some(path) = out_path {
        fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).expect("write json");
        println!("Wrote JSON report to {}", path.display());
    }
}
