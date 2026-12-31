// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0 AND MIT
// Walt (CC0-1.0) with Zeb's layer woven in (MIT): the field net, the posterior
// draw and its reading, and the make-then-margin tie rule. See LICENSE.

//! The finite planning rule and the ladder — `scenario/planner.py`.
//!
//! ```text
//! V(C) = Σ w·u                      finished
//!      = Σ w·L                      at the search frontier
//!      = max_a Σ_o V(C_{a,o})       the deciding player chooses
//!      = Σ_o V(C_o)                 another seat acts
//! ```
//!
//! Rung k's modeled seats are rung k−1 players; rung −1 is random legal play
//! from a tape keyed on the public record — or the field net (`field.rs`),
//! which then also takes rung 0's floored moves. With `field_eps` = ε > 0
//! the net's field is F_σ: a modeled seat explores with probability ε,
//! playing the dice's tile, else the net's move, so
//! P_σ(t | hand, record, world) = ε/n + (1 − ε)·[t = the net's move]. The belief weights the live
//! player's scenarios; modeled minds weight theirs uniformly. Below the root,
//! a deciding cell thinner than its rung's floor does not maximize: the
//! decider plays the rung k−1 move for its own remaining hand. The floor
//! guards only a sample: an invocation whose fiber was enumerated outright
//! holds the exact posterior, and is never floored.
//!
//! The live rung may draw its scenarios from the field's posterior β^F
//! instead of the uniform ([`Draw::Posterior`]): the enumerated fiber weighted
//! by the likelihood L normalized, or n draws by rejection from the uniform
//! stream, equally weighted; the uniform sample when no world explains the
//! record or the proposal budget runs out (`Walt._drawn`). With a
//! [`Reading`] the likelihood is the net's set instead of its move: an
//! observed play must lie among the legal tiles the net scores within a
//! margin of its best (consistent: 1 or 0), and under the uniform likelihood
//! it weighs 1/|set| — restricted choice (`Walt.reading_likelihood`); its ε
//! softens the set as F_σ softens the move, ε/n + (1 − ε)·that, so no world
//! vanishes (#145). An [`Auction`] (per request, the live rung only) adds
//! the auction to that likelihood: per read seat, a table over the slot of
//! the hand the world says it was dealt ([`ceiling_slot`], the heuristic
//! bidder's bid ceiling), multiplied into the seat's factor (#149).
//!
//! A convention ([`Convention`], `scenario/convention.py`) overlays the live
//! seat: its sender plays the plan's best tile among the rule's allowed ones
//! at a gated position (the plan's q unchanged, [`Drawn::sent`] set); its
//! reader draws the worlds by the same rejection under the 0/1 likelihood
//! that the partner's gated decisions obeyed the rule, from the uniform draw
//! only.
//!
//! The tie rule ≺ ([`Tie`]) picks among a decision's exact ties (root
//! actions whose q is the best q as a double): the lowest tile id, or make
//! then margin — the tie with the best weighted bidder-team margin for the
//! decider's side under the plan (one root action's outcomes), then the
//! lowest id. It acts at every decision (the live root, a modeled rung's, a
//! convention sender's), never inside the plan (#120). Make then margin's
//! band δ widens the tied set to every root action within δ of the best q,
//! read from the decider's side; δ = 0 is the exact tie.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};

use crate::convention::Convention;
use crate::fiber::{sample_worlds, Fiber};
use crate::field::FieldNet;
use crate::rules::{pips, Rules};

/// Every tile: the record of a finished hand.
pub const ALL_TILES: u32 = (1 << 28) - 1;
/// Points in a hand: 35 count and one per trick.
pub const HAND_TOTAL: i32 = 42;
/// The most scenarios a rung may sample (a cell is a bitset of this width).
pub const MAX_WORLDS: usize = 1024;
const WORDS: usize = MAX_WORLDS / 64;
const HAND_SIZE: u8 = 7;
const GOLDEN: u64 = 0x9E3779B97F4A7C15;
/// "coin": the posterior's acceptance stream is `mix(seed, COIN)`.
const COIN: u64 = 0x636F_696E;
/// "void": a hidden seat's void coin is `mix(seed, VOID, seat)` (`Config::void_miss`).
const VOID: u64 = 0x766F_6964;
/// The posterior's default proposal budget (`scenario.planner.DRAW_BUDGET`).
pub const DRAW_BUDGET: u64 = 1 << 22;
/// A reading draws from the whole fiber, enumerated, when it holds at most
/// this many members (`scenario.planner.READ_ENUM`); rejection above.
pub const READ_ENUM: i64 = 1 << 20;

/// Slots of an auction table: 0 for a dealt hand with no pip suit of three
/// tiles, 1 + c for one whose best bid ceiling is c in 0..=42.
pub const AUCTION_SLOTS: usize = 44;

/// The auction as evidence on the dealt hands (`Situation.auction`): per
/// absolute seat, the likelihood of what that seat did in the auction as a
/// function of its dealt hand's [`ceiling_slot`], each entry in [0, 1]; None
/// is a seat the auction does not read.
pub type Auction = [Option<[f64; AUCTION_SLOTS]>; 4];

/// The auction slot of a dealt hand (`scenario.planner.ceiling_slot`): 0 when
/// no pip trump holds three of its tiles, else 1 + the heuristic bidder's
/// ceiling, the most over such trumps of 42 less the count the hand's offs
/// expose (`arena.hand_metrics.best_trump(hand, 3).bid_ceiling`): an off is
/// a tile with neither pip the trump and not a double, and each of its pips
/// exposes every count tile of that pip the hand does not hold, the trump's
/// excepted.
pub fn ceiling_slot(hand: u32) -> usize {
    let mut best: Option<u32> = None;
    for trump in 0..7 {
        if (hand & SUITS[trump]).count_ones() < 3 {
            continue;
        }
        let mut exposed = 0u32;
        for off in tiles(hand & !SUITS[trump] & !DOUBLES) {
            exposed |= EXPOSES[trump][off as usize];
        }
        exposed &= !hand;
        let ceiling = 42 - 10 * (exposed & TENS).count_ones() - 5 * (exposed & FIVES).count_ones();
        best = best.max(Some(ceiling));
    }
    best.map_or(0, |c| 1 + c as usize)
}

/// The tiles holding each pip.
const SUITS: [u32; 7] = {
    let mut out = [0u32; 7];
    let mut t = 0;
    while t < 28 {
        let (h, l) = pips(t);
        out[h as usize] |= 1 << t;
        out[l as usize] |= 1 << t;
        t += 1;
    }
    out
};
/// The doubles.
const DOUBLES: u32 = {
    let mut out = 0u32;
    let mut t = 0;
    while t < 28 {
        let (h, l) = pips(t);
        if h == l {
            out |= 1 << t;
        }
        t += 1;
    }
    out
};
/// The count tiles worth 10 (pips summing to 10) and 5 (summing to 5).
const TENS: u32 = pip_sum(10);
const FIVES: u32 = pip_sum(5);

const fn pip_sum(sum: u8) -> u32 {
    let mut out = 0u32;
    let mut t = 0;
    while t < 28 {
        let (h, l) = pips(t);
        if h + l == sum {
            out |= 1 << t;
        }
        t += 1;
    }
    out
}

/// Under each trump, the count tiles an off tile exposes: those sharing
/// either of its pips, the trump's excepted (the hand's own are removed after).
const EXPOSES: [[u32; 28]; 7] = {
    let mut out = [[0u32; 28]; 7];
    let mut trump = 0;
    while trump < 7 {
        let count = (TENS | FIVES) & !SUITS[trump];
        let mut t = 0;
        while t < 28 {
            let (h, l) = pips(t as u8);
            out[trump][t] = count & (SUITS[h as usize] | SUITS[l as usize]);
            t += 1;
        }
        trump += 1;
    }
    out
};

// -- hashing ------------------------------------------------------------------

/// A small multiplicative hasher for the memo tables (keys are a few words).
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
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

// -- randomness ---------------------------------------------------------------

/// One SplitMix64 output for the state `x`.
#[inline]
pub fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(GOLDEN);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn mix(parts: &[u64]) -> u64 {
    let mut h = 0u64;
    for &p in parts {
        h = splitmix(h ^ p);
    }
    h
}

/// The SplitMix64 stream: `splitmix` of a state that advances by GOLDEN.
pub struct SplitMix(u64);

impl SplitMix {
    /// The stream whose first state is `seed`.
    pub fn new(seed: u64) -> Self {
        SplitMix(seed)
    }
    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let out = splitmix(self.0);
        self.0 = self.0.wrapping_add(GOLDEN);
        out
    }
    /// Uniform on [0, 1) with 53 random bits.
    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

// -- the public record --------------------------------------------------------

/// The public record (`scenario/record.py`): everything every seat has
/// seen, which is everything a cell's scenarios share.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rec {
    /// Every tile played so far, the open trick's included.
    pub played: u32,
    /// The seat that led the open trick.
    pub leader: u8,
    /// Tiles in the open trick.
    pub n: u8,
    /// The open trick in play order; slots >= n are zero.
    pub trick: [u8; 3],
    /// Points banked by team 0 (seats 0 and 2) and team 1 (seats 1 and 3).
    pub banked: [u8; 2],
    /// Per seat: the tiles it provably cannot hold, from the suits it failed to follow.
    pub forbid: [u32; 4],
}

impl Hash for Rec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.pack());
        for f in self.forbid {
            state.write_u32(f);
        }
    }
}

#[inline]
fn pack(played: u32, leader: u8, trick: &[u8], banked: [u8; 2]) -> u64 {
    let mut v = played as u64 | (leader as u64) << 28 | (trick.len() as u64) << 30;
    for (i, &t) in trick.iter().enumerate() {
        v |= (t as u64) << (32 + 5 * i);
    }
    v | (banked[0] as u64) << 47 | (banked[1] as u64) << 53
}

impl Rec {
    /// The record before the opening lead, `leader` to lead (`empty_record`).
    pub fn opening(leader: u8) -> Rec {
        Rec { played: 0, leader, n: 0, trick: [0; 3], banked: [0; 2], forbid: [0; 4] }
    }
    /// The seat to play next.
    #[inline]
    pub fn seat(&self) -> u8 {
        (self.leader + self.n) % 4
    }
    /// The tile that led the open trick, if one has.
    #[inline]
    pub fn led(&self) -> Option<u8> {
        if self.n > 0 {
            Some(self.trick[0])
        } else {
            None
        }
    }
    /// All 28 tiles are down.
    #[inline]
    pub fn finished(&self) -> bool {
        self.played == ALL_TILES
    }
    /// Tiles played so far.
    #[inline]
    pub fn plays(&self) -> u8 {
        self.played.count_ones() as u8
    }
    /// Tiles `seat` still holds, implied by the record alone.
    pub fn hand_size(&self, seat: u8) -> u8 {
        let completed = (self.plays() - self.n) / 4;
        let in_trick = if (seat + 4 - self.leader) % 4 < self.n { 1 } else { 0 };
        HAND_SIZE - completed - in_trick
    }
    /// The record less voids as one integer below 2^59: the tape key.
    #[inline]
    pub fn pack(&self) -> u64 {
        pack(self.played, self.leader, &self.trick[..self.n as usize], self.banked)
    }
    /// The record after the seat to play puts down `tile`: a seat that
    /// fails to follow is marked void in the led suit, and a fourth tile
    /// banks the trick for its winner, who leads next.
    pub fn advance(&self, tile: u8, rules: &Rules) -> Rec {
        let seat = self.seat() as usize;
        let mut forbid = self.forbid;
        if let Some(led) = self.led() {
            let shown = rules.followers(led);
            if (shown >> tile) & 1 == 0 {
                forbid[seat] |= shown;
            }
        }
        let played = self.played | 1 << tile;
        if self.n < 3 {
            let mut trick = self.trick;
            trick[self.n as usize] = tile;
            return Rec { played, leader: self.leader, n: self.n + 1, trick, banked: self.banked, forbid };
        }
        let t4 = [self.trick[0], self.trick[1], self.trick[2], tile];
        let winner = (self.leader + rules.winner_offset(&t4)) % 4;
        let mut banked = self.banked;
        banked[(winner % 2) as usize] += rules.trick_points(&t4);
        Rec { played, leader: winner, n: 0, trick: [0; 3], banked, forbid }
    }
}

// -- summation --------------------------------------------------------------------

/// Σ as CPython's `sum()` computes it for floats (Neumaier's compensated
/// summation, Python ≥ 3.12), so the referee and the core agree to the bit.
pub fn fsum(items: impl Iterator<Item = f64>) -> f64 {
    let mut s = 0.0f64;
    let mut c = 0.0f64;
    for x in items {
        let t = s + x;
        if s.abs() >= x.abs() {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    if c != 0.0 && c.is_finite() {
        s += c;
    }
    s
}

// -- cells ----------------------------------------------------------------------

/// A set of scenario indices (which worlds are alive in a cell).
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

/// Ascending tile ids of a mask.
#[inline]
fn tiles(mut mask: u32) -> impl Iterator<Item = u8> {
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

// -- the ladder -----------------------------------------------------------------

/// The measure the live rung draws its scenarios from (`Config.draw`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Draw {
    /// Uniform on the fiber.
    Uniform,
    /// The field's posterior β^F, by rejection within `Config::draw_budget` uniform proposals.
    Posterior,
}

/// How the posterior reads the other seats' plays when it is the net's set
/// rather than its move (`scenario.planner.Reading`): a play of one of n
/// legal tiles weighs ε/n + (1 − ε)·[tile in A]·w, A the legal tiles the net
/// scores within `margin` of its best, w = 1 (consistent) or 1/|A|
/// (`uniform`). ε = 0 is the sharp set; ε > 0 never empties the posterior.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Reading {
    /// The uniform likelihood (a pick uniform within the set), else the consistent one.
    pub uniform: bool,
    /// The set's width below the net's best legal score, in the net's integer score units.
    pub margin: i64,
    /// The softening ε in [0, 1]: the weight of a uniform legal pick.
    pub eps: f64,
}

impl Reading {
    /// The play's factor of the likelihood: `tile` among `n` legal tiles, A =
    /// `allowed` (`Reading.weight`, the same operations in the same order).
    fn weight(&self, tile: u8, allowed: u32, n: u32) -> f64 {
        let w = if (allowed >> tile) & 1 == 0 {
            0.0
        } else if self.uniform {
            1.0 / allowed.count_ones() as f64
        } else {
            1.0
        };
        self.eps / n as f64 + (1.0 - self.eps) * w
    }
}

/// The tie rule ≺ among a decision's ties (`Config.tie`, `Config.tie_band`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Tie {
    /// The lowest tile id among the exact ties.
    Lowest,
    /// Make, then margin: among the root actions whose q lies within `band`
    /// of the best (q ≥ best − band for the bidding side, q ≤ best + band for
    /// a setter; 0 is the exact tie), the best mean margin under the plan,
    /// then the lowest id.
    Margin { band: f64 },
}

/// How a decision's live scenarios were drawn, and whether a convention chose its tile.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Drawn {
    /// Uniform proposals the posterior (or the convention's reader) examined.
    pub proposals: u64,
    /// The posterior (or the reader) fell back to the uniform sample.
    pub fell_back: bool,
    /// The convention's sender gate held: the tile is the plan's best among the rule's.
    pub sent: bool,
}

/// A particular Walt (`scenario.planner.Config`): the decision is a pure function of this and the position.
pub struct Config {
    /// (n_worlds, horizon, floor) per rung; the live player is the last.
    pub rungs: Vec<(usize, Option<usize>, usize)>,
    /// The utility: the bidding side makes its contract (true) or the signed point margin.
    pub make: bool,
    /// Seeds every random stream of every invocation.
    pub seed: u64,
    /// Rung −1: the field net, or None for random legal play.
    pub field: Option<FieldNet>,
    /// ε of the stochastic field F_σ, in [0, 1]; 0 is the deterministic net.
    pub field_eps: f64,
    /// The live rung's scenarios: uniform, or the field's posterior.
    pub draw: Draw,
    /// Uniform proposals a rejection draw (the posterior's or the reader's) may examine.
    pub draw_budget: u64,
    /// The posterior's likelihood is the net's set, read this way; None is the field's F_σ.
    pub reading: Option<Reading>,
    /// The live seat's convention overlay; None is off. A reader needs the uniform draw.
    pub convention: Option<Convention>,
    /// The tie rule among a decision's exact ties; [`Tie::Margin`] needs `make`.
    pub tie: Tie,
    /// p in [0, 1]: each hidden seat's shown voids are forgotten with
    /// probability p when the worlds are drawn (#151); 0 is deployed Zeb.
    pub void_miss: f64,
    /// The top cohort in place of the single best move; None is off. Needs `make` and [`Tie::Lowest`].
    pub cohort: Option<Cohort>,
}

/// The top cohort (`Config.cohort`): the moves a decider holding n scenarios
/// cannot tell from its best, those within `z` standard errors of it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Cohort {
    /// Standard errors of the best move's make probability.
    pub z: f64,
    /// A decider's later moves are worth the cohort's mean, not its best.
    pub own: bool,
    /// A modeled mind plays a uniform member of its cohort, by the scenario's tape.
    pub field: bool,
}

impl Cohort {
    /// The cohort of actions valued `q` (make probabilities) over n scenarios,
    /// as a tile mask. The error is Laplace's, so it never vanishes at 0 or 1.
    fn of(&self, q: &[(u8, f64)], maximize: bool, n: usize) -> u32 {
        let tile = best(q, maximize);
        let top = q.iter().find(|&&(t, _)| t == tile).expect("the best is an action").1;
        let n = n as f64;
        let p = (top * n + 1.0) / (n + 2.0);
        let band = self.z * (p * (1.0 - p) / n).sqrt();
        q.iter()
            .filter(|&&(_, v)| if maximize { v >= top - band } else { v <= top + band })
            .fold(0, |mask, &(t, _)| mask | 1 << t)
    }
}

impl Config {
    fn level(&self) -> usize {
        self.rungs.len() - 1
    }
}

/// The seats' factors already computed at one decision, by (seat, hand now).
/// A hand is a subset of the unseen pool, so for a pool of at most
/// `Factors::DENSE` tiles it is packed to the pool's bits and indexes a table;
/// a fiber is read up to a million worlds at a time, three factors each, and
/// hashing them was a third of the reading. Larger pools keep the hash map.
struct Factors {
    bits: u32,
    /// The packed bits of each 7-tile slice of a hand.
    pack: [[u32; 128]; 4],
    /// `f64::to_bits` + 1, so 0 is unset and an untouched page costs nothing.
    dense: Vec<u64>,
    sparse: Map<(u8, u32), f64>,
}

impl Factors {
    const DENSE: u32 = 18;

    fn new(pool: u32) -> Factors {
        let bits = pool.count_ones();
        let mut pack = [[0u32; 128]; 4];
        let dense = if bits <= Self::DENSE {
            let mut place = 0;
            for t in (0..28).filter(|t| (pool >> t) & 1 == 1) {
                for (m, packed) in pack[t / 7].iter_mut().enumerate() {
                    *packed |= ((m as u32 >> (t % 7)) & 1) << place;
                }
                place += 1;
            }
            vec![0; 4 << bits]
        } else {
            Vec::new()
        };
        Factors { bits, pack, dense, sparse: Map::default() }
    }

    #[inline]
    fn slot(&self, seat: u8, hand: u32) -> usize {
        let packed = (0..4).fold(0, |x, i| x | self.pack[i][(hand >> (7 * i)) as usize & 127]);
        (seat as usize) << self.bits | packed as usize
    }

    #[inline]
    fn get(&self, seat: u8, hand: u32) -> Option<f64> {
        if self.dense.is_empty() {
            return self.sparse.get(&(seat, hand)).copied();
        }
        let x = self.dense[self.slot(seat, hand)];
        (x != 0).then(|| f64::from_bits(x - 1))
    }

    fn set(&mut self, seat: u8, hand: u32, p: f64) {
        if self.dense.is_empty() {
            self.sparse.insert((seat, hand), p);
        } else {
            let slot = self.slot(seat, hand);
            self.dense[slot] = p.to_bits() + 1;
        }
    }
}

/// One decision's shared state: the modeled-move cache and the node count.
struct Ctx<'a> {
    cfg: &'a Config,
    rules: &'a Rules,
    bid: i32,
    bt: usize,
    bidder: u8,
    pi: Map<(u8, u8, u32, Rec), u8>,
    cohorts: Map<(u8, u8, u32, Rec), u32>,
    sets: Map<(u8, u32, Rec), u32>,
    facs: Factors,
    nodes: u64,
    drawn: Drawn,
}

/// The seed of an invocation's worlds and tapes: its coordinate, never its
/// rung, so every rung samples alike and the ladder iterates one operator.
fn invocation_seed(cfg: &Config, viewer: u8, own: u32, rec: &Rec) -> u64 {
    mix(&[
        cfg.seed,
        viewer as u64,
        own as u64,
        rec.pack(),
        rec.forbid[0] as u64,
        rec.forbid[1] as u64,
        rec.forbid[2] as u64,
        rec.forbid[3] as u64,
    ])
}

/// The voids a fallible tracker remembers at an invocation (#151): each hidden
/// seat's whole `forbid` mask is forgotten when the top 53 bits of
/// `splitmix(mix(seed, VOID, seat))` fall below ⌈p·2^53⌉. With p = 0 every
/// void is kept. Only the worlds are drawn from what is remembered; the record
/// the plan advances through is the true one. The referee's `missed_voids`.
pub fn missed_voids(seed: u64, viewer: u8, forbid: [u32; 4], void_miss: f64) -> [u32; 4] {
    let coin = (void_miss * (1u64 << 53) as f64).ceil() as u64;
    if coin == 0 {
        return forbid;
    }
    let mut out = forbid;
    for (s, f) in out.iter_mut().enumerate() {
        if s != viewer as usize && splitmix(mix(&[seed, VOID, s as u64])) >> 11 < coin {
            *f = 0;
        }
    }
    out
}

/// The rung's scenarios, and whether they are the whole fiber, drawn from the
/// voids remembered (`forbid`).
fn worlds_for(cfg: &Config, k: usize, viewer: u8, own: u32, rec: &Rec, seed: u64, forbid: [u32; 4]) -> (Vec<[u32; 4]>, bool) {
    let mut rng = SplitMix::new(seed);
    let sizes = [rec.hand_size(0), rec.hand_size(1), rec.hand_size(2), rec.hand_size(3)];
    sample_worlds(viewer, own, rec.played, sizes, forbid, cfg.rungs[k].0, &mut rng)
}

/// The live rung's scenarios at a root — what `decide` plans over.
pub fn root_worlds(cfg: &Config, d: &Decision) -> Vec<[u32; 4]> {
    let (_, inv) = live(cfg, d, None);
    inv.worlds
}

/// How many scenarios the live rung holds at a root: the fiber's size, or n
/// when it is larger — under either draw.
pub fn root_count(cfg: &Config, d: &Decision) -> usize {
    let sizes = [d.rec.hand_size(0), d.rec.hand_size(1), d.rec.hand_size(2), d.rec.hand_size(3)];
    let seed = invocation_seed(cfg, d.viewer, d.own, &d.rec);
    let forbid = missed_voids(seed, d.viewer, d.rec.forbid, cfg.void_miss);
    let size = Fiber::new(d.viewer, d.own, d.rec.played, sizes, forbid).size() as usize;
    size.min(cfg.rungs[cfg.level()].0)
}

/// F_σ's explore probability ε̂ = ⌈ε·2^53⌉ / 2^53 (`Config.field_eps_exact`).
fn eps_exact(eps: f64) -> f64 {
    (eps * (1u64 << 53) as f64).ceil() * (1.0 / (1u64 << 53) as f64)
}

/// The other seats' plays the field must explain, from the viewer's chair:
/// (seat, the record before the play, the tile, the tiles that seat had
/// played before it), and every seat's tiles played so far.
struct Evidence {
    plays: Vec<(u8, Rec, u8, u32)>,
    played_by: [u32; 4],
}

impl Evidence {
    fn new(rules: &Rules, viewer: u8, plays: &[(u8, u8)]) -> Evidence {
        let mut out = Vec::new();
        let mut played_by = [0u32; 4];
        if let Some(&(first, _)) = plays.first() {
            let mut rec = Rec::opening(first);
            for &(seat, tile) in plays {
                if seat != viewer {
                    out.push((seat, rec, tile, played_by[seat as usize]));
                }
                played_by[seat as usize] |= 1 << tile;
                rec = rec.advance(tile, rules);
            }
        }
        Evidence { plays: out, played_by }
    }
}

/// L(world) = ∏ P_σ(observed tile | that seat's hand in the world, record)
/// over the other seats' discretionary plays (`Walt.field_likelihood`) —
/// returned early, as the partial product, once it is ≤ `u`: every factor is
/// at most 1, so the product can only fall, and `u < L` is decided.
fn likelihood(ctx: &mut Ctx, ev: &Evidence, world: &[u32; 4], eps: f64, u: f64) -> f64 {
    let mut p = 1.0f64;
    for &(seat, rec, tile, before) in &ev.plays {
        let hand = (world[seat as usize] | ev.played_by[seat as usize]) & !before;
        let n = ctx.rules.legal(hand, rec.led()).count_ones();
        if n > 1 {
            let hit = eps < 1.0 && ctx.modeled_move(None, seat, hand, &rec) == tile;
            p *= eps / n as f64 + (1.0 - eps) * if hit { 1.0 } else { 0.0 };
            if p <= u {
                return p;
            }
        }
    }
    p
}

/// L(world) = ∏ over the other seats' discretionary plays of
/// [`Reading::weight`], A the net's set for that seat's hand in the world at
/// that record (`Walt.reading_likelihood`): built seat by seat — the
/// likelihood factorizes by seat — each seat's factor the product of its
/// plays in play order, the factors multiplied in seat order; returned early
/// once it is 0 or ≤ `u` (every factor is at most 1, so L only falls). With
/// an [`Auction`], a read seat's factor is then multiplied by its table at
/// the slot of the hand the world says it was dealt.
fn read(
    ctx: &mut Ctx,
    ev: &Evidence,
    viewer: u8,
    world: &[u32; 4],
    reading: Reading,
    auction: Option<&Auction>,
    u: f64,
) -> f64 {
    let mut p = 1.0f64;
    for seat in (0..4u8).filter(|&s| s != viewer) {
        p *= ctx.factor(ev, seat, world[seat as usize], reading);
        if let Some(table) = auction.and_then(|a| a[seat as usize].as_ref()) {
            p *= table[ceiling_slot(world[seat as usize] | ev.played_by[seat as usize])];
        }
        if p == 0.0 || p <= u {
            return p;
        }
    }
    p
}

/// 1 if every gated decision of the viewer's partner obeyed the convention's
/// reading, replayed with the hand the world gives him, else 0
/// (`Walt.convention_likelihood`).
fn reading(ctx: &Ctx, conv: &Convention, ev: &Evidence, viewer: u8, world: &[u32; 4]) -> f64 {
    let partner = (viewer + 2) % 4;
    for &(seat, rec, tile, before) in &ev.plays {
        if seat == partner {
            let hand = (world[seat as usize] | ev.played_by[seat as usize]) & !before;
            if conv.reads(ctx.rules, seat, ctx.bidder, hand, &rec).is_some_and(|a| (a >> tile) & 1 == 0) {
                return 0.0;
            }
        }
    }
    1.0
}

/// The live rung's scenarios under uniform × a likelihood — the field's β^F,
/// the reading's, or the convention reader's filter — and their weights,
/// given the uniform ones (`Walt._drawn`): the fiber weighted by L normalized
/// when `exact`; else, when the fiber holds at most `cap` members, n draws
/// with replacement from the whole fiber weighted by L (enumerated, so exact
/// draws however sharp L is); else n draws by rejection, equally weighted (a
/// coin below L when `coined`, else L positive) — or the uniform, when L
/// vanishes on the whole fiber or the budget runs out. `like(ctx, world, u)`
/// may return early once it is ≤ u.
#[allow(clippy::too_many_arguments)]
fn drawn(
    ctx: &mut Ctx,
    viewer: u8,
    rec: &Rec,
    forbid: [u32; 4],
    uniform: Vec<[u32; 4]>,
    exact: bool,
    seed: u64,
    budget: u64,
    coined: bool,
    cap: i64,
    like: impl Fn(&mut Ctx, &[u32; 4], f64) -> f64,
) -> (Vec<[u32; 4]>, Vec<f64>) {
    let n = uniform.len();
    if exact {
        let like: Vec<f64> = uniform.iter().map(|w| like(ctx, w, -1.0)).collect();
        let total = fsum(like.iter().copied());
        if total > 0.0 {
            return (uniform, like.into_iter().map(|x| x / total).collect());
        }
        ctx.drawn.fell_back = true;
        return (uniform, vec![1.0; n]);
    }
    let sizes = [rec.hand_size(0), rec.hand_size(1), rec.hand_size(2), rec.hand_size(3)];
    let mut fiber = Fiber::new(viewer, uniform[0][viewer as usize], rec.played, sizes, forbid);
    if fiber.size() <= cap {
        let all = fiber.worlds();
        ctx.drawn.proposals = all.len() as u64;
        let mut acc = 0.0f64;
        let cum: Vec<f64> = all
            .iter()
            .map(|w| {
                acc += like(ctx, w, -1.0);
                acc
            })
            .collect();
        if acc > 0.0 {
            let mut rng = SplitMix::new(mix(&[seed, COIN]));
            let kept = (0..n)
                .map(|_| {
                    let u = rng.random() * acc;
                    let i = cum.partition_point(|&c| c <= u);
                    all[if i < all.len() { i } else { cum.partition_point(|&c| c < acc) }]
                })
                .collect();
            return (kept, vec![1.0; n]);
        }
        ctx.drawn.fell_back = true;
        return (uniform, vec![1.0; n]);
    }
    let mut rng = SplitMix::new(seed);
    let mut coins = coined.then(|| SplitMix::new(mix(&[seed, COIN])));
    let mut kept = Vec::with_capacity(n);
    while kept.len() < n && ctx.drawn.proposals < budget {
        let world = fiber.draw(&mut rng);
        ctx.drawn.proposals += 1;
        let u = coins.as_mut().map_or(0.0, |c| c.random());
        if u < like(ctx, &world, u) {
            kept.push(world);
        }
    }
    if kept.len() < n {
        ctx.drawn.fell_back = true;
        return (uniform, vec![1.0; n]);
    }
    (kept, vec![1.0; n])
}

/// One cell of the plan's line where the viewer moves (`scenario.planner.Step`).
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The plays since the root that reach the cell, as (seat, tile), the
    /// root action first; the other seats' tiles among them are the
    /// observations the plan branched on.
    pub plays: Vec<(u8, u8)>,
    /// The tile the plan plays here.
    pub tile: u8,
    /// The scenarios in the cell, ascending indices into the live sample.
    pub cell: Vec<usize>,
    /// Whether the floor handed the move down a rung instead of maximizing.
    pub floored: bool,
}

/// The line being recorded by one root action's trace: the path to the
/// current cell and the steps so far.
struct Liner {
    path: Vec<(u8, u8)>,
    steps: Vec<Step>,
}

/// What only the live rung sees: the public play history, any external
/// evidence over its scenarios, and the auction's evidence on the dealt hands.
type Live<'a> = (&'a [(u8, u8)], Option<&'a [f64]>, Option<&'a Auction>);

/// One planning problem: a viewer, a rung, a sample, and its memo.
struct Inv {
    k: usize,
    viewer: u8,
    root: Rec,
    maximize: bool,
    horizon: Option<usize>,
    floor: usize,
    root_plays: u8,
    worlds: Vec<[u32; 4]>,
    weights: Vec<f64>,
    tapes: Vec<u64>,
    memo: Map<(Rec, Bits), f64>,
}

impl Inv {
    /// `live` carries the public play history and any external evidence at the
    /// live rung only: modeled minds weigh their scenarios uniformly.
    fn new(ctx: &mut Ctx, k: usize, viewer: u8, own: u32, rec: &Rec, live: Option<Live>) -> Inv {
        let cfg = ctx.cfg;
        let seed = invocation_seed(cfg, viewer, own, rec);
        let forbid = missed_voids(seed, viewer, rec.forbid, cfg.void_miss);
        let (mut worlds, exact) = worlds_for(cfg, k, viewer, own, rec, seed, forbid);
        let weights = match live {
            Some((plays, external, auction)) => {
                let mut w = vec![1.0; worlds.len()];
                assert!(auction.is_none() || cfg.reading.is_some(), "the auction is read with a reading's draw");
                if let (Draw::Posterior, Some(reading)) = (cfg.draw, cfg.reading) {
                    let ev = Evidence::new(ctx.rules, viewer, plays);
                    let like =
                        |ctx: &mut Ctx, world: &[u32; 4], u: f64| read(ctx, &ev, viewer, world, reading, auction, u);
                    (worlds, w) =
                        drawn(ctx, viewer, rec, forbid, worlds, exact, seed, cfg.draw_budget, reading.uniform || reading.eps > 0.0, READ_ENUM, like);
                } else if cfg.draw == Draw::Posterior {
                    let eps = eps_exact(cfg.field_eps);
                    let ev = Evidence::new(ctx.rules, viewer, plays);
                    let like = |ctx: &mut Ctx, world: &[u32; 4], u: f64| likelihood(ctx, &ev, world, eps, u);
                    (worlds, w) = drawn(ctx, viewer, rec, forbid, worlds, exact, seed, cfg.draw_budget, eps > 0.0, 0, like);
                } else if let Some(conv) = cfg.convention.filter(|c| c.read) {
                    let ev = Evidence::new(ctx.rules, viewer, plays);
                    let like = |ctx: &mut Ctx, world: &[u32; 4], _: f64| reading(ctx, &conv, &ev, viewer, world);
                    (worlds, w) = drawn(ctx, viewer, rec, forbid, worlds, exact, seed, cfg.draw_budget, false, 0, like);
                }
                if let Some(x) = external {
                    assert_eq!(x.len(), w.len(), "external weights must match the live scenarios");
                    for (wi, xi) in w.iter_mut().zip(x) {
                        *wi *= xi;
                    }
                }
                w
            }
            None => vec![1.0; worlds.len()],
        };
        let tapes = (0..worlds.len()).map(|i| mix(&[seed, i as u64])).collect();
        Inv {
            k,
            viewer,
            root: *rec,
            maximize: (viewer as usize) % 2 == ctx.bt,
            horizon: cfg.rungs[k].1,
            floor: if exact { 1 } else { cfg.rungs[k].2 },
            root_plays: rec.plays(),
            worlds,
            weights,
            tapes,
            memo: Map::default(),
        }
    }

    /// The decision among root actions valued `q` (ascending by tile): the
    /// best, and among its ties (exact, or within the band) the tie rule's
    /// pick (`_Invocation.choose`).
    fn choose(&mut self, ctx: &mut Ctx, q: &[(u8, f64)]) -> u8 {
        let tile = best(q, self.maximize);
        let Tie::Margin { band } = ctx.cfg.tie else {
            return tile;
        };
        let top = q.iter().find(|&&(t, _)| t == tile).expect("the best is a root action").1;
        let near = |v: f64| if self.maximize { v >= top - band } else { v <= top + band };
        let tied: Vec<u8> = q.iter().filter(|&&(_, v)| near(v)).map(|&(t, _)| t).collect();
        if tied.len() < 2 {
            return tile;
        }
        let m: Vec<(u8, f64)> = tied.into_iter().map(|t| (t, self.mean_margin(ctx, t))).collect();
        best(&m, self.maximize)
    }

    /// M(t) = Σ_r w_r·m_r(t): the weighted bidder-team margin the scenarios
    /// reach when the root plays t and the plan continues, unnormalized.
    fn mean_margin(&mut self, ctx: &mut Ctx, t: u8) -> f64 {
        let mut leaf = vec![0.0; self.worlds.len()];
        let next = self.root.advance(t, ctx.rules);
        self.trace(ctx, next, Bits::everyone(self.worlds.len()), &mut leaf, None);
        fsum((0..self.worlds.len()).map(|r| self.weights[r] * leaf[r]))
    }

    /// Q(a) for each legal first action, ascending by tile: value per unit of mass.
    fn action_values(&mut self, ctx: &mut Ctx) -> Vec<(u8, f64)> {
        let own = self.worlds[0][self.viewer as usize] & !self.root.played;
        let everyone = Bits::everyone(self.worlds.len());
        let total = self.mass(&everyone);
        let root = self.root;
        tiles(ctx.rules.legal(own, root.led()))
            .map(|t| (t, self.value(ctx, root.advance(t, ctx.rules), everyone) / total))
            .collect()
    }

    fn value(&mut self, ctx: &mut Ctx, rec: Rec, alive: Bits) -> f64 {
        if let Some(&v) = self.memo.get(&(rec, alive)) {
            return v;
        }
        let v = self.compute(ctx, rec, alive);
        self.memo.insert((rec, alive), v);
        v
    }

    fn compute(&mut self, ctx: &mut Ctx, rec: Rec, alive: Bits) -> f64 {
        ctx.nodes += 1;
        if let Some(u) = self.settled(ctx, &rec) {
            return u * self.mass(&alive);
        }
        if self.at_frontier(&rec) {
            let ctx: &Ctx = ctx;
            return fsum(alive.iter().map(|r| self.weights[r] * self.playout(ctx, r, &rec, true)));
        }
        let seat = rec.seat();
        if seat == self.viewer {
            if self.floored(&alive) {
                let t = self.handed_down(ctx, &rec);
                return self.value(ctx, rec.advance(t, ctx.rules), alive);
            }
            let hand = self.worlds[0][seat as usize] & !rec.played;
            if let Some(c) = ctx.cfg.cohort.filter(|c| c.own) {
                let mass = self.mass(&alive);
                let q: Vec<(u8, f64)> = tiles(ctx.rules.legal(hand, rec.led()))
                    .map(|t| (t, self.value(ctx, rec.advance(t, ctx.rules), alive) / mass))
                    .collect();
                let members = c.of(&q, self.maximize, alive.count());
                let sum = fsum(q.iter().filter(|&&(t, _)| members >> t & 1 == 1).map(|&(_, v)| v));
                return mass * (sum / members.count_ones() as f64);
            }
            let mut best = if self.maximize { f64::NEG_INFINITY } else { f64::INFINITY };
            for t in tiles(ctx.rules.legal(hand, rec.led())) {
                let v = self.value(ctx, rec.advance(t, ctx.rules), alive);
                best = if self.maximize { best.max(v) } else { best.min(v) };
            }
            return best;
        }
        let values: Vec<f64> = self
            .partition(ctx, seat, &rec, &alive)
            .into_iter()
            .map(|(t, cell)| self.value(ctx, rec.advance(t, ctx.rules), cell))
            .collect();
        fsum(values.into_iter())
    }

    /// The utility every scenario shares once the hand is over — or, under
    /// `make`, once the contract is decided and the rest cannot change it.
    fn settled(&self, ctx: &Ctx, rec: &Rec) -> Option<f64> {
        let bt = ctx.bt;
        if ctx.cfg.make {
            if rec.banked[bt] as i32 >= ctx.bid {
                return Some(1.0);
            }
            if rec.banked[1 - bt] as i32 > HAND_TOTAL - ctx.bid {
                return Some(0.0);
            }
        }
        if rec.finished() {
            return Some(self.score(ctx, rec));
        }
        None
    }

    fn at_frontier(&self, rec: &Rec) -> bool {
        self.horizon.is_some_and(|h| (rec.plays() - self.root_plays) as usize >= h)
    }

    /// The field acts: the cell split by the tile the viewer sees, in
    /// first-seen order.
    fn partition(&self, ctx: &mut Ctx, seat: u8, rec: &Rec, alive: &Bits) -> Vec<(u8, Bits)> {
        let mut buckets: Vec<(u8, Bits)> = Vec::with_capacity(8);
        for r in alive.iter() {
            let hand = self.worlds[r][seat as usize] & !rec.played;
            let tile = self.field_move(ctx, seat, r, hand, rec);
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

    // -- the trace -------------------------------------------------------------

    /// Per legal root action (ascending), the leaf value each scenario reaches
    /// under the plan: a replay of the solved tree through the memo, one path
    /// per scenario (`_Invocation.outcomes`). With `line`, each root action's
    /// viewer cells are recorded on the way, as [`Step`]s.
    #[allow(clippy::type_complexity)]
    fn outcomes(&mut self, ctx: &mut Ctx, line: bool) -> (Vec<(u8, Vec<f64>)>, Option<Vec<(u8, Vec<Step>)>>) {
        let own = self.worlds[0][self.viewer as usize] & !self.root.played;
        let everyone = Bits::everyone(self.worlds.len());
        let root = self.root;
        let mut out = Vec::new();
        let mut lines = line.then(Vec::new);
        for t in tiles(ctx.rules.legal(own, root.led())) {
            let mut leaf = vec![0.0; self.worlds.len()];
            let mut liner = line.then(|| Liner { path: vec![(self.viewer, t)], steps: Vec::new() });
            self.trace(ctx, root.advance(t, ctx.rules), everyone, &mut leaf, liner.as_mut());
            out.push((t, leaf));
            if let (Some(lines), Some(liner)) = (lines.as_mut(), liner) {
                lines.push((t, liner.steps));
            }
        }
        (out, lines)
    }

    /// Leaves of the trace are bidder-team margins under every utility; where
    /// the plan stopped short of the hand's end, the tape plays it out.
    fn trace(&mut self, ctx: &mut Ctx, rec: Rec, alive: Bits, leaf: &mut [f64], mut line: Option<&mut Liner>) {
        if rec.finished() {
            for r in alive.iter() {
                leaf[r] = self.margin(ctx, &rec);
            }
            return;
        }
        if self.settled(ctx, &rec).is_some() || self.at_frontier(&rec) {
            for r in alive.iter() {
                leaf[r] = self.playout(ctx, r, &rec, false);
            }
            return;
        }
        let seat = rec.seat();
        if seat == self.viewer {
            let floored = self.floored(&alive);
            let t = if floored {
                self.handed_down(ctx, &rec)
            } else {
                let hand = self.worlds[0][seat as usize] & !rec.played;
                let q: Vec<(u8, f64)> = tiles(ctx.rules.legal(hand, rec.led()))
                    .map(|t| (t, self.value(ctx, rec.advance(t, ctx.rules), alive)))
                    .collect();
                best(&q, self.maximize)
            };
            if let Some(l) = line.as_deref_mut() {
                l.steps.push(Step { plays: l.path.clone(), tile: t, cell: alive.iter().collect(), floored });
                l.path.push((seat, t));
            }
            self.trace(ctx, rec.advance(t, ctx.rules), alive, leaf, line.as_deref_mut());
            if let Some(l) = line {
                l.path.pop();
            }
            return;
        }
        for (t, cell) in self.partition(ctx, seat, &rec, &alive) {
            if let Some(l) = line.as_deref_mut() {
                l.path.push((seat, t));
            }
            self.trace(ctx, rec.advance(t, ctx.rules), cell, leaf, line.as_deref_mut());
            if let Some(l) = line.as_deref_mut() {
                l.path.pop();
            }
        }
    }

    // -- the floor -------------------------------------------------------------

    /// Too few scenarios left in the cell for a max over them to be honest.
    fn floored(&self, alive: &Bits) -> bool {
        alive.count() < self.floor
    }

    /// The decider's move in a floored cell: the rung k−1 player's (the field
    /// net's at rung 0), holding the decider's remaining hand (the same in every scenario of the cell).
    fn handed_down(&self, ctx: &mut Ctx, rec: &Rec) -> u8 {
        let hand = self.worlds[0][self.viewer as usize] & !rec.played;
        ctx.modeled_move(self.k.checked_sub(1), self.viewer, hand, rec)
    }

    // -- the field -------------------------------------------------------------

    /// The modeled seat's tile in scenario r. At rung 0 the field is the
    /// dice, or F_σ: the dice when scenario r's coin at this record explores,
    /// else the net (ε = 0 never draws the coin).
    fn field_move(&self, ctx: &mut Ctx, seat: u8, r: usize, hand: u32, rec: &Rec) -> u8 {
        let cfg = ctx.cfg;
        if self.k == 0 && (cfg.field.is_none() || explores(cfg.field_eps, self.tapes[r], rec.pack())) {
            return dice(self.tapes[r], rec.pack(), ctx.rules.legal(hand, rec.led()));
        }
        if self.k > 0 && cfg.cohort.is_some_and(|c| c.field) {
            return dice(self.tapes[r], rec.pack(), ctx.modeled_cohort(self.k - 1, seat, hand, rec));
        }
        ctx.modeled_move(self.k.checked_sub(1), seat, hand, rec)
    }

    // -- leaves ------------------------------------------------------------------

    /// The frontier continuation: every seat (the viewer too) plays from the
    /// tape. With `settle` the utility returns as soon as it is decided;
    /// without it the hand is played out and the margin returned (the trace).
    fn playout(&self, ctx: &Ctx, r: usize, rec: &Rec, settle: bool) -> f64 {
        let world = self.worlds[r];
        let rules = ctx.rules;
        let tape = self.tapes[r];
        let bt = ctx.bt;
        let (make, bid) = (ctx.cfg.make && settle, ctx.bid);
        let mut played = rec.played;
        let mut leader = rec.leader;
        let mut n = rec.n as usize;
        let mut trick = [rec.trick[0], rec.trick[1], rec.trick[2], 0u8];
        let mut banked = rec.banked;
        while played != ALL_TILES {
            if make {
                if banked[bt] as i32 >= bid {
                    return 1.0;
                }
                if banked[1 - bt] as i32 > HAND_TOTAL - bid {
                    return 0.0;
                }
            }
            let seat = (leader as usize + n) % 4;
            let hand = world[seat] & !played;
            let legal = if n > 0 {
                let f = hand & rules.followers(trick[0]);
                if f != 0 {
                    f
                } else {
                    hand
                }
            } else {
                hand
            };
            let tile = if legal & (legal - 1) == 0 {
                legal.trailing_zeros() as u8
            } else {
                dice(tape, pack(played, leader, &trick[..n], banked), legal)
            };
            played |= 1 << tile;
            trick[n] = tile;
            n += 1;
            if n == 4 {
                leader = (leader + rules.winner_offset(&trick)) % 4;
                banked[(leader % 2) as usize] += rules.trick_points(&trick);
                n = 0;
                trick = [0; 4];
            }
        }
        if make {
            if banked[bt] as i32 >= bid {
                1.0
            } else {
                0.0
            }
        } else {
            banked[bt] as f64 - banked[1 - bt] as f64
        }
    }

    fn score(&self, ctx: &Ctx, rec: &Rec) -> f64 {
        if ctx.cfg.make {
            if rec.banked[ctx.bt] as i32 >= ctx.bid {
                1.0
            } else {
                0.0
            }
        } else {
            self.margin(ctx, rec)
        }
    }

    fn margin(&self, ctx: &Ctx, rec: &Rec) -> f64 {
        let bt = ctx.bt;
        rec.banked[bt] as f64 - rec.banked[1 - bt] as f64
    }

    fn mass(&self, alive: &Bits) -> f64 {
        fsum(alive.iter().map(|r| self.weights[r]))
    }
}

/// F_σ's coin for a scenario's tape at a record: the top 53 bits of one more
/// SplitMix step past the dice's draw, below ⌈ε·2^53⌉ (`_Invocation._explores`;
/// the scaling by a power of two is exact, so both engines hold one integer).
#[inline]
fn explores(eps: f64, tape: u64, key: u64) -> bool {
    eps > 0.0 && splitmix(splitmix(tape ^ key)) >> 11 < (eps * (1u64 << 53) as f64).ceil() as u64
}

/// Random legal play from a scenario's tape, keyed on the record.
#[inline]
fn dice(tape: u64, key: u64, legal: u32) -> u8 {
    if legal & (legal - 1) == 0 {
        return legal.trailing_zeros() as u8;
    }
    let n = legal.count_ones() as u64;
    let idx = (splitmix(tape ^ key) % n) as u32;
    tiles(legal).nth(idx as usize).expect("index within the legal tiles")
}

/// The best move; among equal-valued moves, the lowest tile id.
fn best(q: &[(u8, f64)], maximize: bool) -> u8 {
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

impl<'a> Ctx<'a> {
    /// What a rung-k player holding `own` at `seat` plays at this record;
    /// `None` is rung −1, the field net.
    fn modeled_move(&mut self, k: Option<usize>, seat: u8, own: u32, rec: &Rec) -> u8 {
        let key = (k.map_or(u8::MAX, |k| k as u8), seat, own, *rec);
        if let Some(&t) = self.pi.get(&key) {
            return t;
        }
        let legal = self.rules.legal(own, rec.led());
        let tile = if legal & (legal - 1) == 0 {
            legal.trailing_zeros() as u8
        } else if let Some(k) = k {
            let mut inv = Inv::new(self, k, seat, own, rec, None);
            let q = inv.action_values(self);
            inv.choose(self, &q)
        } else {
            let net = self.cfg.field.as_ref().expect("rung −1 is random play, not a mind");
            net.decide(self.rules, seat, own, rec, self.bid, self.bt)
        };
        self.pi.insert(key, tile);
        tile
    }

    /// The cohort a rung-k player holding `own` at `seat` cannot choose among, as a tile mask.
    fn modeled_cohort(&mut self, k: usize, seat: u8, own: u32, rec: &Rec) -> u32 {
        let legal = self.rules.legal(own, rec.led());
        if legal & (legal - 1) == 0 {
            return legal;
        }
        let key = (k as u8, seat, own, *rec);
        if let Some(&mask) = self.cohorts.get(&key) {
            return mask;
        }
        let mut inv = Inv::new(self, k, seat, own, rec, None);
        let q = inv.action_values(self);
        let cohort = self.cfg.cohort.expect("asked only when the field plays its cohort");
        let mask = cohort.of(&q, inv.maximize, inv.worlds.len());
        self.cohorts.insert(key, mask);
        mask
    }

    /// A seat's factor of the reading's likelihood, given the hand it holds
    /// now: the product of [`Reading::weight`] over its discretionary plays in
    /// play order (0 at the first play outside a sharp set). Cached by (seat,
    /// hand now): within one decision the record is fixed.
    fn factor(&mut self, ev: &Evidence, seat: u8, now: u32, reading: Reading) -> f64 {
        if let Some(p) = self.facs.get(seat, now) {
            return p;
        }
        let mut p = 1.0f64;
        for &(s, rec, tile, before) in &ev.plays {
            if s != seat {
                continue;
            }
            let hand = (now | ev.played_by[seat as usize]) & !before;
            let n = self.rules.legal(hand, rec.led()).count_ones();
            if n > 1 {
                let a = self.allowed(seat, hand, &rec, reading.margin);
                p *= reading.weight(tile, a, n);
                if p == 0.0 {
                    break;
                }
            }
        }
        self.facs.set(seat, now, p);
        p
    }

    /// The net's set for a seat holding `own` at a record ([`FieldNet::allowed`]), cached.
    fn allowed(&mut self, seat: u8, own: u32, rec: &Rec, margin: i64) -> u32 {
        let key = (seat, own, *rec);
        if let Some(&a) = self.sets.get(&key) {
            return a;
        }
        let net = self.cfg.field.as_ref().expect("a reading reads the field net");
        let a = net.allowed(self.rules, seat, own, rec, self.bid, self.bt, margin);
        self.sets.insert(key, a);
        a
    }
}

/// One decision to plan at the live rung: the seat to play, what it holds,
/// the public record and play history, and the contract.
#[derive(Clone, Copy)]
pub struct Decision<'a> {
    /// The declaration's rules.
    pub rules: &'a Rules,
    /// The seat to play: the record's next seat.
    pub viewer: u8,
    /// The viewer's remaining hand.
    pub own: u32,
    /// The public record.
    pub rec: Rec,
    /// The contract, in points (42 for a mark bid).
    pub bid: i32,
    /// The declaring seat.
    pub bidder: u8,
    /// Every play so far as (seat, tile), from the opening lead.
    pub plays: &'a [(u8, u8)],
    /// The auction's evidence on the dealt hands, read with a [`Reading`]; None is unread.
    pub auction: Option<&'a Auction>,
}

/// The live invocation at a decision and the context it plans in.
fn live<'a>(cfg: &'a Config, d: &'a Decision, external: Option<&'a [f64]>) -> (Ctx<'a>, Inv) {
    let mut ctx = Ctx {
        cfg,
        rules: d.rules,
        bid: d.bid,
        bt: (d.bidder % 2) as usize,
        bidder: d.bidder,
        pi: Map::default(),
        cohorts: Map::default(),
        sets: Map::default(),
        facs: Factors::new(ALL_TILES & !d.rec.played & !d.own),
        nodes: 0,
        drawn: Drawn::default(),
    };
    let inv = Inv::new(&mut ctx, cfg.level(), d.viewer, d.own, &d.rec, Some((d.plays, external, d.auction)));
    (ctx, inv)
}

/// One decision: (tile, action values ascending by tile, cells evaluated,
/// how the scenarios were drawn). `external` is evidence over the live
/// scenarios ([`root_worlds`]), multiplied into the posterior's weights.
pub fn decide(cfg: &Config, d: &Decision, external: Option<&[f64]>) -> (u8, Vec<(u8, f64)>, u64, Drawn) {
    let (mut ctx, mut inv) = live(cfg, d, external);
    let q = inv.action_values(&mut ctx);
    let tile = choice(&mut ctx, &mut inv, d, &q);
    (tile, q, ctx.nodes, ctx.drawn)
}

/// The plan's best tile — or, where the convention's sender gate holds, the
/// plan's best among the tiles the rule allows (`Walt._choice`).
fn choice(ctx: &mut Ctx, inv: &mut Inv, d: &Decision, q: &[(u8, f64)]) -> u8 {
    let allowed =
        ctx.cfg.convention.filter(|c| c.send).and_then(|c| c.sends(d.rules, d.viewer, d.bidder, d.own, &d.rec));
    match allowed {
        None => inv.choose(ctx, q),
        Some(a) => {
            ctx.drawn.sent = true;
            let within: Vec<(u8, f64)> = q.iter().copied().filter(|&(t, _)| (a >> t) & 1 == 1).collect();
            inv.choose(ctx, &within)
        }
    }
}

/// `decide`, opened up (`Walt.analyze`): the decision plus the live
/// scenarios, their weights, and each root action's per-scenario outcomes.
pub struct Analysis {
    /// The decision.
    pub tile: u8,
    /// Each legal tile's value, ascending by tile.
    pub q: Vec<(u8, f64)>,
    /// Cells evaluated.
    pub nodes: u64,
    /// The live scenarios, remaining hands by absolute seat, in sample order.
    pub worlds: Vec<[u32; 4]>,
    /// The belief over them, unnormalized.
    pub weights: Vec<f64>,
    /// Per legal tile, ascending: the bidder-team final margin each scenario reaches under the plan.
    pub outcomes: Vec<(u8, Vec<f64>)>,
    /// Per legal tile, ascending: the plan's line, when asked ([`analyze_line`]).
    pub line: Option<Vec<(u8, Vec<Step>)>>,
    /// How the scenarios were drawn.
    pub drawn: Drawn,
}

/// `decide`, opened up: see [`Analysis`].
pub fn analyze(cfg: &Config, d: &Decision, external: Option<&[f64]>) -> Analysis {
    analysis(cfg, d, external, false)
}

/// [`analyze`] with the plan's line: at each viewer cell of each root
/// action's plan, the tile played and the observations that reach it. Read
/// off the same replay, so everything else is [`analyze`]'s, bit for bit.
pub fn analyze_line(cfg: &Config, d: &Decision, external: Option<&[f64]>) -> Analysis {
    analysis(cfg, d, external, true)
}

fn analysis(cfg: &Config, d: &Decision, external: Option<&[f64]>, line: bool) -> Analysis {
    let (mut ctx, mut inv) = live(cfg, d, external);
    let q = inv.action_values(&mut ctx);
    let (outcomes, line) = inv.outcomes(&mut ctx, line);
    let tile = choice(&mut ctx, &mut inv, d, &q);
    Analysis {
        tile,
        q,
        nodes: ctx.nodes,
        worlds: std::mem::take(&mut inv.worlds),
        weights: std::mem::take(&mut inv.weights),
        outcomes,
        line,
        drawn: ctx.drawn,
    }
}

#[cfg(test)]
mod lean;
