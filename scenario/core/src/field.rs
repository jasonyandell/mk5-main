// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! The field net — `scenario/field.py`: a small integer policy that plays
//! rung −1, the modeled seats' bottom rung, in place of the dice.
//!
//! Integer arithmetic throughout, so the referee and the core agree by
//! construction: bit features, the first layer a sum of the active rows,
//! each hidden layer max(acc >> shift, 0), the move the highest-scoring
//! legal tile with ties to the lowest tile id.
//!
//! The weights arrive as one blob, `FieldNet.to_bytes()` in Python, all
//! integers little-endian:
//!
//! | bytes | field |
//! |---|---|
//! | 4 | magic `FNET` |
//! | 1 + len | the feature layout's name, length-prefixed ASCII: `field-v2` or `field-v3` ([`Layout`]) |
//! | 4 × u32 | h1, h2 (hidden widths), s1, s2 (hidden-layer shifts) |
//! | i16 × features·h1 | w1, a row of h1 per feature |
//! | i64 × h1 | b1 |
//! | i16 × h2·h1 | w2, a row of h1 per hidden unit |
//! | i64 × h2 | b2 |
//! | i16 × 28·h2 | w3, a row of h2 per canonical tile |
//! | i64 × 28 | b3 |
//!
//! Weights are int16 because the trainer quantizes them to the largest
//! power-of-two scale that fits int16 (`field_train.quantize`). Biases are
//! int64 because they live in accumulator units — a bias carries the scale
//! of a weight times an activation, plus the folded rounding — which no
//! narrower width bounds; int64 is the referee's own arithmetic, so the
//! format is exact by construction.

use std::fmt;

use crate::planner::Rec;
use crate::rules::{pips, tile, Rules};

const N: usize = 28;
const STEPS: usize = 21; // thermometer thresholds 2, 4, ..., 42 points
const BIDS: usize = 13; // the contract one-hot, 30..=42 points

const HAND: usize = 0;
const GONE: usize = HAND + N;
const TRICK: usize = GONE + N;
const VOID: usize = TRICK + 3 * N;
const COUNT: usize = VOID + 3 * N;
const SIDE: usize = COUNT + 2 * N;
const OPEN: usize = SIDE + 1;
const WINNING: usize = OPEN + 4;
const NEED: usize = WINNING + 3;
const SLACK: usize = NEED + STEPS;
const BID: usize = SLACK + STEPS;
const KIND: usize = BID + BIDS; // field-v3 only: the declaration's kind, one-hot
const KINDS: usize = 3; // a pip trump, doubles trump, no trump

/// The blob's first four bytes.
pub const MAGIC: &[u8; 4] = b"FNET";

/// A feature layout: which declarations a net plays and how it sees them.
/// `field-v2` is the shipped net's: the seven pip trumps, the trump pip
/// relabelled to 6 so one trump suit is learned. `field-v3` appends one
/// block, the declaration's kind, and plays doubles trump (7) and no trump
/// (9) as well, with the tiles unrelabelled; every v2 feature keeps its
/// index, so a v2 net is a v3 net with three zero rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    V2,
    V3,
}

impl Layout {
    /// The name a blob carries.
    pub const fn name(self) -> &'static str {
        match self {
            Layout::V2 => "field-v2",
            Layout::V3 => "field-v3",
        }
    }

    /// The layout a blob names, if this module computes it.
    pub fn parse(name: &[u8]) -> Option<Layout> {
        [Layout::V2, Layout::V3].into_iter().find(|l| l.name().as_bytes() == name)
    }

    /// The width of the feature row.
    pub const fn n_features(self) -> usize {
        match self {
            Layout::V2 => KIND,
            Layout::V3 => KIND + KINDS,
        }
    }

    /// Tile id → canonical tile id under `decl`, or None where this layout
    /// does not play: under a pip trump the trump pip becomes 6 and the
    /// others keep their order (`field.py`'s `_canon`); under doubles trump
    /// and no trump (v3 only) the tiles stay as they are, and the kind bit
    /// says which game it is. Doubles-suit (8) is no game's declaration.
    pub fn canon(self, decl: u8) -> Option<[u8; N]> {
        match (self, decl) {
            (_, 0..=6) => {
                let pip = |q: u8| match q.cmp(&decl) {
                    std::cmp::Ordering::Less => q,
                    std::cmp::Ordering::Equal => 6,
                    std::cmp::Ordering::Greater => q - 1,
                };
                Some(std::array::from_fn(|t| {
                    let (high, low) = pips(t as u8);
                    let (a, b) = (pip(high), pip(low));
                    tile(a.max(b), a.min(b))
                }))
            }
            (Layout::V3, 7 | 9) => Some(std::array::from_fn(|t| t as u8)),
            _ => None,
        }
    }

    /// The kind bit of a declaration this layout plays: 0 a pip trump, 1 doubles trump, 2 no trump.
    fn kind(decl: u8) -> usize {
        match decl {
            0..=6 => 0,
            7 => 1,
            _ => 2,
        }
    }
}

/// Why a blob is not a field net.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobError(&'static str);

impl fmt::Display for BlobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for BlobError {}

/// A cursor over the blob that refuses to read past its end.
struct Blob<'a>(&'a [u8]);

impl<'a> Blob<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], BlobError> {
        if self.0.len() < n {
            return Err(BlobError("field net blob is truncated"));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, BlobError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("four bytes")))
    }

    fn i16s(&mut self, n: usize) -> Result<Vec<i64>, BlobError> {
        let bytes = self.take(n.checked_mul(2).ok_or(BlobError("field net shape overflows"))?)?;
        Ok(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as i64).collect())
    }

    fn i64s(&mut self, n: usize) -> Result<Vec<i64>, BlobError> {
        let bytes = self.take(n.checked_mul(8).ok_or(BlobError("field net shape overflows"))?)?;
        Ok(bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().expect("eight bytes"))).collect())
    }
}

#[inline]
fn tiles(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            None
        } else {
            let t = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(t)
        }
    })
}

/// An integer MLP, features → 28 canonical tile scores; built only by
/// [`FieldNet::from_bytes`], so its shapes always fit.
#[derive(Clone)]
pub struct FieldNet {
    layout: Layout,
    h1: usize,
    h2: usize,
    w1: Vec<i64>, // [features][h1]
    b1: Vec<i64>,
    w2: Vec<i64>, // [h2][h1]
    b2: Vec<i64>,
    w3: Vec<i64>, // [28][h2]
    b3: Vec<i64>,
    s1: u32,
    s2: u32,
    narrow: Option<Narrow>,
}

/// The same net in narrow integers, several times the speed. It exists only when no decision
/// can carry a sum out of its width, bounded over every row [`FieldNet::features`] can make
/// ([`Narrow::of`]), so it gives the wide net's scores exactly.
#[derive(Clone)]
struct Narrow {
    w1: Vec<i16>,
    b1: Vec<i32>,
    /// [h1][h2], turned from the blob's order: only the live units of the first layer (about a
    /// quarter of them) are read.
    w2: Vec<i16>,
    b2: Vec<i32>,
    w3: Vec<i32>,
}

/// The blocks of the feature row as (start, end, most active at once). Tiles gone, voids and
/// thermometers may all be on.
const BLOCKS: [(usize, usize, usize); 12] = [
    (HAND, GONE, HELD),
    (GONE, TRICK, N),
    (TRICK, TRICK + N, 1),
    (TRICK + N, TRICK + 2 * N, 1),
    (TRICK + 2 * N, VOID, 1),
    (VOID, COUNT, 3 * N),
    (COUNT, SIDE, 2 * N),
    (SIDE, OPEN, 1),
    (OPEN, WINNING, 1),
    (WINNING, NEED, 1),
    (NEED, BID, 2 * STEPS),
    (BID, KIND, 1),
];

/// The most tiles a hand holds.
const HELD: usize = 7;

impl Narrow {
    /// The narrow net, or None when some sum might not fit. Each bound also covers the sum of
    /// any of the terms, with the bias or without: it takes only terms of one sign.
    fn of(net: &FieldNet) -> Option<Narrow> {
        let narrow16 = |v: &[i64]| v.iter().map(|&x| i16::try_from(x).ok()).collect::<Option<Vec<i16>>>();
        let narrow32 = |v: &[i64]| v.iter().map(|&x| i32::try_from(x).ok()).collect::<Option<Vec<i32>>>();
        // The furthest unit `j` of the first layer goes in the direction of `sign`.
        let first = |j: usize, sign: i64| {
            let mut total = net.b1[j].checked_mul(sign)?.max(0);
            let kinds = (KIND, net.layout.n_features(), 1);
            for (from, to, most) in BLOCKS.into_iter().chain([kinds]) {
                let mut terms: Vec<i64> = (from..to).map(|i| (net.w1[i * net.h1 + j] * sign).max(0)).collect();
                terms.sort_unstable_by_key(|t| std::cmp::Reverse(*t));
                total = total.checked_add(terms.iter().take(most).sum())?;
            }
            Some(total)
        };
        let mut h1 = Vec::with_capacity(net.h1);
        for j in 0..net.h1 {
            let top = first(j, 1)?;
            i32::try_from(first(j, -1)?).ok()?;
            h1.push(i64::from(i16::try_from((i64::from(i32::try_from(top).ok()?) >> net.s1).max(0)).ok()?));
        }
        // The furthest a row goes, over inputs from zero to `most`, in the direction of `sign`.
        let row = |w: &[i64], most: &[i64], b: i64, sign: i64| {
            w.iter().zip(most).try_fold(b.checked_mul(sign)?.max(0), |total, (w, m)| {
                total.checked_add((w * sign).max(0).checked_mul(*m)?)
            })
        };
        let mut h2 = Vec::with_capacity(net.h2);
        for j in 0..net.h2 {
            let w = &net.w2[j * net.h1..(j + 1) * net.h1];
            i32::try_from(row(w, &h1, net.b2[j], -1)?).ok()?;
            h2.push((i64::from(i32::try_from(row(w, &h1, net.b2[j], 1)?).ok()?) >> net.s2).max(0));
        }
        // The scores are summed in 64 bits.
        for t in 0..N {
            let w = &net.w3[t * net.h2..(t + 1) * net.h2];
            row(w, &h2, net.b3[t], 1)?;
            row(w, &h2, net.b3[t], -1)?;
        }
        Some(Narrow {
            w1: narrow16(&net.w1)?,
            b1: narrow32(&net.b1)?,
            w2: narrow16(&(0..net.h1 * net.h2).map(|i| net.w2[i % net.h2 * net.h1 + i / net.h2]).collect::<Vec<_>>())?,
            b2: narrow32(&net.b2)?,
            w3: narrow32(&net.w3)?,
        })
    }

    /// Adds the active rows to the first layer's sums.
    #[inline]
    fn first(&self, sums: &mut [i32], active: impl IntoIterator<Item = usize>) {
        let h1 = sums.len();
        for i in active {
            for (a, w) in sums.iter_mut().zip(&self.w1[i * h1..(i + 1) * h1]) {
                *a += i32::from(*w);
            }
        }
    }

    /// The second layer into `h2`, from the first layer's sums.
    #[inline]
    fn second(&self, net: &FieldNet, first: &[i32], h2: &mut [i32]) {
        h2.copy_from_slice(&self.b2);
        let n = net.h2;
        // Live units come four at a time, so their columns are added in one pass. The unit is
        // written whether or not it lives, and kept by moving on: no branch to guess.
        let (mut live, mut count) = ([(0usize, 0i16); 4], 0);
        for (i, a) in first.iter().enumerate() {
            let h = (a >> net.s1.min(31)).max(0) as i16;
            live[count] = (i, h);
            count += usize::from(h > 0);
            if count == 4 {
                count = 0;
                let [a, b, c, d] = live.map(|(i, h)| (&self.w2[i * n..(i + 1) * n], i32::from(h)));
                for ((((acc, x), y), z), w) in h2.iter_mut().zip(a.0).zip(b.0).zip(c.0).zip(d.0) {
                    *acc += i32::from(*x) * a.1 + i32::from(*y) * b.1 + i32::from(*z) * c.1 + i32::from(*w) * d.1;
                }
            }
        }
        for &(i, h) in &live[..count] {
            for (acc, w) in h2.iter_mut().zip(&self.w2[i * n..(i + 1) * n]) {
                *acc += i32::from(*w) * i32::from(h);
            }
        }
        h2.iter_mut().for_each(|h| *h = (*h >> net.s2.min(31)).max(0));
    }

    #[inline]
    fn score(&self, net: &FieldNet, t: usize, h2: &[i32]) -> i64 {
        let row = &self.w3[t * net.h2..(t + 1) * net.h2];
        net.b3[t] + row.iter().zip(h2).map(|(w, h)| i64::from(*w) * i64::from(*h)).sum::<i64>()
    }
}

impl FieldNet {
    /// Parse a blob in the format above, checking the magic, the layout,
    /// the shapes and that nothing trails.
    pub fn from_bytes(bytes: &[u8]) -> Result<FieldNet, BlobError> {
        let mut b = Blob(bytes);
        if b.take(MAGIC.len())? != MAGIC {
            return Err(BlobError("not a field net blob (bad magic)"));
        }
        let len = b.take(1)?[0] as usize;
        let layout = Layout::parse(b.take(len)?).ok_or(BlobError("field net blob names a layout this core does not compute"))?;
        let (h1, h2, s1, s2) = (b.u32()? as usize, b.u32()? as usize, b.u32()?, b.u32()?);
        if h1 == 0 || h2 == 0 {
            return Err(BlobError("field net hidden widths must be positive"));
        }
        if s1 >= 63 || s2 >= 63 {
            return Err(BlobError("field net shifts must be below 63"));
        }
        let overflow = BlobError("field net shape overflows");
        let w1 = b.i16s(layout.n_features().checked_mul(h1).ok_or(overflow.clone())?)?;
        let b1 = b.i64s(h1)?;
        let w2 = b.i16s(h2.checked_mul(h1).ok_or(overflow.clone())?)?;
        let b2 = b.i64s(h2)?;
        let w3 = b.i16s(N.checked_mul(h2).ok_or(overflow)?)?;
        let b3 = b.i64s(N)?;
        if !b.0.is_empty() {
            return Err(BlobError("field net blob has trailing bytes"));
        }
        let mut net = FieldNet { layout, h1, h2, w1, b1, w2, b2, w3, b3, s1, s2, narrow: None };
        net.narrow = Narrow::of(&net);
        Ok(net)
    }

    /// The feature layout the net was trained on.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Whether the net plays declaration `decl`: the pip trumps (0..=6) under
    /// every layout, doubles trump and no trump under `field-v3`.
    pub fn plays(&self, decl: u8) -> bool {
        self.layout.canon(decl).is_some()
    }

    /// The active feature indices of a modeled seat's decision (`field.features`).
    pub fn features(&self, rules: &Rules, seat: u8, own: u32, rec: &Rec, bid: i32, bt: usize) -> Vec<usize> {
        let canon = self.layout.canon(rules.decl).expect("the field net does not play this declaration");
        let mut on = Vec::with_capacity(64);
        on.extend(tiles(own).map(|t| HAND + canon[t] as usize));
        on.extend(tiles(rec.played).map(|t| GONE + canon[t] as usize));
        let n = rec.n as usize;
        for i in 0..n {
            on.push(TRICK + ((i + 4 - n) % 4 - 1) * N + canon[rec.trick[i] as usize] as usize);
        }
        for rel in 1..4usize {
            let f = rec.forbid[(seat as usize + rel) % 4];
            on.extend(tiles(f).map(|t| VOID + (rel - 1) * N + canon[t] as usize));
        }
        for (&c, &k) in canon.iter().zip(&rules.count) {
            match k {
                10 => on.push(COUNT + c as usize),
                5 => on.push(COUNT + N + c as usize),
                _ => {}
            }
        }
        if seat as usize % 2 == bt {
            on.push(SIDE);
        }
        on.push(OPEN + n);
        if n > 0 {
            let ranks = &rules.rank[rules.led_suit[rec.trick[0] as usize] as usize];
            let mut best = 0;
            for i in 1..n {
                if ranks[rec.trick[i] as usize] > ranks[rec.trick[best] as usize] {
                    best = i;
                }
            }
            on.push(WINNING + (best + 4 - n) % 4 - 1);
        }
        let need = bid - rec.banked[bt] as i32;
        let slack = (43 - bid) - rec.banked[1 - bt] as i32;
        for i in 0..STEPS {
            if need >= 2 * (i as i32 + 1) {
                on.push(NEED + i);
            }
        }
        for i in 0..STEPS {
            if slack >= 2 * (i as i32 + 1) {
                on.push(SLACK + i);
            }
        }
        on.push(BID + (bid.clamp(30, 42) - 30) as usize);
        if self.layout == Layout::V3 {
            on.push(KIND + Layout::kind(rules.decl));
        }
        on
    }

    /// The first layer's sums over the active rows, before the shift.
    fn first(&self, mut sums: Vec<i64>, active: impl IntoIterator<Item = usize>) -> Vec<i64> {
        for i in active {
            for (a, w) in sums.iter_mut().zip(&self.w1[i * self.h1..(i + 1) * self.h1]) {
                *a += w;
            }
        }
        sums
    }

    /// The second layer, from the first layer's sums.
    fn second(&self, first: &[i64]) -> Vec<i64> {
        let h1: Vec<i64> = first.iter().map(|a| (a >> self.s1).max(0)).collect();
        (0..self.h2)
            .map(|j| {
                let row = &self.w2[j * self.h1..(j + 1) * self.h1];
                let acc = self.b2[j] + row.iter().zip(&h1).map(|(w, h)| w * h).sum::<i64>();
                (acc >> self.s2).max(0)
            })
            .collect()
    }

    /// One canonical tile's score, from the second layer.
    #[inline]
    fn score(&self, t: usize, h2: &[i64]) -> i64 {
        self.b3[t] + self.w3[t * self.h2..(t + 1) * self.h2].iter().zip(h2).map(|(w, h)| w * h).sum::<i64>()
    }

    /// [28] scores over canonical tiles.
    pub fn scores(&self, active: &[usize]) -> Vec<i64> {
        let h2 = self.second(&self.first(self.b1.clone(), active.iter().copied()));
        (0..N).map(|t| self.score(t, &h2)).collect()
    }

    /// The highest-scoring legal tile; ties to the lowest tile id.
    pub fn decide(&self, rules: &Rules, seat: u8, own: u32, rec: &Rec, bid: i32, bt: usize) -> u8 {
        let mut out = Vec::with_capacity(1);
        self.decide_each(rules, seat, &[own], rec, bid, bt, &mut out);
        out[0]
    }

    /// [`FieldNet::decide`] for each of `hands` the seat may hold at one record, pushed onto
    /// `out`. What the table shows is summed once.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_each(&self, rules: &Rules, seat: u8, hands: &[u32], rec: &Rec, bid: i32, bt: usize, out: &mut Vec<u8>) {
        self.legal_scores(rules, seat, hands, rec, bid, bt, |scores| {
            // The first of the best: ties to the lowest tile id.
            let best = scores.iter().copied().reduce(|best, s| if s.1 > best.1 { s } else { best });
            out.push(best.expect("a legal play exists").0);
        });
    }

    /// Gives `each` the legal tiles of each of `hands` with their scores, tiles ascending.
    #[allow(clippy::too_many_arguments)]
    fn legal_scores(
        &self,
        rules: &Rules,
        seat: u8,
        hands: &[u32],
        rec: &Rec,
        bid: i32,
        bt: usize,
        mut each: impl FnMut(&[(u8, i64)]),
    ) {
        let canon = self.layout.canon(rules.decl).expect("the field net does not play this declaration");
        let table = self.features(rules, seat, 0, rec, bid, bt);
        let held = |own: u32| tiles(own).map(|t| HAND + canon[t] as usize);
        let legal = |own: u32| tiles(rules.legal(own, rec.led()));
        let mut scores = Vec::with_capacity(HELD);
        if let Some(net) = &self.narrow {
            let mut sums = net.b1.clone();
            net.first(&mut sums, table);
            let (mut first, mut h2) = (sums.clone(), vec![0; self.h2]);
            for &own in hands {
                assert!(own.count_ones() as usize <= HELD, "a hand holds at most seven tiles");
                first.copy_from_slice(&sums);
                net.first(&mut first, held(own));
                net.second(self, &first, &mut h2);
                scores.clear();
                scores.extend(legal(own).map(|t| (t as u8, net.score(self, canon[t] as usize, &h2))));
                each(&scores);
            }
        } else {
            let sums = self.first(self.b1.clone(), table);
            for &own in hands {
                let h2 = self.second(&self.first(sums.clone(), held(own)));
                scores.clear();
                scores.extend(legal(own).map(|t| (t as u8, self.score(canon[t] as usize, &h2))));
                each(&scores);
            }
        }
    }

    /// The legal tiles scoring within `margin` of the best legal score, as a
    /// mask: the set a reading holds the seat to (`FieldNet.allowed`). Margin 0
    /// is the best score and its ties; a margin wider than every gap is every
    /// legal tile.
    #[allow(clippy::too_many_arguments)]
    pub fn allowed(&self, rules: &Rules, seat: u8, own: u32, rec: &Rec, bid: i32, bt: usize, margin: i64) -> u32 {
        let mut set = 0;
        self.legal_scores(rules, seat, &[own], rec, bid, bt, |scores| set = within(scores, margin));
        set
    }
}

/// The tiles scoring within `margin` of the best, as a mask.
fn within(scores: &[(u8, i64)], margin: i64) -> u32 {
    let best = scores.iter().map(|s| s.1).max().expect("a legal play exists");
    scores.iter().filter(|s| s.1 >= best.saturating_sub(margin)).fold(0, |a, s| a | 1 << s.0)
}

/// A [`FieldNet`] under one contract, its first layer summed ahead: rows for seven tiles at a
/// time in place of one row a tile. It plays what [`FieldNet::decide_each`] plays, for a caller
/// that asks millions of times about one contract; and allows what [`FieldNet::allowed`] allows. It holds about two megabytes.
pub struct FieldAt {
    net: FieldNet,
    rules: Rules,
    canon: [u8; N],
    bid: i32,
    bidders: usize,
    /// By side of the seat asked: the bias and every row that no play changes.
    base: [Vec<i32>; 2],
    /// By which block (hand, gone, void by relative seat), which seven tiles, and which of them.
    sevens: Vec<i32>,
    /// By points still needed, then by slack: the thermometers' rows below it.
    need: Vec<i32>,
    slack: Vec<i32>,
}

const SEVEN: usize = 1 << 7;

/// How far a thermometer whose steps are two points apart has risen.
fn risen(points: i32) -> usize {
    (points / 2).clamp(0, STEPS as i32) as usize
}

impl FieldAt {
    /// None when the net does not play the declaration, or its sums might not fit narrow integers.
    pub fn new(net: FieldNet, rules: Rules, bid: i32, bidders: usize) -> Option<FieldAt> {
        let canon = net.layout.canon(rules.decl)?;
        let narrow = net.narrow.as_ref()?;
        let sum = |rows: &[usize]| {
            let mut sums = vec![0; net.h1];
            narrow.first(&mut sums, rows.iter().copied());
            sums
        };
        let base = std::array::from_fn(|side| {
            let mut rows = vec![BID + (bid.clamp(30, 42) - 30) as usize];
            for (&c, &k) in canon.iter().zip(&rules.count) {
                match k {
                    10 => rows.push(COUNT + c as usize),
                    5 => rows.push(COUNT + N + c as usize),
                    _ => {}
                }
            }
            if side == bidders {
                rows.push(SIDE);
            }
            if net.layout == Layout::V3 {
                rows.push(KIND + Layout::kind(rules.decl));
            }
            let mut sums = narrow.b1.clone();
            narrow.first(&mut sums, rows);
            sums
        });
        let mut sevens = Vec::with_capacity(5 * 4 * SEVEN * net.h1);
        for block in [HAND, GONE, VOID, VOID + N, VOID + 2 * N] {
            for seven in 0..4 {
                for some in 0..SEVEN as u32 {
                    let rows: Vec<usize> = tiles(some).map(|t| block + canon[7 * seven + t] as usize).collect();
                    sevens.extend(sum(&rows));
                }
            }
        }
        let steps = |block: usize| (0..=STEPS).flat_map(|n| sum(&(block..block + n).collect::<Vec<_>>())).collect();
        let (need, slack) = (steps(NEED), steps(SLACK));
        Some(FieldAt { net, rules, canon, bid, bidders, base, sevens, need, slack })
    }

    /// Adds the rows of block `block` for the tiles of `mask`.
    #[inline]
    fn add(&self, sums: &mut [i32], block: usize, mask: u32) {
        for seven in 0..4 {
            let some = (mask >> (7 * seven)) as usize % SEVEN;
            if some != 0 {
                add(sums, &self.sevens, (block * 4 + seven) * SEVEN + some);
            }
        }
    }

    /// [`FieldNet::decide_each`] under this contract.
    pub fn decide_each(&self, seat: u8, hands: &[u32], rec: &Rec, out: &mut Vec<u8>) {
        self.legal_scores(seat, hands, rec, |scores| {
            // The first of the best: ties to the lowest tile id.
            let best = scores.iter().copied().reduce(|best, s| if s.1 > best.1 { s } else { best });
            out.push(best.expect("a legal play exists").0);
        });
    }

    /// [`FieldNet::allowed`] under this contract, for each of `hands`.
    pub fn allowed_each(&self, seat: u8, hands: &[u32], rec: &Rec, margin: i64, out: &mut Vec<u32>) {
        self.legal_scores(seat, hands, rec, |scores| out.push(within(scores, margin)));
    }

    /// Gives `each` the legal tiles of each of `hands` with their scores, tiles ascending.
    #[inline]
    fn legal_scores(&self, seat: u8, hands: &[u32], rec: &Rec, mut each: impl FnMut(&[(u8, i64)])) {
        let narrow = self.net.narrow.as_ref().expect("built only on a narrow net");
        let (seat, n) = (seat as usize, rec.n as usize);
        let mut table = self.base[seat % 2].clone();
        self.add(&mut table, 1, rec.played);
        for rel in 1..4 {
            self.add(&mut table, 1 + rel, rec.forbid[(seat + rel) % 4]);
        }
        add(&mut table, &self.need, risen(self.bid - rec.banked[self.bidders] as i32));
        add(&mut table, &self.slack, risen(43 - self.bid - rec.banked[1 - self.bidders] as i32));
        let trick = (0..n).map(|i| TRICK + ((i + 4 - n) % 4 - 1) * N + self.canon[rec.trick[i] as usize] as usize);
        narrow.first(&mut table, trick.chain([OPEN + n]));
        if n > 0 {
            let ranks = &self.rules.rank[self.rules.led_suit[rec.trick[0] as usize] as usize];
            let rank = |i: usize| ranks[rec.trick[i] as usize];
            let best = (1..n).fold(0, |best, i| if rank(i) > rank(best) { i } else { best });
            narrow.first(&mut table, [WINNING + (best + 4 - n) % 4 - 1]);
        }
        let (mut first, mut h2) = (table.clone(), vec![0; self.net.h2]);
        let mut scores = Vec::with_capacity(HELD);
        for &own in hands {
            assert!(own.count_ones() as usize <= HELD, "a hand holds at most seven tiles");
            first.copy_from_slice(&table);
            self.add(&mut first, 0, own);
            narrow.second(&self.net, &first, &mut h2);
            let legal = tiles(self.rules.legal(own, rec.led()));
            scores.clear();
            scores.extend(legal.map(|t| (t as u8, narrow.score(&self.net, self.canon[t] as usize, &h2))));
            each(&scores);
        }
    }
}

/// Adds row `i` of `rows` to `sums`.
#[inline]
fn add(sums: &mut [i32], rows: &[i32], i: usize) {
    let n = sums.len();
    sums.iter_mut().zip(&rows[i * n..(i + 1) * n]).for_each(|(a, w)| *a += w);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::N_DECLS;

    /// A blob of the given layout and widths: weights 1, biases 0, shifts 0.
    fn blob(layout: Layout, h1: u32, h2: u32) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.push(layout.name().len() as u8);
        out.extend(layout.name().as_bytes());
        for v in [h1, h2, 0, 0] {
            out.extend(v.to_le_bytes());
        }
        let (h1, h2) = (h1 as usize, h2 as usize);
        for (weights, biases) in [(layout.n_features() * h1, h1), (h2 * h1, h2), (N * h2, N)] {
            out.extend(std::iter::repeat_n(1i16.to_le_bytes(), weights).flatten());
            out.extend(std::iter::repeat_n(0i64.to_le_bytes(), biases).flatten());
        }
        out
    }

    #[test]
    fn a_blob_parses_and_scores() {
        let net = FieldNet::from_bytes(&blob(Layout::V2, 3, 2)).unwrap();
        // Two active features: each first-layer unit is 2, each second 3·2, each score 2·6.
        assert_eq!(net.scores(&[0, 1]), vec![12; N]);
        assert_eq!(net.layout(), Layout::V2);
        assert!((0..=6).all(|d| net.plays(d)) && !(7..=10).any(|d| net.plays(d)));
        let v3 = FieldNet::from_bytes(&blob(Layout::V3, 3, 2)).unwrap();
        assert_eq!(v3.layout(), Layout::V3);
        assert!((0..=6).all(|d| v3.plays(d)) && v3.plays(7) && v3.plays(9) && !v3.plays(8) && !v3.plays(10));
        // A v2 blob is three rows short of a v3 net, and the other way round.
        let mut short = blob(Layout::V3, 3, 2);
        let name_at = MAGIC.len() + 1;
        short[name_at + 7] = b'2';
        assert_eq!(FieldNet::from_bytes(&short).err().map(|e| e.to_string()).as_deref(), Some("field net blob has trailing bytes"));
    }

    #[test]
    fn a_bad_blob_is_refused() {
        let good = blob(Layout::V2, 3, 2);
        let refused = |b: &[u8]| FieldNet::from_bytes(b).err().map(|e| e.to_string());
        let mut magic = good.clone();
        magic[0] = b'X';
        assert_eq!(refused(&magic).as_deref(), Some("not a field net blob (bad magic)"));
        let mut layout = good.clone();
        layout[MAGIC.len() + Layout::V2.name().len()] = b'1';
        assert_eq!(refused(&layout).as_deref(), Some("field net blob names a layout this core does not compute"));
        assert_eq!(refused(&good[..good.len() - 1]).as_deref(), Some("field net blob is truncated"));
        let mut trailing = good.clone();
        trailing.push(0);
        assert_eq!(refused(&trailing).as_deref(), Some("field net blob has trailing bytes"));
        assert_eq!(refused(&blob(Layout::V2, 0, 2)).as_deref(), Some("field net hidden widths must be positive"));
        assert_eq!(refused(&[]).as_deref(), Some("field net blob is truncated"));
    }

    #[test]
    fn canon_sends_trump_to_six_and_keeps_the_set() {
        for layout in [Layout::V2, Layout::V3] {
            assert_eq!(layout.canon(6), Some(std::array::from_fn(|t| t as u8)));
            for d in 0..=6 {
                let c = layout.canon(d).unwrap();
                let mut sorted = c;
                sorted.sort_unstable();
                assert_eq!(sorted, std::array::from_fn(|t| t as u8));
                let mut trumps = (0..28u8).filter(|&t| pips(t).0 == d || pips(t).1 == d);
                assert!(trumps.all(|t| pips(c[t as usize]).0 == 6), "decl {d}");
            }
        }
        assert!((7..N_DECLS).all(|d| Layout::V2.canon(d).is_none()));
        let identity: [u8; N] = std::array::from_fn(|t| t as u8);
        assert_eq!(Layout::V3.canon(7), Some(identity));
        assert_eq!(Layout::V3.canon(9), Some(identity));
        assert_eq!(Layout::V3.canon(8), None);
    }

    #[test]
    fn v3_rows_carry_the_kind_bit_and_v2_rows_do_not() {
        let v2 = FieldNet::from_bytes(&blob(Layout::V2, 3, 2)).unwrap();
        let v3 = FieldNet::from_bytes(&blob(Layout::V3, 3, 2)).unwrap();
        let rec = Rec::opening(0);
        for (decl, kind) in [(4u8, 0usize), (7, 1), (9, 2)] {
            let rules = Rules::new(decl).unwrap();
            let v3_on = v3.features(&rules, 1, 0b1111111, &rec, 30, 0);
            assert_eq!(v3_on.iter().filter(|&&i| i >= KIND).copied().collect::<Vec<_>>(), vec![KIND + kind], "decl {decl}");
            if decl <= 6 {
                let v2_on = v2.features(&rules, 1, 0b1111111, &rec, 30, 0);
                assert_eq!(v2_on, v3_on[..v3_on.len() - 1].to_vec(), "a v2 row is the v3 row without its kind bit");
            }
        }
    }

    /// The shipped net plays narrow, and at every seat of random play its scores are the wide net's,
    /// and so is the tile it plays with its rows summed ahead.
    #[test]
    fn narrow_scores_are_the_wide_scores() {
        let shipped = include_bytes!("../../../zeb/net/margin_d250k_h128x64.fnet");
        narrow_is_wide(FieldNet::from_bytes(shipped).unwrap(), &[0, 1, 2, 3, 4, 5, 6]);
        // A v3 net of drawn weights, for the kind bit, doubles trump and no trump.
        let mut bytes = blob(Layout::V3, 13, 6);
        let from = MAGIC.len() + 1 + Layout::V3.name().len() + 16;
        let weights = |bytes: &mut [u8], salt: u32| {
            for (i, w) in bytes.chunks_exact_mut(2).enumerate() {
                let x = (i as u32 + salt).wrapping_mul(0x9e37_79b9);
                w.copy_from_slice(&(((x ^ x >> 15) % 401) as i16 - 200).to_le_bytes());
            }
        };
        let w1 = from + Layout::V3.n_features() * 13 * 2;
        weights(&mut bytes[from..w1], 1);
        let w2 = w1 + 13 * 8;
        weights(&mut bytes[w2..w2 + 6 * 13 * 2], 77_777);
        let w3 = w2 + 6 * 13 * 2 + 6 * 8;
        weights(&mut bytes[w3..w3 + N * 6 * 2], 999_999);
        narrow_is_wide(FieldNet::from_bytes(&bytes).unwrap(), &[0, 3, 6, 7, 9]);
    }

    fn narrow_is_wide(net: FieldNet, decls: &[u8]) {
        assert!(net.narrow.is_some());
        let mut wide = net.clone();
        wide.narrow = None;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut draw = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for game in 0..140 {
            let rules = Rules::new(decls[game % decls.len()]).unwrap();
            let mut deck: [u8; N] = std::array::from_fn(|t| t as u8);
            (1..N).rev().for_each(|i| deck.swap(i, draw(i + 1)));
            let hands: [u32; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().fold(0, |m, t| m | 1 << t));
            let (mut rec, bid, bt) = (Rec::opening(draw(4) as u8), 30 + draw(13) as i32, draw(2));
            let at = FieldAt::new(net.clone(), Rules::new(rules.decl).unwrap(), bid, bt).unwrap();
            for _ in 0..N {
                let (seat, own) = (rec.seat(), hands[rec.seat() as usize] & !rec.played);
                let of = |net: &FieldNet| {
                    let mut all = Vec::new();
                    net.legal_scores(&rules, seat, &[own], &rec, bid, bt, |s| all.extend_from_slice(s));
                    all
                };
                let scores = of(&net);
                assert_eq!(scores, of(&wide));
                let full = net.scores(&net.features(&rules, seat, own, &rec, bid, bt));
                let canon = net.layout.canon(rules.decl).unwrap();
                assert!(scores.iter().all(|(t, v)| full[canon[*t as usize] as usize] == *v));
                let (mut said, mut wide_said) = (Vec::new(), Vec::new());
                // Every seat's hand in turn, so a hand must leave nothing behind for the next.
                let several = hands.map(|h| h & !rec.played).into_iter().filter(|h| *h != 0).collect::<Vec<_>>();
                at.decide_each(seat, &several, &rec, &mut said);
                wide.decide_each(&rules, seat, &several, &rec, bid, bt, &mut wide_said);
                assert_eq!(said, wide_said);
                said.clear();
                net.decide_each(&rules, seat, &several, &rec, bid, bt, &mut said);
                assert_eq!(said, wide_said);
                let margin = draw(20_000) as i64;
                let allowed = |net: &FieldNet| net.allowed(&rules, seat, own, &rec, bid, bt, margin);
                assert_eq!(allowed(&net), allowed(&wide));
                let mut sets = Vec::new();
                at.allowed_each(seat, &several, &rec, margin, &mut sets);
                let one = |h: &u32| wide.allowed(&rules, seat, *h, &rec, bid, bt, margin);
                assert_eq!(sets, several.iter().map(one).collect::<Vec<_>>());
                rec = rec.advance(scores[draw(scores.len())].0, &rules);
            }
        }
    }

    /// Every row the net can be shown keeps inside the counts [`Narrow::of`] bounds it by, and a
    /// net whose sums might not fit stays wide.
    #[test]
    fn blocks_cover_the_row_and_big_nets_stay_wide() {
        let ends: Vec<usize> = BLOCKS.iter().map(|b| b.1).collect();
        let starts: Vec<usize> = BLOCKS.iter().map(|b| b.0).collect();
        assert_eq!((starts[0], ends[ends.len() - 1]), (0, KIND));
        assert_eq!(starts[1..], ends[..ends.len() - 1]);
        let mut bytes = blob(Layout::V2, 3, 2);
        assert!(FieldNet::from_bytes(&bytes).unwrap().narrow.is_some());
        let b1 = MAGIC.len() + 1 + Layout::V2.name().len() + 16 + Layout::V2.n_features() * 3 * 2;
        for bias in [i64::from(i32::MAX), i64::from(i16::MAX), i64::MIN] {
            bytes[b1..b1 + 8].copy_from_slice(&bias.to_le_bytes());
            assert!(FieldNet::from_bytes(&bytes).unwrap().narrow.is_none(), "bias {bias}");
        }
    }
}
