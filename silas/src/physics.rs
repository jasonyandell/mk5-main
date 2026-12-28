// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The Physics boundary. A rules engine supplies one declaration's four rule
//! tables through [`Declaration`]: the led context of each tile, the tiles
//! following each context, the trick key, and the count. Silas reads them
//! once into a [`Physics`], a value, and computes everything else itself from
//! those tables alone: legality, the trick's winner and points, the trump
//! context, and the fiber of hidden worlds (counted and enumerated). No
//! engine can override a derived rule, so a number Silas labels `Exact`
//! rests on Silas's code and the tables, nothing else.
//!
//! A physics's identity is a content hash of its tables, with the trick keys
//! reduced to their order (only the order matters). Two physics are equal
//! exactly when their tables are, whatever engine supplied them or whatever
//! they are called.

use std::fmt;
use std::sync::Arc;

use crate::frame::{HIDDEN_SEATS, Kernel, MAX_CAPACITY, World};
use crate::nouns::{Context, Domino, DominoSet, Seat};
use crate::{Result, error};

/// One declaration's rule tables, as a rules engine supplies them. Silas
/// reads them once ([`Physics::new`]) and derives everything else.
pub trait Declaration {
    /// A name for people, such as `straight42/P6`. It is not the identity.
    fn name(&self) -> String;

    /// The context a tile leads.
    fn led_context(&self, tile: Domino) -> Context;

    /// The tiles that follow `context` (its effective incidence): the tiles a
    /// seat must play, if it holds any, when `context` is led.
    fn incidence(&self, context: Context) -> DominoSet;

    /// The tile's strength in a trick led in `led`. Only the order matters:
    /// the greatest key among the four plays takes the trick, the first of
    /// equal keys.
    fn trick_key(&self, tile: Domino, led: Context) -> u8;

    /// The count points on a tile.
    fn count(&self, tile: Domino) -> u32;
}

/// One declaration's rules: its four tables, and everything Silas derives
/// from them. Cheap to clone (the tables are shared).
#[derive(Clone)]
pub struct Physics(Arc<Tables>);

struct Tables {
    name: String,
    identity: String,
    led: [Context; Domino::COUNT],
    incidence: [DominoSet; Context::COUNT],
    /// Each tile's trick key in each led context, as its rank among that
    /// context's distinct keys: zero is the weakest.
    rank: [[u8; Domino::COUNT]; Context::COUNT],
    count: [u32; Domino::COUNT],
    trump: Option<Context>,
}

impl Physics {
    /// Read a declaration's tables. Refused when a tile does not follow the
    /// context it leads.
    pub fn new(declaration: &dyn Declaration) -> Result<Physics> {
        let led = Domino::ALL.map(|d| declaration.led_context(d));
        let incidence = Context::ALL.map(|q| declaration.incidence(q));
        let count = Domino::ALL.map(|d| declaration.count(d));
        if let Some(d) = Domino::ALL.into_iter().find(|d| !incidence[led[d.index()].index()].contains(*d)) {
            return Err(error(format!("{d} does not follow the context it leads, {}", led[d.index()])));
        }
        if count.iter().try_fold(0u32, |total, c| total.checked_add(*c)).is_none() {
            return Err(error("the count overflows"));
        }
        let rank = Context::ALL.map(|q| {
            let keys = Domino::ALL.map(|d| declaration.trick_key(d, q));
            let mut distinct = keys.to_vec();
            distinct.sort_unstable();
            distinct.dedup();
            keys.map(|k| distinct.binary_search(&k).expect("a key is among the keys") as u8)
        });
        let mut tables =
            Tables { name: declaration.name(), identity: String::new(), led, incidence, rank, count, trump: None };
        tables.identity = format!("tables-{:032x}", tables.content_hash());
        tables.trump = tables.find_trump();
        Ok(Physics(Arc::new(tables)))
    }

    /// The name the declaration gave itself, for people.
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// The content hash of the tables: one word, so policy text can carry it.
    /// Equal identities are equal tables.
    pub fn identity(&self) -> &str {
        &self.0.identity
    }

    pub fn led_context(&self, tile: Domino) -> Context {
        self.0.led[tile.index()]
    }

    pub fn incidence(&self, context: Context) -> DominoSet {
        self.0.incidence[context.index()]
    }

    /// The tile's trick key in `led`: its rank among the context's keys.
    pub fn trick_key(&self, tile: Domino, led: Context) -> u8 {
        self.0.rank[led.index()][tile.index()]
    }

    pub fn count(&self, tile: Domino) -> u32 {
        self.0.count[tile.index()]
    }

    /// Whether `tile` follows `context`.
    pub fn follows(&self, tile: Domino, context: Context) -> bool {
        self.incidence(context).contains(tile)
    }

    /// The tiles that would take a trick led in `led` from `tile`.
    pub fn beats(&self, led: Context, tile: Domino) -> DominoSet {
        let key = self.trick_key(tile, led);
        Domino::ALL.into_iter().filter(|e| self.trick_key(*e, led) > key).collect()
    }

    /// The tiles that beat `tile` when `tile` itself is led.
    pub fn threat(&self, tile: Domino) -> DominoSet {
        self.beats(self.led_context(tile), tile)
    }

    /// The legal plays from `hand` in a trick led by the tile `lead`:
    /// anything when leading (`lead` is `None`), otherwise the tiles that
    /// follow the context `lead` leads, or anything when the hand holds none
    /// of them.
    pub fn legal_plays(&self, hand: DominoSet, lead: Option<Domino>) -> DominoSet {
        match lead.map(|t| hand.intersection(self.incidence(self.led_context(t)))) {
            Some(follows) if !follows.is_empty() => follows,
            _ => hand,
        }
    }

    /// The seat that takes a trick of four distinct plays, in play order from
    /// `leader`: the first play with the greatest key in the led context.
    pub fn trick_winner(&self, leader: Seat, plays: [Domino; 4]) -> Seat {
        let led = self.led_context(plays[0]);
        let mut best = 0;
        for i in 1..4 {
            if self.trick_key(plays[i], led) > self.trick_key(plays[best], led) {
                best = i;
            }
        }
        leader.plus(best)
    }

    /// One point for the trick plus the count on its tiles.
    pub fn trick_points(&self, plays: [Domino; 4]) -> u32 {
        1 + plays.iter().map(|d| self.count(*d)).sum::<u32>()
    }

    /// Every point a hand can bank: a point per trick plus all the count.
    pub fn total_points(&self) -> u32 {
        (Domino::COUNT / Seat::COUNT) as u32 + self.0.count.iter().sum::<u32>()
    }

    /// The trump context: the one whose tiles follow no other context and,
    /// played to a trick led in any other context, beat every tile that
    /// follows it. None under no trump, and when the called suit has no trump
    /// power (the doubles as their own suit).
    pub fn trump(&self) -> Option<Context> {
        self.0.trump
    }

    /// Prepare the count table once for checked random access to the kernel's
    /// worlds. The ordering is the same as [`Physics::worlds`].
    pub fn prepare_worlds(&self, kernel: &Kernel) -> PreparedFiber {
        PreparedFiber::new(self, kernel)
    }

    /// The number of hidden worlds consistent with `kernel`: assignments of
    /// its pool to the hidden seats that meet every capacity and respect every
    /// shown void.
    pub fn count_worlds(&self, kernel: &Kernel) -> u128 {
        let capacities = kernel.hidden().map(|h| h.capacity);
        let allowed = std::array::from_fn(|slot| kernel.allowed(self, slot));
        Allocation::<HIDDEN_SEATS>::count_three_arrays(kernel.pool(), capacities, allowed)
    }

    /// Those worlds, each exactly once, lazily, in a fixed order.
    pub fn worlds<'a>(&'a self, kernel: &'a Kernel) -> impl Iterator<Item = World> + 'a {
        let fiber = PreparedFiber::new(self, kernel);
        (0..fiber.count()).map(move |k| fiber.unrank_unchecked(k))
    }

    /// The worlds numbered `order` in [`Physics::worlds`]'s order, each taken
    /// modulo the number of worlds; none when there are none.
    pub(crate) fn worlds_at<'a>(
        &'a self,
        kernel: &'a Kernel,
        order: impl Iterator<Item = u128> + 'a,
    ) -> impl Iterator<Item = World> + 'a {
        let fiber = PreparedFiber::new(self, kernel);
        let n = fiber.count();
        order.take_while(move |_| n > 0).map(move |k| fiber.unrank_unchecked(k % n))
    }
}

impl Tables {
    /// FNV-1a, 128 bits, over the tables' canonical bytes (the name excluded).
    fn content_hash(&self) -> u128 {
        const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
        let mut bytes = b"silas-tables-v1".to_vec();
        bytes.extend(self.led.iter().map(|q| q.index() as u8));
        bytes.extend(self.incidence.iter().flat_map(|s| s.bits().to_le_bytes()));
        bytes.extend(self.rank.iter().flatten());
        bytes.extend(self.count.iter().flat_map(|c| c.to_le_bytes()));
        bytes.iter().fold(OFFSET, |h, b| (h ^ u128::from(*b)).wrapping_mul(PRIME))
    }

    fn find_trump(&self) -> Option<Context> {
        let trumps: Vec<Context> = Context::ALL
            .into_iter()
            .filter(|q| {
                let called = self.incidence[q.index()];
                !called.is_empty()
                    && Context::ALL.into_iter().filter(|r| r != q).all(|r| {
                        let followers = self.incidence[r.index()];
                        let rank = &self.rank[r.index()];
                        called.is_disjoint(followers)
                            && called.iter().all(|t| followers.iter().all(|f| rank[t.index()] > rank[f.index()]))
                    })
            })
            .collect();
        match trumps.as_slice() {
            [q] => Some(*q),
            _ => None,
        }
    }
}

impl PartialEq for Physics {
    /// Equal tables, whatever the names.
    fn eq(&self, other: &Physics) -> bool {
        let (a, b) = (&self.0, &other.0);
        (a.led, a.incidence, a.rank, a.count) == (b.led, b.incidence, b.rank, b.count)
    }
}

impl Eq for Physics {}

impl std::hash::Hash for Physics {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.identity.hash(state);
    }
}

impl fmt::Debug for Physics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Physics({} {})", self.0.name, self.0.identity)
    }
}

/// A kernel's reusable count table. Ranks are checked, never reduced modulo
/// the count. A zero count is a proved empty fiber, not a failed search.
#[derive(Clone, Debug)]
pub struct PreparedFiber {
    kernel: Kernel,
    allocation: Allocation<HIDDEN_SEATS>,
}

impl PreparedFiber {
    fn new(physics: &Physics, kernel: &Kernel) -> Self {
        Self {
            kernel: kernel.clone(),
            allocation: Allocation::new(
                kernel.pool(),
                kernel.hidden().map(|h| h.capacity),
                std::array::from_fn(|slot| kernel.allowed(physics, slot)),
            ),
        }
    }

    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    pub fn count(&self) -> u128 {
        self.allocation.count()
    }

    pub fn unrank(&self, rank: u128) -> Result<World> {
        if rank >= self.count() {
            return Err(error(format!("world rank {rank} is outside 0..{}", self.count())));
        }
        Ok(self.unrank_unchecked(rank))
    }

    fn unrank_unchecked(&self, rank: u128) -> World {
        self.kernel.world(self.allocation.unrank(rank))
    }
}

/// Labelled allocations, for both the three hidden seats and four-seat
/// opening synthesis. Capacities sum to the pool and are at most seven;
/// callers establish those invariants. There are at most 28!/(7!)^4 worlds,
/// well inside u128. The last capacity is implied by the number of tiles left.
#[derive(Clone, Debug)]
pub(crate) struct Allocation<const N: usize> {
    tiles: Vec<Domino>,
    allowed: [DominoSet; N],
    capacities: [usize; N],
    /// The entry of `c` before tile `i` is `i * width + sum(c[j] * strides[j])`;
    /// the last stride is zero, its capacity being implied.
    strides: [usize; N],
    width: usize,
    ways: Vec<u128>,
}

const MAX_POOL: usize = HIDDEN_SEATS * MAX_CAPACITY;

/// Binomial coefficients `C(n, k)` for `0 <= k <= n <= MAX_POOL`.
const BINOM: [[u64; MAX_POOL + 1]; MAX_POOL + 1] = {
    let mut table = [[0u64; MAX_POOL + 1]; MAX_POOL + 1];
    let mut n = 0;
    while n <= MAX_POOL {
        table[n][0] = 1;
        table[n][n] = 1;
        let mut k = 1;
        while k < n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
};

impl Allocation<HIDDEN_SEATS> {
    /// Count hidden deals from three small arrays of three: capacities
    /// `[k0, k1, k2]`, single-seat tiles `[n0, n1, n2]`, and two-seat tiles
    /// `[n01, n02, n12]`, with three-seat tiles `n012` as the remainder.
    ///
    /// After placing the forced singletons (`c_i = k_i - n_i`), choosing `a`
    /// of `n01` and `b` of `n02` for seat 0 leaves `r0 = c0 - a - b` of `n012`
    /// for seat 0. The remaining `n12 + (n012 - r0)` tiles can go to either
    /// seat 1 or seat 2, so Vandermonde's identity collapses the sum over `n12`
    /// into `C(n12 + n012 - r0, c1 - (n01 - a))`.
    fn count_three_arrays(pool: DominoSet, capacities: [usize; 3], allowed: [DominoSet; 3]) -> u128 {
        debug_assert_eq!(capacities.iter().sum::<usize>(), pool.len());
        debug_assert!(capacities.iter().all(|c| *c <= MAX_CAPACITY));

        let p = pool.bits();
        let m0 = allowed[0].bits() & p;
        let m1 = allowed[1].bits() & p;
        let m2 = allowed[2].bits() & p;
        if (m0 | m1 | m2) != p {
            return 0;
        }

        let only_one = [
            (m0 & !m1 & !m2).count_ones() as usize,
            (!m0 & m1 & !m2).count_ones() as usize,
            (!m0 & !m1 & m2).count_ones() as usize,
        ];
        if only_one[0] > capacities[0] || only_one[1] > capacities[1] || only_one[2] > capacities[2] {
            return 0;
        }

        let mut c = [
            capacities[0] - only_one[0],
            capacities[1] - only_one[1],
            capacities[2] - only_one[2],
        ];
        let mut only_two = [
            (m0 & m1 & !m2).count_ones() as usize,
            (m0 & !m1 & m2).count_ones() as usize,
            (!m0 & m1 & m2).count_ones() as usize,
        ];
        let n012 = (m0 & m1 & m2).count_ones() as usize;

        // Place the largest pair-count in `only_two[2]` (eliminated by Vandermonde).
        if only_two[0] >= only_two[1] && only_two[0] >= only_two[2] {
            c.swap(0, 2);
            only_two.swap(0, 2);
        } else if only_two[1] >= only_two[2] {
            c.swap(0, 1);
            only_two.swap(1, 2);
        }

        let [c0, c1, c2] = c;
        let [n01, n02, n12] = only_two;

        let a_lo = n01.saturating_sub(c1);
        let a_hi = n01.min(c0);
        if a_lo > a_hi {
            return 0;
        }
        let b_lo_base = n02.saturating_sub(c2);

        let mut total = 0u64;
        for (a_off, &ca) in BINOM[n01][a_lo..=a_hi].iter().enumerate() {
            let a = a_lo + a_off;
            let rem_c0 = c0 - a;
            let b_lo = b_lo_base.max(rem_c0.saturating_sub(n012));
            let b_hi = n02.min(rem_c0);
            if b_lo > b_hi {
                continue;
            }
            let r1_base = c1 - (n01 - a);
            let mut inner = 0u64;
            for (b_off, &cb) in BINOM[n02][b_lo..=b_hi].iter().enumerate() {
                let b = b_lo + b_off;
                let r0 = rem_c0 - b;
                let rem = n012 - r0;
                inner += cb * BINOM[n012][r0] * BINOM[n12 + rem][r1_base];
            }
            total += ca * inner;
        }
        u128::from(total)
    }

    #[cfg(test)]
    fn count_only(pool: DominoSet, capacities: [usize; 3], allowed: [DominoSet; 3]) -> u128 {
        debug_assert_eq!(capacities.iter().sum::<usize>(), pool.len());
        let ([stride, _, _], width) = Self::layout(capacities);
        // Same recurrence as the suffix table, counting prefixes instead.
        // Descending indices keep both predecessors in the previous row.
        // The implied third seat contributes the old entry itself.
        let mut ways = [0u128; (MAX_CAPACITY + 1).pow(2)];
        ways[0] = 1;
        for tile in pool.iter() {
            let [first, second, third] = allowed.map(|set| set.contains(tile));
            for base in (0..width).step_by(stride).rev() {
                for at in (base..base + stride).rev() {
                    let mut count = if third { ways[at] } else { 0 };
                    if first && base > 0 {
                        count += ways[at - stride];
                    }
                    if second && at > base {
                        count += ways[at - 1];
                    }
                    ways[at] = count;
                }
            }
        }
        ways[width - 1]
    }
}

impl<const N: usize> Allocation<N> {
    fn layout(capacities: [usize; N]) -> ([usize; N], usize) {
        let (mut strides, mut width) = ([0; N], 1);
        for j in (0..N - 1).rev() {
            strides[j] = width;
            width *= capacities[j] + 1;
        }
        (strides, width)
    }

    pub(crate) fn new(pool: DominoSet, capacities: [usize; N], allowed: [DominoSet; N]) -> Self {
        debug_assert!((2..=4).contains(&N));
        debug_assert_eq!(capacities.iter().sum::<usize>(), pool.len());
        debug_assert!(capacities.iter().all(|c| *c <= 7));
        let tiles: Vec<_> = pool.iter().collect();
        let (strides, width) = Self::layout(capacities);
        // Row `i` is the sum, over the slots tile `i` may go to, of row `i + 1`
        // with that slot's part one lower. An entry that would overfill the
        // last slot is never reached from the start, so it needs no test.
        let mut ways = vec![0u128; (tiles.len() + 1) * width];
        ways[tiles.len() * width] = 1;
        for (i, tile) in tiles.iter().enumerate().rev() {
            let (here, next) = ways[i * width..(i + 2) * width].split_at_mut(width);
            for j in (0..N).filter(|j| allowed[*j].contains(*tile)) {
                let block = if j == N - 1 { width } else { strides[j] * (capacities[j] + 1) };
                for (here, next) in here.chunks_exact_mut(block).zip(next.chunks_exact(block)) {
                    here[strides[j]..].iter_mut().zip(next).for_each(|(w, n)| *w += n);
                }
            }
        }
        Self { tiles, allowed, capacities, strides, width, ways }
    }

    /// The entry after giving tile `i` to slot `j` from entry `at` of `c`, if
    /// that is allowed.
    fn after(&self, i: usize, at: usize, c: &[usize; N], j: usize) -> Option<usize> {
        (c[j] > 0 && self.allowed[j].contains(self.tiles[i])).then(|| at + self.width - self.strides[j])
    }

    /// The entry of the whole problem: every capacity still to fill.
    fn start(&self) -> usize {
        (0..N).map(|j| self.capacities[j] * self.strides[j]).sum()
    }

    pub(crate) fn count(&self) -> u128 {
        self.ways[self.start()]
    }

    pub(crate) fn unrank(&self, mut k: u128) -> [DominoSet; N] {
        debug_assert!(k < self.count());
        let mut hands = [DominoSet::EMPTY; N];
        let (mut at, mut c) = (self.start(), self.capacities);
        for (i, tile) in self.tiles.iter().enumerate() {
            for j in 0..N {
                if let Some(next) = self.after(i, at, &c, j) {
                    if k < self.ways[next] {
                        hands[j].insert(*tile);
                        c[j] -= 1;
                        at = next;
                        break;
                    }
                    k -= self.ways[next];
                }
            }
        }
        hands
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_from_mask(bits: u32) -> DominoSet {
        DominoSet::from_bits(bits).expect("mask within 28 dominoes")
    }

    fn next_u64(state: &mut u64) -> u64 {
        // SplitMix64: deterministic, dependency-free PRNG for tests.
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn count_three_arrays_matches_count_only_exhaustively_up_to_4_tiles() {
        // Every pool size m in 0..=4, every capacity triple summing to m,
        // and every assignment of the 8 seat-subsets to each of the m tiles
        // (66,969 cases total).
        let mut checked = 0usize;
        for m in 0..=4usize {
            let pool = set_from_mask((1u32 << m) - 1);
            let total_assignments = 1usize << (3 * m);
            for k0 in 0..=m {
                for k1 in 0..=m - k0 {
                    let capacities = [k0, k1, m - k0 - k1];
                    for code in 0..total_assignments {
                        let mut bits = [0u32; 3];
                        for tile in 0..m {
                            let seat_mask = (code >> (3 * tile)) & 0b111;
                            for (s, slot) in bits.iter_mut().enumerate() {
                                if seat_mask & (1 << s) != 0 {
                                    *slot |= 1 << tile;
                                }
                            }
                        }
                        let allowed = bits.map(set_from_mask);
                        let fast = Allocation::<HIDDEN_SEATS>::count_three_arrays(pool, capacities, allowed);
                        let oracle = Allocation::<HIDDEN_SEATS>::count_only(pool, capacities, allowed);
                        assert_eq!(fast, oracle, "m={m} cap={capacities:?} allowed={bits:?}");
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 66_969);
    }

    #[test]
    fn count_three_arrays_matches_count_only_on_random_full_size_pools() {
        let mut rng = 0x2026_1227_0172_u64;
        // 10,000 full 21-tile pools (capacities [7, 7, 7]) with random voids/allowed masks,
        // plus 10,000 mixed-capacity pools up to 21 tiles with extra bits outside the pool.
        for case in 0..20_000usize {
            let capacities = if case < 10_000 {
                [7, 7, 7]
            } else {
                [
                    (next_u64(&mut rng) % 8) as usize,
                    (next_u64(&mut rng) % 8) as usize,
                    (next_u64(&mut rng) % 8) as usize,
                ]
            };
            let n = capacities.iter().sum::<usize>();
            let pool = set_from_mask(if n == 0 { 0 } else { (1u32 << n) - 1 });
            // Bias some cases toward high allowed density (realistic voids) and others uniform.
            let mode = case % 4;
            let allowed = std::array::from_fn(|_| {
                let raw = match mode {
                    0 => (next_u64(&mut rng) as u32) | (next_u64(&mut rng) as u32),
                    1 => (next_u64(&mut rng) as u32) | (next_u64(&mut rng) as u32) | (next_u64(&mut rng) as u32),
                    2 => next_u64(&mut rng) as u32,
                    _ => {
                        // Simulate 0..=3 suit voids of 5..=7 tiles each.
                        let mut mask = DominoSet::FULL.bits();
                        let voids = next_u64(&mut rng) % 4;
                        for _ in 0..voids {
                            let shift = (next_u64(&mut rng) % 22) as u32;
                            mask &= !(0x7f << shift);
                        }
                        mask
                    }
                };
                set_from_mask(raw & DominoSet::FULL.bits())
            });
            let fast = Allocation::<HIDDEN_SEATS>::count_three_arrays(pool, capacities, allowed);
            let oracle = Allocation::<HIDDEN_SEATS>::count_only(pool, capacities, allowed);
            assert_eq!(fast, oracle, "case={case} cap={capacities:?} allowed={allowed:?}");
        }
    }

    #[test]
    fn count_three_arrays_handles_impossible_allocations() {
        let full21 = set_from_mask((1u32 << 21) - 1);
        let without_tile0 = set_from_mask(full21.bits() & !1);
        let cases: &[(DominoSet, [usize; 3], [DominoSet; 3])] = &[
            // One tile allowed by nobody.
            (full21, [7, 7, 7], [without_tile0, without_tile0, without_tile0]),
            // Eight forced singletons for seat 0 (exceeds capacity 7).
            (full21, [7, 7, 7], [full21, set_from_mask(full21.bits() & !0xff), set_from_mask(full21.bits() & !0xff)]),
            // Fifteen tiles restricted to seats 0 and 1 (exceeds k0 + k1 = 14).
            (full21, [7, 7, 7], [full21, full21, set_from_mask(full21.bits() & !0x7fff)]),
            // Small pool where n01 = 3 exceeds k0 + k1 = 2.
            (set_from_mask(0b1111), [1, 1, 2], [set_from_mask(0b1111), set_from_mask(0b1111), set_from_mask(0b1000)]),
            // Forced singletons exceed seat 0's capacity (n0 = 2 > k0 = 1).
            (set_from_mask(0b11111), [1, 2, 2], [set_from_mask(0b11111), set_from_mask(0b11100), set_from_mask(0b11100)]),
            // After placing singletons (n0=n1=n2=2 -> c=[1,1,1]), n01 = 3 > c0 + c1 = 2.
            (
                set_from_mask((1u32 << 9) - 1),
                [3, 3, 3],
                [
                    set_from_mask(0b000_000_011 | 0b111_000_000),
                    set_from_mask(0b000_001_100 | 0b111_000_000),
                    set_from_mask(0b000_110_000),
                ],
            ),
        ];
        for &(pool, capacities, allowed) in cases {
            assert_eq!(Allocation::<HIDDEN_SEATS>::count_three_arrays(pool, capacities, allowed), 0);
            assert_eq!(Allocation::<HIDDEN_SEATS>::count_only(pool, capacities, allowed), 0);
        }
    }

    #[test]
    fn count_three_arrays_full_hand() {
        let pool = set_from_mask((1u32 << 21) - 1);
        let allowed = [pool; 3];
        assert_eq!(Allocation::<HIDDEN_SEATS>::count_three_arrays(pool, [7, 7, 7], allowed), 399_072_960);
        assert_eq!(Allocation::<HIDDEN_SEATS>::count_only(pool, [7, 7, 7], allowed), 399_072_960);
    }
}
