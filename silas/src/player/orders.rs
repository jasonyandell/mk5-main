// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The exact player at any decision, trick 1 included, when each other seat plays by a
//! *public order*: a ranking of the tiles that depends only on what the table can see (the
//! trick so far, the contract), the seat playing its first legal tile in that ranking.
//! "Your lowest tile" is one; so is "partner is winning, so give count; else the cheapest
//! tile that wins; else throw the least away" ([`Order::Table`]).
//!
//! **Why this is small.** Seeing a seat play tile `t` under a public order says exactly:
//! it held `t`, and it held none of the legal tiles ranked before `t` (and, when `t` is off
//! the led suit, none of that suit). Each statement only removes a seat from a tile's
//! possible holders. So the exact posterior over 399,072,960 deals is always "every deal of
//! the unseen tiles that respects one mask per seat", uniformly weighted: three masks, and a
//! mass that is a closed count. No world is ever listed. The masks, the viewer's hand, the
//! leader and the points taken are the whole information state between tricks; they pack
//! into 120 bits, so histories that lead to the same state are solved once, with the exact
//! state as the key.
//!
//! The solver is the information-state optimum itself: the viewer's node takes the maximum
//! over its own tiles of a value already summed over every world it cannot tell apart, and
//! another seat's node sums over the plays its order can make. STRATEGY-FUSION FENCE: nothing
//! here looks inside a world. The one bound used to cut is that no more worlds can be won
//! than there are.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::Root;
use crate::frame::{Frame, HIDDEN_SEATS};
use crate::nouns::{Context, Domino};
use crate::physics::Physics;
use crate::{Result, error};

/// How a seat ranks tiles, from public information alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// The lowest legal tile, in the tiles' standing order.
    Lowest,
    /// The highest legal tile.
    Highest,
    /// A table manner. Leading: doubles from the top, then the tile of fewest points, the
    /// lowest first. Following: when partner is winning, the most points; otherwise the
    /// cheapest tile that takes the lead, and failing that the fewest points, lowest first.
    Table,
}

/// The rules as flat tables, read once from [`Physics`].
pub(super) struct Rules {
    led: [u8; Domino::COUNT],
    follow: [u32; Context::COUNT],
    key: [[u8; Domino::COUNT]; Context::COUNT],
    count: [u8; Domino::COUNT],
    double: u32,
    pub(super) total: u8,
}

impl Rules {
    pub(super) fn new(physics: &Physics) -> Rules {
        Rules {
            led: Domino::ALL.map(|d| physics.led_context(d).index() as u8),
            follow: Context::ALL.map(|q| physics.incidence(q).bits()),
            key: Context::ALL.map(|q| Domino::ALL.map(|d| physics.trick_key(d, q))),
            count: Domino::ALL.map(|d| physics.count(d) as u8),
            double: Domino::ALL.iter().filter(|d| d.is_double()).fold(0, |s, d| s | 1 << d.index()),
            total: physics.total_points() as u8,
        }
    }

    /// The tiles that follow what `trick` led (all of them when it is empty).
    #[inline]
    pub(super) fn following(&self, trick: &[u8]) -> u32 {
        trick.first().map_or(u32::MAX, |t| self.follow[usize::from(self.led[usize::from(*t)])])
    }

    /// A tile's strength on what `lead` led.
    #[inline]
    pub(super) fn strength(&self, lead: u8, tile: u8) -> u8 {
        self.key[usize::from(self.led[usize::from(lead)])][usize::from(tile)]
    }

    /// The offset of the play now taking `trick`.
    #[inline]
    pub(super) fn taking(&self, trick: &[u8]) -> usize {
        let keys = &self.key[usize::from(self.led[usize::from(trick[0])])];
        (1..trick.len()).fold(
            0,
            |best, i| {
                if keys[usize::from(trick[i])] > keys[usize::from(trick[best])] { i } else { best }
            },
        )
    }

    /// What a finished trick banks.
    #[inline]
    pub(super) fn points(&self, trick: &[u8; 4]) -> u8 {
        1 + trick.iter().map(|t| self.count[usize::from(*t)]).sum::<u8>()
    }
}

/// The information state: the viewer's hand, each other seat's possible tiles, the trick.
#[derive(Clone, Copy, Debug)]
struct St {
    hand: u32,
    /// By hidden slot: the unplayed unseen tiles that seat may still hold.
    may: [u32; HIDDEN_SEATS],
    /// By hidden slot: tiles still held.
    cap: [u8; HIDDEN_SEATS],
    trick: [u8; 4],
    n: u8,
    leader: u8,
    banked: [u8; 2],
}

/// What one solve cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    /// Information states entered. The forced last trick counts as one, and so does all the play
    /// after a single deal is left.
    pub nodes: u64,
    /// States answered from the table.
    pub hits: u64,
    /// Hands a seat model was asked about; a public order is never asked ([`super::hands`]).
    pub asked: u64,
}

/// The root solved: for each legal tile, the worlds in which the viewer's side has its way
/// under the viewer's best plan after it, out of `mass`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exact {
    pub actions: Vec<(Domino, u64)>,
    pub mass: u64,
    /// With more than one thread, which states meet in the table depends on timing, so the
    /// cost may vary between runs. The values do not.
    pub cost: Cost,
}

impl Exact {
    /// The lowest tile of greatest value.
    pub fn choice(&self) -> Domino {
        let best = self.actions.iter().map(|a| a.1).max().expect("a root has an action");
        self.actions.iter().find(|a| a.1 == best).expect("the maximum is taken").0
    }
}

/// One stored state: an exact value, or an upper bound on it.
#[derive(Clone, Copy, Default)]
struct Entry {
    key: [u64; 2],
    value: u32,
    /// The state's mass, shifted left once; the low bit marks an exact value.
    mass: u32,
}

const LOCKS_LOG2: u32 = 16;

/// A fixed-size table keyed by the whole state. Pairs of slots: the first keeps the
/// heavier state, the second the latest.
struct Table {
    locks: Vec<Mutex<Vec<Entry>>>,
    log2: u32,
}

impl Table {
    fn new(log2: u32) -> Table {
        let log2 = log2.max(LOCKS_LOG2 + 1);
        let each = 1usize << (log2 - LOCKS_LOG2);
        Table { locks: (0..1 << LOCKS_LOG2).map(|_| Mutex::new(vec![Entry::default(); each])).collect(), log2 }
    }

    /// The lock, and the first slot of the pair, for a key.
    #[inline]
    fn place(&self, key: [u64; 2]) -> (usize, usize) {
        let mut h = key[0].wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ key[1].rotate_left(29);
        h = (h ^ (h >> 32)).wrapping_mul(0xd6e8_feb8_6659_fd93);
        h = (h ^ (h >> 32)).wrapping_mul(0xd6e8_feb8_6659_fd93);
        h ^= h >> 32;
        let lock = (h >> (64 - LOCKS_LOG2)) as usize;
        (lock, (h as usize & ((1 << (self.log2 - LOCKS_LOG2)) - 1)) & !1)
    }

    /// The stored value, and whether it is exact.
    fn get(&self, key: [u64; 2]) -> Option<(u64, bool)> {
        let (lock, at) = self.place(key);
        let slots = self.locks[lock].lock().expect("the table is unpoisoned");
        slots[at..at + 2].iter().find(|e| e.key == key).map(|e| (u64::from(e.value), e.mass & 1 == 1))
    }

    fn put(&self, key: [u64; 2], value: u64, exact: bool, mass: u64) {
        let entry = Entry { key, value: value as u32, mass: (mass as u32) << 1 | u32::from(exact) };
        let (lock, at) = self.place(key);
        let mut slots = self.locks[lock].lock().expect("the table is unpoisoned");
        if slots[at].key == key || (slots[at + 1].key != key && slots[at].mass >> 1 <= entry.mass >> 1) {
            if slots[at].key != key {
                slots[at + 1] = slots[at];
            }
            slots[at] = entry;
        } else {
            slots[at + 1] = entry;
        }
    }
}

/// `C(n, k)` for `n <= 21`.
const CHOOSE: [[u32; 22]; 22] = {
    let mut c = [[0u32; 22]; 22];
    let mut n = 0;
    while n < 22 {
        c[n][0] = 1;
        let mut k = 1;
        while k <= n {
            c[n][k] = c[n - 1][k - 1] + c[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    c
};

/// The deals of the possible tiles to the three hidden seats, each tile to a seat that may
/// hold it and each seat filled exactly.
fn deals(may: &[u32; HIDDEN_SEATS], cap: &[u8; HIDDEN_SEATS]) -> u64 {
    let [a, b, c] = *may;
    let n = |set: u32| set.count_ones() as i32;
    let cap = cap.map(i32::from);
    if n(a | b | c) != cap[0] + cap[1] + cap[2] {
        return 0;
    }
    let (ab, ac, bc, abc) = (n(a & b & !c), n(a & c & !b), n(b & c & !a), n(a & b & c));
    // What each seat needs beyond the tiles only it may hold.
    let ra = cap[0] - n(a & !b & !c);
    let rb = cap[1] - n(b & !a & !c);
    if ra < 0 || rb < 0 || cap[2] < n(c & !a & !b) {
        return 0;
    }
    let choose = |n: i32, k: i32| if k < 0 || k > n { 0 } else { u64::from(CHOOSE[n as usize][k as usize]) };
    // `x` of the ab tiles and `y` of the ac tiles go to a, the rest of a's need from abc.
    // Then b takes the other ab tiles and fills from the bc and leftover abc tiles together.
    let mut total = 0;
    for x in 0..=ab.min(ra) {
        let need = rb - (ab - x);
        if need < 0 {
            continue;
        }
        for y in 0..=ac.min(ra - x) {
            let z = ra - x - y;
            if z <= abc {
                total += choose(ab, x) * choose(ac, y) * choose(abc, z) * choose(bc + abc - z, need);
            }
        }
    }
    total
}

/// The masks and hand sizes after the seat in `slot` plays `tile` and may still hold `left`.
#[inline]
fn after(st: &St, slot: usize, tile: u8, left: u32) -> ([u32; HIDDEN_SEATS], [u8; HIDDEN_SEATS]) {
    let (mut may, mut cap) = (st.may.map(|m| m & !(1 << tile)), st.cap);
    may[slot] = left;
    cap[slot] -= 1;
    (may, cap)
}

/// Removes every possibility that no deal uses, so equal beliefs have equal masks: when the
/// tiles confined to some seats fill those seats, no other tile can go there.
fn tighten(may: &mut [u32; HIDDEN_SEATS], cap: &[u8; HIDDEN_SEATS]) {
    loop {
        let before = *may;
        for seats in 1u32..7 {
            let inside = |i: usize| seats >> i & 1 == 1;
            let (mut reach, mut outside, mut room) = (0u32, 0u32, 0u32);
            for i in 0..HIDDEN_SEATS {
                if inside(i) {
                    reach |= may[i];
                    room += u32::from(cap[i]);
                } else {
                    outside |= may[i];
                }
            }
            if (reach & !outside).count_ones() == room {
                for (i, m) in may.iter_mut().enumerate() {
                    if inside(i) {
                        *m &= !outside;
                    }
                }
            }
        }
        if *may == before {
            return;
        }
    }
}

/// Bits 0..14 of `x`, each at the foot of its own nibble.
#[inline]
fn spread(x: u32) -> u64 {
    let mut v = u64::from(x & 0x3fff);
    v = (v | v << 24) & 0x0000_00ff_0000_00ff;
    v = (v | v << 12) & 0x000f_000f_000f_000f;
    v = (v | v << 6) & 0x0303_0303_0303_0303;
    (v | v << 3) & 0x1111_1111_1111_1111
}

/// The tiles of `set`, ascending.
#[inline]
pub(super) fn bits(mut set: u32) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        (set != 0).then(|| {
            let t = set.trailing_zeros() as u8;
            set &= set - 1;
            t
        })
    })
}

/// One root under one table of orders.
pub struct Solver {
    rules: Rules,
    viewer: usize,
    /// The seat of each hidden slot, and each seat's slot (the viewer's is unused).
    seats: [usize; HIDDEN_SEATS],
    slot: [usize; 4],
    orders: [Order; 4],
    declaring: usize,
    threshold: u8,
    start: St,
}

/// A worker's view of a solve in progress.
struct Run<'a> {
    table: &'a Table,
    spent: &'a AtomicU64,
    stop: &'a AtomicBool,
    budget: u64,
    cost: Cost,
    /// The parts of every `sum` under way, one after another: mass, what the seat may still hold, tile.
    parts: Vec<(u64, u32, u8)>,
    /// The tile last found best at a like turn: by tiles in hand and place in the trick. Tried first.
    good: [[u8; 4]; 8],
}

impl Solver {
    /// The viewer's decision in `frame`, the other seats playing `orders` (the viewer's own
    /// is unread), the belief read as `root` says. Refused when the record has probability
    /// zero under the orders.
    pub fn new(frame: &Frame, orders: [Order; 4], root: Root) -> Result<Solver> {
        if frame.next_actor() != Some(frame.viewer()) {
            return Err(error("the exact player starts at the viewer's turn"));
        }
        let physics: &Physics = frame.physics();
        let rules = Rules::new(physics);
        let viewer = frame.viewer().index();
        let kernel = frame.kernel();
        let seats: [usize; HIDDEN_SEATS] = core::array::from_fn(|i| kernel.hidden()[i].seat.index());
        let mut slot = [HIDDEN_SEATS; 4];
        for (i, s) in seats.iter().enumerate() {
            slot[*s] = i;
        }
        let contract = frame.contract();
        let dealt = frame.dealt().bits();
        // The hand from its first play: the unseen tiles may lie anywhere.
        let each = (Domino::COUNT / 4) as u8;
        let first = frame.history().first().map_or(frame.leader(), |p| p.0).index() as u8;
        let mut solver = Solver {
            rules,
            viewer,
            seats,
            slot,
            orders,
            declaring: contract.declarer().team().index(),
            threshold: contract.threshold() as u8,
            start: St {
                hand: dealt,
                may: [((1 << Domino::COUNT) - 1) & !dealt; HIDDEN_SEATS],
                cap: [each; HIDDEN_SEATS],
                trick: [0; 4],
                n: 0,
                leader: first,
                banked: [0; 2],
            },
        };
        let mut st = solver.start;
        for (s, d) in frame.history() {
            assert_eq!(solver.actor(&st), s.index(), "the record's seats are the rules' seats");
            let t = d.index() as u8;
            if s.index() == viewer {
                st = solver.own(st, t);
                continue;
            }
            let mut seen = None;
            solver.replies(&st, |tile, next| {
                if tile == t {
                    seen = Some(next);
                }
            });
            st = match (seen, root) {
                (Some(next), Root::Posterior) => next,
                (None, Root::Posterior) => return Err(error(format!("{s} never plays {d} here under its order"))),
                // Only who played what is kept; the voids are read below.
                (_, Root::FiberUniform) => {
                    let mut next = st;
                    next.cap[solver.slot[s.index()]] -= 1;
                    next.may.iter_mut().for_each(|m| *m &= !(1 << t));
                    solver.lay(&mut next, t);
                    next
                }
            };
        }
        if root == Root::FiberUniform {
            st.may = core::array::from_fn(|i| (kernel.allowed(physics, i).intersection(kernel.pool())).bits());
        }
        if deals(&st.may, &st.cap) == 0 {
            return Err(error("the record has probability zero under these orders"));
        }
        solver.start = st;
        Ok(solver)
    }

    /// The worlds consistent with the root.
    pub fn mass(&self) -> u64 {
        deals(&self.start.may, &self.start.cap)
    }

    /// The viewer's legal tiles at the root, as bits.
    pub fn menu(&self) -> u32 {
        self.legal(self.start.hand, &self.start)
    }

    /// Every legal tile's exact value, on `threads` threads, with a table of `2^log2` states
    /// (24 bytes each). Refused past about `budget` information states.
    pub fn solve(&self, threads: usize, log2: u32, budget: u64) -> Result<Exact> {
        self.solve_among(self.menu(), threads, log2, budget)
    }

    /// [`Solver::solve`] for the legal tiles in `tiles` (bits) alone: a long root spans several
    /// runs. The choice is then among those tiles.
    pub fn solve_among(&self, tiles: u32, threads: usize, log2: u32, budget: u64) -> Result<Exact> {
        if tiles == 0 || tiles & !self.menu() != 0 {
            return Err(error("the tiles to solve are some of the legal ones"));
        }
        let menu: Vec<u8> = bits(tiles).collect();
        let parts = menu.iter().enumerate().flat_map(|(i, t)| self.parts(i, *t)).collect();
        self.solve_parts(&menu, parts, self.mass(), (threads, log2, budget))
    }

    /// Share `share.0` of the `share.1` shares a legal tile splits into: its value within the share,
    /// out of the share's own mass. Values and masses over the shares add up to the whole tile's, so
    /// one long tile spans several runs. The same share always holds the same parts.
    pub fn solve_share(
        &self,
        tile: Domino,
        share: (usize, usize),
        threads: usize,
        log2: u32,
        budget: u64,
    ) -> Result<Exact> {
        let t = tile.index() as u8;
        if self.menu() & (1 << t) == 0 {
            return Err(error("the tile to solve is a legal one"));
        }
        if share.0 >= share.1 {
            return Err(error("a share is one of the shares"));
        }
        let mut parts = self.parts(0, t);
        // The parts run from light to heavy, so every share gets some of each.
        parts.sort_by_key(|p| p.2);
        let parts: Vec<_> = parts.into_iter().skip(share.0).step_by(share.1).collect();
        let mass = parts.iter().map(|p| p.2).sum();
        self.solve_parts(&[t], parts, mass, (threads, log2, budget))
    }

    /// The parts of the belief at the viewer's next turn after root tile `t`, the `i`th of those
    /// being solved. The other seats' replies make them; their values add.
    fn parts(&self, i: usize, t: u8) -> Vec<(usize, St, u64)> {
        let mut parts = Vec::new();
        self.split(self.own(self.start, t), self.mass(), &mut |st, m| parts.push((i, st, m)));
        parts
    }

    /// The value of each tile of `menu`, summed over its parts, which hold `mass` worlds a tile.
    fn solve_parts(
        &self,
        menu: &[u8],
        mut parts: Vec<(usize, St, u64)>,
        mass: u64,
        (threads, log2, budget): (usize, u32, u64),
    ) -> Result<Exact> {
        let table = Table::new(log2);
        let (spent, stop) = (AtomicU64::new(0), AtomicBool::new(false));
        parts.sort_by_key(|p| p.2);
        let parts = Mutex::new(parts);
        let sums = Mutex::new((vec![0u64; menu.len()], Cost::default()));
        std::thread::scope(|scope| {
            for _ in 0..threads.max(1) {
                scope.spawn(|| {
                    let cost = Cost::default();
                    let mut run = Run {
                        table: &table,
                        spent: &spent,
                        stop: &stop,
                        budget,
                        cost,
                        parts: Vec::new(),
                        good: [[u8::MAX; 4]; 8],
                    };
                    let mut local = vec![0u64; menu.len()];
                    loop {
                        let Some((i, st, m)) = parts.lock().expect("the parts are unpoisoned").pop() else { break };
                        local[i] += self.value(&st, m, None, &mut run);
                    }
                    let mut s = sums.lock().expect("the sums are unpoisoned");
                    s.0.iter_mut().zip(local).for_each(|(a, b)| *a += b);
                    s.1.nodes += run.cost.nodes;
                    s.1.hits += run.cost.hits;
                });
            }
        });
        let (sums, cost) = sums.into_inner().expect("the sums are unpoisoned");
        if stop.load(Ordering::Relaxed) {
            return Err(error(format!("refused: past {budget} information states")));
        }
        let actions =
            menu.iter().zip(sums).map(|(t, v)| (Domino::from_index(usize::from(*t)).expect("a tile"), v)).collect();
        Ok(Exact { actions, mass, cost })
    }

    #[inline]
    fn actor(&self, st: &St) -> usize {
        usize::from(st.leader + st.n) % 4
    }

    /// Whether the viewer's side has its way, once the contract is made or set.
    #[inline]
    fn decided(&self, st: &St) -> Option<bool> {
        let mine = self.viewer % 2 == self.declaring;
        if st.banked[self.declaring] >= self.threshold {
            Some(mine)
        } else if st.banked[1 - self.declaring] > self.rules.total - self.threshold {
            Some(!mine)
        } else {
            None
        }
    }

    /// The tiles that follow the lead (all of them when leading).
    #[inline]
    fn following(&self, st: &St) -> u32 {
        self.rules.following(&st.trick[..usize::from(st.n)])
    }

    #[inline]
    fn legal(&self, hand: u32, st: &St) -> u32 {
        match hand & self.following(st) {
            0 => hand,
            f => f,
        }
    }

    /// The offset of the play now taking the trick.
    #[inline]
    fn taking(&self, st: &St) -> usize {
        self.rules.taking(&st.trick[..usize::from(st.n)])
    }

    /// The tile onto the table, and the trick settled if it is the fourth.
    #[inline]
    fn lay(&self, st: &mut St, tile: u8) {
        st.trick[usize::from(st.n)] = tile;
        st.n += 1;
        if st.n == 4 {
            let winner = (usize::from(st.leader) + self.taking(st)) % 4;
            st.banked[winner % 2] += self.rules.points(&st.trick);
            st.leader = winner as u8;
            st.n = 0;
        }
    }

    #[inline]
    fn own(&self, mut st: St, tile: u8) -> St {
        st.hand &= !(1 << tile);
        self.lay(&mut st, tile);
        st
    }

    /// A tile's place in the acting seat's order: lower is played first. A function of the
    /// trick on the table alone, which is what makes the order public. `best` is the offset of the
    /// play now taking that trick (unread when leading). The tile is the low five bits.
    #[inline]
    fn rank(&self, order: Order, st: &St, best: usize, tile: u8) -> u32 {
        let t = usize::from(tile);
        let points = u32::from(self.rules.count[t]);
        let low = u32::from(tile);
        match order {
            Order::Lowest => low,
            Order::Highest => (31 - low) << 5 | low,
            Order::Table if st.n == 0 => {
                if self.rules.double >> tile & 1 == 1 {
                    (31 - low) << 5 | low
                } else {
                    (32 + points) << 5 | low
                }
            }
            Order::Table => {
                if best + 2 == usize::from(st.n) {
                    return (10 - points) << 5 | low;
                }
                let keys = &self.rules.key[usize::from(self.rules.led[usize::from(st.trick[0])])];
                if keys[t] > keys[usize::from(st.trick[best])] {
                    u32::from(keys[t]) << 5 | low
                } else {
                    1 << 16 | points << 5 | low
                }
            }
        }
    }

    /// Every tile the acting seat's order can play in some world of the belief, with the
    /// belief after it. States no deal reaches may be among them, with mass zero.
    #[inline]
    fn replies(&self, st: &St, mut f: impl FnMut(u8, St)) {
        self.plays(st, |t, left| f(t, self.played(st, t, left)));
    }

    /// The belief after the acting seat plays `tile` and may still hold `left`.
    #[inline]
    fn played(&self, st: &St, tile: u8, left: u32) -> St {
        let slot = self.slot[self.actor(st)];
        let mut next = *st;
        (next.may, next.cap) = after(st, slot, tile, left);
        self.lay(&mut next, tile);
        next
    }

    /// The tiles of [`Solver::replies`], each with what the seat may still hold after it.
    #[inline]
    fn plays(&self, st: &St, mut f: impl FnMut(u8, u32)) {
        let seat = self.actor(st);
        let (slot, order) = (self.slot[seat], self.orders[seat]);
        let follow = self.following(st);
        let best = if st.n == 0 { 0 } else { self.taking(st) };
        let mut left = st.may[slot];
        let mut ranks = [0u32; 21];
        // It follows if it can; only a seat with none of the suit plays from the rest.
        for part in [left & follow, left & !follow] {
            let mut n = 0;
            for t in bits(part) {
                ranks[n] = self.rank(order, st, best, t);
                n += 1;
            }
            if !matches!(order, Order::Lowest) {
                ranks[..n].sort_unstable();
            }
            for r in &ranks[..n] {
                // It holds `t` and none ranked before it.
                if left.count_ones() < u32::from(st.cap[slot]) {
                    return;
                }
                let t = (r & 31) as u8;
                left &= !(1 << t);
                f(t, left);
            }
        }
    }

    /// The other seats' plays from `st` until the viewer's turn, a finished trick or the
    /// contract's end, as disjoint parts of the belief.
    fn split(&self, st: St, mass: u64, f: &mut impl FnMut(St, u64)) {
        if self.decided(&st).is_some() || self.actor(&st) == self.viewer {
            return f(st, mass);
        }
        self.replies(&st, |_, next| {
            let m = deals(&next.may, &next.cap);
            if m > 0 {
                self.split(next, m, f);
            }
        });
    }

    /// The whole state between tricks: each tile's nibble (gone, the viewer's, or the slots
    /// that may hold it), the leader, the declarers' points. The defenders' points and the
    /// hand sizes follow from these.
    #[inline]
    fn key(&self, st: &St) -> [u64; 2] {
        let half = |shift: u32| {
            spread(st.may[0] >> shift)
                | spread(st.may[1] >> shift) << 1
                | spread(st.may[2] >> shift) << 2
                | spread(st.hand >> shift) << 3
        };
        [half(0) | u64::from(st.leader) << 56, half(14) | u64::from(st.banked[self.declaring]) << 56]
    }

    /// The viewer's best count of won worlds from `st`, whose belief holds `mass` worlds.
    /// Exact when it is above `floor` (always, when there is none); otherwise some upper
    /// bound that is at most `floor`.
    fn value(&self, st: &St, mass: u64, floor: Option<u64>, run: &mut Run) -> u64 {
        if let Some(won) = self.decided(st) {
            return if won { mass } else { 0 };
        }
        if floor.is_some_and(|f| mass <= f) {
            return mass;
        }
        run.cost.nodes += 1;
        if run.cost.nodes.is_multiple_of(1 << 16)
            && run.spent.fetch_add(1 << 16, Ordering::Relaxed) + (1 << 16) > run.budget
        {
            run.stop.store(true, Ordering::Relaxed);
        }
        if run.stop.load(Ordering::Relaxed) {
            return 0;
        }
        if mass == 1 {
            let mut st = *st;
            tighten(&mut st.may, &st.cap);
            return u64::from(self.known(st));
        }
        if st.n == 0 && st.hand.count_ones() == 1 {
            return self.last(st);
        }
        // Worth remembering with at least two tricks to go.
        let mut st = *st;
        let mut key = None;
        if st.n == 0 && st.hand.count_ones() >= 2 {
            tighten(&mut st.may, &st.cap);
            let k = self.key(&st);
            if let Some((v, exact)) = run.table.get(k)
                && (exact || floor.is_some_and(|f| v <= f))
            {
                run.cost.hits += 1;
                return v;
            }
            key = Some(k);
        }
        let v = if self.actor(&st) == self.viewer {
            self.choose(&st, mass, floor, run)
        } else {
            self.sum(&st, mass, floor, run)
        };
        if let Some(k) = key
            && !run.stop.load(Ordering::Relaxed)
        {
            run.table.put(k, v, floor.is_none_or(|f| v > f), mass);
        }
        v
    }

    /// One deal left, so each mask is that seat's hand: the other seats' plays are forced, and the
    /// viewer looks for any line that has its way. It could tell this deal from every other, so no
    /// choice is made with knowledge it lacks.
    fn known(&self, mut st: St) -> bool {
        loop {
            if let Some(won) = self.decided(&st) {
                return won;
            }
            let seat = self.actor(&st);
            if seat == self.viewer {
                return bits(self.legal(st.hand, &st)).any(|t| self.known(self.own(st, t)));
            }
            let slot = self.slot[seat];
            let best = if st.n == 0 { 0 } else { self.taking(&st) };
            let first = bits(self.legal(st.may[slot], &st)).map(|t| self.rank(self.orders[seat], &st, best, t)).min();
            let tile = (first.expect("an open contract has tiles left") & 31) as u8;
            st.may[slot] &= !(1 << tile);
            self.lay(&mut st, tile);
        }
    }

    /// The last trick, every seat down to one tile. No order is asked. The contract is still open,
    /// and all the points left lie in this trick, so whichever side takes it has its way: the
    /// value is the count of deals (six at most) in which that is the viewer's.
    fn last(&self, st: &St) -> u64 {
        let leader = usize::from(st.leader);
        let mut tiles = [0u8; 4];
        tiles[self.viewer] = st.hand.trailing_zeros() as u8;
        let [a, b, c] = self.seats;
        let mut won = 0;
        for x in bits(st.may[0]) {
            for y in bits(st.may[1] & !(1 << x)) {
                for z in bits(st.may[2] & !(1 << x | 1 << y)) {
                    (tiles[a], tiles[b], tiles[c]) = (x, y, z);
                    let trick: [u8; 4] = core::array::from_fn(|i| tiles[(leader + i) % 4]);
                    won += u64::from((leader + self.rules.taking(&trick)) % 2 == self.viewer % 2);
                }
            }
        }
        won
    }

    /// The viewer's node: one tile for every world it cannot tell apart.
    fn choose(&self, st: &St, mass: u64, floor: Option<u64>, run: &mut Run) -> u64 {
        let mut tiles = [(0u32, 0u8); 7];
        let mut n = 0;
        let (held, place) = (st.hand.count_ones() as usize, usize::from(st.n));
        let good = run.good[held][place];
        for t in bits(self.legal(st.hand, st)) {
            tiles[n] = (if t == good { u32::MAX } else { self.promise(st, t) }, t);
            n += 1;
        }
        tiles[..n].sort_unstable_by(|a, b| b.cmp(a));
        let (mut best, mut bound, mut top) = (floor, 0, 0);
        for &(_, t) in &tiles[..n] {
            let v = self.value(&self.own(*st, t), mass, best, run);
            if best.is_none_or(|b| v > b) {
                best = Some(v);
                top = t;
                if v == mass {
                    break;
                }
            }
            bound = bound.max(v);
        }
        if best > floor {
            run.good[held][place] = top;
            best.expect("above the floor")
        } else {
            bound
        }
    }

    /// Which tile to try first. It orders the search and changes no value.
    #[inline]
    fn promise(&self, st: &St, tile: u8) -> u32 {
        if st.n == 0 {
            return u32::from(self.rules.strength(tile, tile));
        }
        let best = self.taking(st);
        let points = u32::from(self.rules.count[usize::from(tile)]);
        let strength = self.rules.strength(st.trick[0], tile);
        if strength > self.rules.strength(st.trick[0], st.trick[best]) {
            // Taking it: with the count first when nobody is left to beat it.
            1000 + if st.n == 3 { points } else { u32::from(strength) }
        } else if best + 2 == usize::from(st.n) {
            // Partner has it: feed him; last to play, that is as good as taking it.
            if st.n == 3 { 1000 + points } else { 500 + points }
        } else {
            100 - points
        }
    }

    /// Another seat's node: its order plays one tile in each world, so the parts add.
    fn sum(&self, st: &St, mass: u64, floor: Option<u64>, run: &mut Run) -> u64 {
        let slot = self.slot[self.actor(st)];
        let from = run.parts.len();
        self.plays(st, |t, left| {
            let (may, cap) = after(st, slot, t, left);
            let m = deals(&may, &cap);
            if m > 0 {
                run.parts.push((m, left, t));
            }
        });
        let to = run.parts.len();
        debug_assert_eq!(run.parts[from..].iter().map(|p| p.0).sum::<u64>(), mass, "a seat's plays part the belief");
        // The heavy parts first: they say soonest that the floor is out of reach.
        run.parts[from..].sort_unstable_by_key(|p| std::cmp::Reverse(p.0));
        let (mut won, mut rest) = (0, mass);
        for i in from..to {
            let (m, left, t) = run.parts[i];
            rest -= m;
            // Above the floor only if this part wins more than the floor less everything else.
            let need = floor.and_then(|f| f.checked_sub(won + rest));
            won += self.value(&self.played(st, t, left), m, need, run);
            if floor.is_some_and(|f| won + rest <= f) {
                break;
            }
        }
        run.parts.truncate(from);
        won + rest
    }

    /// The hidden seats, by slot, and what each may hold at the root.
    pub fn belief(&self) -> [(usize, u32); HIDDEN_SEATS] {
        core::array::from_fn(|i| (self.seats[i], self.start.may[i]))
    }
}
