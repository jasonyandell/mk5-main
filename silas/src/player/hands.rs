// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The exact player when each other seat plays a rule that *reads its own hand*: a net, the
//! book's policies, anything that answers "what would you do here?" with one tile
//! ([`Reader`]).
//!
//! **The belief is three lists.** A seat's play depends on its own hand and what the table
//! has seen, never on another hidden hand. So seeing seat `s` play `t` strikes from the
//! possible hands of `s` alone those that would have played something else. Whatever has been
//! played, the exact posterior is "every way to pick one hand from each of three lists, no
//! tile shared", all equally likely. The rule is asked once for each hand on a list, never
//! once for each deal: 3,003 hands stand for 756,756 deals with five tricks to go.
//! [`super::orders`] is the special case where a list is always a mask of tiles.
//!
//! After every play the lists are joined: the mass is the count of disjoint triples, and a
//! hand in no triple is dropped, so equal beliefs have equal lists. When the reader promises
//! that the order of past play does not matter to it ([`Reader::reads_record`]), histories that
//! arrive at one state are solved once, with the whole state as the key and no hash trusted.
//!
//! The value is the information-state optimum: a sum over what the viewer cannot tell
//! apart, then a maximum over its own tiles. STRATEGY-FUSION FENCE: a deal is only ever
//! counted, never looked into. The one cut is that no more deals can be won than there are.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use super::orders::{Cost, Exact, Rules, bits};
use super::{Law, Root, SeatModel};
use crate::auction::Auction;
use crate::frame::{Frame, HIDDEN_SEATS};
use crate::nouns::{Domino, DominoSet, Seat};
use crate::physics::Physics;
use crate::{Error, Result, error};

/// What the whole table can see, less the order in which past tricks were played.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Public {
    /// Every tile played, the open trick's included, as bits.
    pub played: u32,
    /// The open trick; places from `n` on are zero.
    pub trick: [u8; 4],
    pub n: u8,
    pub leader: u8,
    pub banked: [u8; 2],
    /// By seat: the tiles of every suit it has failed to follow.
    pub lacks: [u32; Seat::COUNT],
}

impl Public {
    /// The seat to play.
    #[inline]
    pub fn actor(&self) -> usize {
        usize::from(self.leader + self.n) % Seat::COUNT
    }

    /// The open trick.
    #[inline]
    pub fn down(&self) -> &[u8] {
        &self.trick[..usize::from(self.n)]
    }

    #[inline]
    pub(super) fn play(&mut self, rules: &Rules, tile: u8) {
        let following = rules.following(self.down());
        if following >> tile & 1 == 0 {
            self.lacks[self.actor()] |= following;
        }
        self.played |= 1 << tile;
        self.trick[usize::from(self.n)] = tile;
        self.n += 1;
        if self.n == 4 {
            let winner = (usize::from(self.leader) + rules.taking(&self.trick)) % Seat::COUNT;
            self.banked[winner % 2] += rules.points(&self.trick);
            *self = Public { trick: [0; 4], n: 0, leader: winner as u8, ..*self };
        }
    }
}

/// How the other seats play: one tile for each hand a seat may hold.
pub trait Reader: Sync {
    /// Whether [`Reader::act`] uses `record`. When it does not, it is given an empty one, and
    /// histories with the same [`Public`] and the same possible hands are solved once.
    fn reads_record(&self) -> bool;

    /// Pushes, for each of `hands` (tiles still held, as bits, each with a choice of legal
    /// tiles), the tile the seat to play, [`Public::actor`], plays from it. `record` is every
    /// play so far, seat and tile.
    fn act(&self, table: &Public, record: &[(u8, u8)], hands: &[u32], tiles: &mut Vec<u8>) -> Result<()>;
}

/// One [`SeatModel`] a seat, each deterministic at every hand it is asked about.
pub struct Models {
    pub seats: [SeatModel; Seat::COUNT],
    pub auction: Auction,
    pub physics: Physics,
}

impl Models {
    /// Whether any seat's play may depend on the record's order.
    pub(super) fn read_record(&self) -> bool {
        self.seats.iter().any(SeatModel::uses_frame)
    }

    /// Each hand's exact law at `table`, in the order of `hands`.
    pub(super) fn laws(&self, table: &Public, record: &[(u8, u8)], hands: &[u32]) -> Result<Vec<Law>> {
        let seat = table.actor();
        let model = &self.seats[seat];
        let lead = table.down().first().map(|t| Domino::ALL[usize::from(*t)]);
        let plays: Vec<Domino> = record.iter().map(|p| Domino::ALL[usize::from(p.1)]).collect();
        let gone = record.iter().filter(|p| usize::from(p.0) == seat).fold(0u32, |m, p| m | 1 << p.1);
        let set = |bits| DominoSet::from_bits(bits).expect("a hand is a set of tiles");
        let law = |hand: &u32| {
            if !model.uses_frame() {
                return Ok(model.law_hand(&self.physics, set(*hand), lead));
            }
            let (auction, physics) = (self.auction.clone(), self.physics.clone());
            model.law_at(&Frame::new(auction, physics, Seat::ALL[seat], set(hand | gone), plays.clone())?)
        };
        hands.iter().map(law).collect()
    }
}

impl Reader for Models {
    fn reads_record(&self) -> bool {
        self.read_record()
    }

    fn act(&self, table: &Public, record: &[(u8, u8)], hands: &[u32], tiles: &mut Vec<u8>) -> Result<()> {
        for law in self.laws(table, record, hands)? {
            let [(tile, _)] = law.as_slice() else {
                let name = self.seats[table.actor()].name();
                return Err(error(format!("{name} mixes its plays; a list of hands holds one play each")));
            };
            tiles.push(tile.index() as u8);
        }
        Ok(())
    }
}

/// An information state: the public table, the viewer's hand, and where each hidden seat's
/// possible hands lie in the worker's stack of lists (start and length, by slot).
#[derive(Clone, Copy)]
struct Node {
    table: Public,
    hand: u32,
    lists: [(usize, usize); HIDDEN_SEATS],
}

/// Part of the belief at the viewer's next turn, with its own copy of the lists.
struct Part {
    root: usize,
    node: Node,
    lists: Vec<u32>,
    record: Vec<(u8, u8)>,
    mass: u64,
}

/// A tile laid and answered ([`Solver::open_lead`]): the belief at the viewer's next turn, in parts.
pub struct Opened {
    menu: Vec<u8>,
    parts: Vec<Part>,
    cost: Cost,
}

const SHARDS: usize = 256;

/// Solved states, keyed by the state itself: a value, and whether it is exact or an upper bound.
type Shard = HashMap<Box<[u32]>, (u64, bool)>;

struct Memo {
    shards: Vec<Mutex<Shard>>,
    /// Words of keys still allowed.
    room: AtomicUsize,
}

/// A worker: its stack of lists, the record at its node, its scratch.
struct Run<'a> {
    memo: &'a Memo,
    spent: &'a AtomicU64,
    stop: &'a AtomicBool,
    budget: u64,
    cost: Cost,
    failed: Option<Error>,
    stack: Vec<u32>,
    record: Vec<(u8, u8)>,
    asked: Vec<u32>,
    said: Vec<u8>,
    seen: [Vec<bool>; HIDDEN_SEATS],
}

impl<'a> Run<'a> {
    fn new(memo: &'a Memo, spent: &'a AtomicU64, stop: &'a AtomicBool, budget: u64) -> Run<'a> {
        Run {
            memo,
            spent,
            stop,
            budget,
            cost: Cost::default(),
            failed: None,
            stack: Vec::new(),
            record: Vec::new(),
            asked: Vec::new(),
            said: Vec::new(),
            seen: Default::default(),
        }
    }

    /// Counts a state entered; false when the solve is to stop.
    #[inline]
    fn enter(&mut self) -> bool {
        self.cost.nodes += 1;
        if self.cost.nodes.is_multiple_of(1 << 10)
            && self.spent.fetch_add(1 << 10, Ordering::Relaxed) + (1 << 10) > self.budget
        {
            self.stop.store(true, Ordering::Relaxed);
        }
        !self.stop.load(Ordering::Relaxed)
    }

    fn fail(&mut self, e: Error) {
        self.failed.get_or_insert(e);
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Remembers a solved state, while there is room and the solve has not been stopped.
    fn keep(&self, shard: usize, key: Box<[u32]>, value: u64, exact: bool) {
        let fits = |r: usize| r.checked_sub(key.len());
        if !self.stop.load(Ordering::Relaxed)
            && self.memo.room.fetch_update(Ordering::Relaxed, Ordering::Relaxed, fits).is_ok()
        {
            self.memo.shards[shard].lock().expect("the memo is unpoisoned").insert(key, (value, exact));
        }
    }
}

/// Calls `each` with the places of every three hands, one from each ascending list, that share no tile and
/// make up `pool`. A list's hands are all of one size; the lists come shortest first.
pub(super) fn triples<T>(
    [la, lb, lc]: [&[T]; HIDDEN_SEATS],
    pool: u32,
    hand: impl Fn(&T) -> u32,
    mut each: impl FnMut(usize, usize, usize),
) {
    // Every split of what the first hand leaves is a possible second hand
    // and its unique complement. Avoid building indexes for short lists.
    let b_size = lb.first().map_or(0, |h| hand(h).count_ones());
    let remaining = b_size + lc.first().map_or(0, |h| hand(h).count_ones());
    let count = (1..=b_size).fold(1, |ways, k| ways * (remaining + 1 - k) / k);
    if !la.is_empty() && (count as usize) < lb.len() {
        let splits = subsets((1 << remaining) - 1, b_size as usize);
        // Pack the pool (at most 21 tiles) so each lookup fits in 2^21 entries.
        let pack = |hand: u32| bits(pool).enumerate().fold(0u32, |mask, (i, t)| mask | ((hand >> t & 1) << i));
        let index = |hands: &[T]| {
            let mut at = vec![u32::MAX; 1 << pool.count_ones()];
            for (i, h) in hands.iter().enumerate() {
                at[pack(hand(h)) as usize] = i as u32;
            }
            at
        };
        let (second, third) = (index(lb), index(lc));
        let all = (1 << pool.count_ones()) - 1;
        for (i, x) in la.iter().enumerate() {
            let rest = all ^ pack(hand(x));
            // Spread each half of a split through at most seven positions.
            let mut positions = bits(rest).map(|t| 1 << t);
            let mut low = [0u32; 128];
            let mut high = [0u32; 128];
            for table in [&mut low, &mut high] {
                for (shift, tile) in positions.by_ref().take(7).enumerate() {
                    let width = 1 << shift;
                    for k in 0..width {
                        table[width + k] = table[k] | tile;
                    }
                }
            }
            for &split in &splits {
                let y = low[(split & 127) as usize] | high[(split >> 7) as usize];
                let j = second[y as usize];
                let k = third[(rest ^ y) as usize];
                if j != u32::MAX && k != u32::MAX {
                    each(i, j as usize, k as usize);
                }
            }
        }
    } else {
        for (i, x) in la.iter().enumerate() {
            let x = hand(x);
            for (j, y) in lb.iter().enumerate() {
                let y = hand(y);
                if x & y == 0
                    && let Ok(k) = lc.binary_search_by_key(&(pool & !(x | y)), &hand)
                {
                    each(i, j, k);
                }
            }
        }
    }
}

/// Counts the ways to deal `pool` as one hand from each ascending list, and drops from each
/// list the hands in none of them.
fn join(
    stack: &mut Vec<u32>,
    lists: &mut [(usize, usize); HIDDEN_SEATS],
    pool: u32,
    seen: &mut [Vec<bool>; HIDDEN_SEATS],
) -> u64 {
    let mut by_size = [0, 1, 2];
    by_size.sort_unstable_by_key(|i| lists[*i].1);
    let [a, b, c] = by_size;
    for i in by_size {
        seen[i].clear();
        seen[i].resize(lists[i].1, false);
    }
    let list = |i: usize| &stack[lists[i].0..lists[i].0 + lists[i].1];
    let mut mass = 0;
    triples(
        [list(a), list(b), list(c)],
        pool,
        |h| *h,
        |i, j, k| {
            mass += 1;
            seen[a][i] = true;
            seen[b][j] = true;
            seen[c][k] = true;
        },
    );
    // The three lists end the stack, so each may close up in place.
    let mut end = lists[0].0;
    for i in 0..HIDDEN_SEATS {
        let (from, n) = lists[i];
        let start = end;
        for j in 0..n {
            if seen[i][j] {
                stack[end] = stack[from + j];
                end += 1;
            }
        }
        lists[i] = (start, end - start);
    }
    stack.truncate(end);
    mass
}

/// Every set of `n` of the tiles of `from`, ascending as bits.
pub(super) fn subsets(from: u32, n: usize) -> Vec<u32> {
    let tiles: Vec<u32> = bits(from).map(|t| 1 << t).collect();
    fn go(tiles: &[u32], n: usize, high: u32, out: &mut Vec<u32>) {
        if n == 0 {
            return out.push(high);
        }
        for i in n - 1..tiles.len() {
            go(&tiles[..i], n - 1, high | tiles[i], out);
        }
    }
    let mut out = Vec::new();
    go(&tiles, n, 0, &mut out);
    out
}

/// One root under one reader.
pub struct Solver<'a> {
    rules: Rules,
    reader: &'a dyn Reader,
    viewer: usize,
    /// The viewer's hand and every hidden tile at the root.
    unseen: u32,
    slot: [usize; Seat::COUNT],
    declaring: usize,
    threshold: u8,
    start: Node,
    lists: Vec<u32>,
    record: Vec<(u8, u8)>,
    mass: u64,
}

impl<'a> Solver<'a> {
    /// The viewer's decision in `frame`, the other seats playing as `reader` says, the belief
    /// read as `root` says. Refused when no deal makes the record.
    pub fn new(frame: &Frame, reader: &'a dyn Reader, root: Root) -> Result<Solver<'a>> {
        if frame.next_actor() != Some(frame.viewer()) {
            return Err(error("the exact player starts at the viewer's turn"));
        }
        let rules = Rules::new(frame.physics());
        let viewer = frame.viewer().index();
        let kernel = frame.kernel();
        let mut slot = [HIDDEN_SEATS; Seat::COUNT];
        for (i, h) in kernel.hidden().iter().enumerate() {
            slot[h.seat.index()] = i;
        }
        let first = frame.history().first().map_or(frame.leader(), |p| p.0).index() as u8;
        let mut table =
            Public { played: 0, trick: [0; 4], n: 0, leader: first, banked: [0; 2], lacks: [0; Seat::COUNT] };
        let hidden = DominoSet::FULL.difference(frame.dealt()).bits();
        let every = if root == Root::Posterior { subsets(hidden, Domino::COUNT / 4) } else { Vec::new() };
        let mut hands: [Vec<u32>; HIDDEN_SEATS] = core::array::from_fn(|_| every.clone());
        let mut record = Vec::new();
        for (s, d) in frame.history() {
            assert_eq!(table.actor(), s.index(), "the record's seats are the rules' seats");
            let tile = d.index() as u8;
            if s.index() != viewer && root == Root::Posterior {
                let own = &mut hands[slot[s.index()]];
                own.retain(|h| h >> tile & 1 == 1);
                let mut said = Vec::new();
                ask(&rules, reader, &table, &record, own, &mut Vec::new(), &mut said)?;
                let mut said = said.iter();
                own.retain(|_| said.next() == Some(&tile));
                own.iter_mut().for_each(|h| *h &= !(1 << tile));
                for (i, list) in hands.iter_mut().enumerate() {
                    if i != slot[s.index()] {
                        list.retain(|h| h >> tile & 1 == 0);
                    }
                }
            }
            record.push((s.index() as u8, tile));
            table.play(&rules, tile);
        }
        if root == Root::FiberUniform {
            hands = core::array::from_fn(|i| {
                let may = kernel.allowed(frame.physics(), i).intersection(kernel.pool());
                subsets(may.bits(), kernel.hidden()[i].capacity)
            });
        }
        let (mut lists, mut at) = (Vec::new(), [(0, 0); HIDDEN_SEATS]);
        for (list, at) in hands.iter().zip(&mut at) {
            *at = (lists.len(), list.len());
            lists.extend(list);
        }
        let mass = join(&mut lists, &mut at, kernel.pool().bits(), &mut Default::default());
        if mass == 0 {
            return Err(error("the record has probability zero under this reader"));
        }
        let hand = kernel.viewer_hand().bits();
        Ok(Solver {
            rules,
            reader,
            viewer,
            unseen: kernel.pool().bits(),
            slot,
            declaring: frame.contract().declarer().team().index(),
            threshold: frame.contract().threshold() as u8,
            start: Node { table, hand, lists: at },
            lists,
            record,
            mass,
        })
    }

    /// The deals consistent with the root.
    pub fn mass(&self) -> u64 {
        self.mass
    }

    /// How many hands each hidden seat may hold at the root, by slot.
    pub fn hands(&self) -> [usize; HIDDEN_SEATS] {
        self.start.lists.map(|l| l.1)
    }

    /// The viewer's legal tiles at the root, as bits.
    pub fn menu(&self) -> u32 {
        self.legal(self.start.hand, &self.start.table)
    }

    /// Every legal tile's exact value, on `threads` threads, remembering at most `room` words
    /// (four bytes each) of solved states. Refused past about `budget` information states.
    pub fn solve(&self, threads: usize, room: usize, budget: u64) -> Result<Exact> {
        self.solve_among(self.menu(), threads, room, budget)
    }

    /// [`Solver::solve`] for the legal tiles in `tiles` (bits) alone.
    pub fn solve_among(&self, tiles: u32, threads: usize, room: usize, budget: u64) -> Result<Exact> {
        if tiles == 0 || tiles & !self.menu() != 0 {
            return Err(error("the tiles to solve are some of the legal ones"));
        }
        let menu: Vec<u8> = bits(tiles).collect();
        let opened = self.open(&menu)?;
        self.solve_parts(&menu, opened.parts.iter().collect(), opened.cost, threads, room, budget)
    }

    /// Lays `tile` and lets the other seats answer, up to the viewer's next turn. A long solve opens a
    /// lead once and takes it in shares ([`Solver::solve_share`]).
    pub fn open_lead(&self, tile: Domino) -> Result<Opened> {
        if self.menu() >> tile.index() & 1 == 0 {
            return Err(error("the tile to open with is a legal one"));
        }
        self.open(&[tile.index() as u8])
    }

    /// Share `share.0` of the `share.1` shares an opened lead splits into: the deals won in it,
    /// out of the share's own mass. A share is some of the parts of the belief at the viewer's next turn,
    /// where each part is solved alone, so wins and masses over the shares add up to the whole solve's.
    /// The same share always holds the same parts. Its cost leaves out the opening.
    pub fn solve_share(
        &self,
        lead: &Opened,
        share: (usize, usize),
        threads: usize,
        room: usize,
        budget: u64,
    ) -> Result<Exact> {
        if share.0 >= share.1 {
            return Err(error("a share is one of the shares"));
        }
        // The parts run from light to heavy, so every share gets some of each.
        let parts: Vec<&Part> = lead.parts.iter().skip(share.0).step_by(share.1).collect();
        self.solve_parts(&lead.menu, parts, Cost::default(), threads, room, budget)
    }

    /// The parts after each tile of `menu`, light to heavy, always in the same order.
    fn open(&self, menu: &[u8]) -> Result<Opened> {
        let memo = Memo { shards: Vec::new(), room: AtomicUsize::new(0) };
        let (spent, stop) = (AtomicU64::new(0), AtomicBool::new(false));
        let mut run = Run::new(&memo, &spent, &stop, u64::MAX);
        let mut parts = Vec::new();
        for (root, t) in menu.iter().enumerate() {
            run.stack.clone_from(&self.lists);
            run.record.clone_from(&self.record);
            let node = self.own(&self.start, *t, &mut run);
            self.split(root, &node, self.mass, &mut run, &mut parts);
        }
        if let Some(e) = run.failed {
            return Err(e);
        }
        parts.sort_by_key(|p| p.mass);
        Ok(Opened { menu: menu.to_vec(), parts, cost: run.cost })
    }

    /// The wins in `parts`, by the tile of `menu` each follows, out of their mass for each tile.
    fn solve_parts(
        &self,
        menu: &[u8],
        parts: Vec<&Part>,
        opening: Cost,
        threads: usize,
        room: usize,
        budget: u64,
    ) -> Result<Exact> {
        let memo =
            Memo { shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(), room: AtomicUsize::new(room) };
        let (spent, stop) = (AtomicU64::new(0), AtomicBool::new(false));
        let mass = parts.iter().map(|p| p.mass).sum::<u64>() / menu.len() as u64;
        let parts = Mutex::new(parts);
        let done = Mutex::new((vec![0u64; menu.len()], opening, None));
        std::thread::scope(|scope| {
            for _ in 0..threads.max(1) {
                scope.spawn(|| {
                    let mut run = Run::new(&memo, &spent, &stop, budget);
                    let mut won = vec![0u64; menu.len()];
                    loop {
                        let Some(p) = parts.lock().expect("the parts are unpoisoned").pop() else { break };
                        run.stack.clone_from(&p.lists);
                        run.record.clone_from(&p.record);
                        won[p.root] += self.value(&p.node, p.mass, None, &mut run);
                    }
                    let mut d = done.lock().expect("the sums are unpoisoned");
                    d.0.iter_mut().zip(won).for_each(|(a, b)| *a += b);
                    d.1.nodes += run.cost.nodes;
                    d.1.hits += run.cost.hits;
                    d.1.asked += run.cost.asked;
                    d.2 = d.2.take().or(run.failed);
                });
            }
        });
        let (won, cost, failed) = done.into_inner().expect("the sums are unpoisoned");
        if let Some(e) = failed {
            return Err(e);
        }
        if stop.load(Ordering::Relaxed) {
            return Err(error(format!("refused: past {budget} information states")));
        }
        let actions = menu.iter().zip(won).map(|(t, v)| (Domino::ALL[usize::from(*t)], v)).collect();
        Ok(Exact { actions, mass, cost })
    }

    /// Whether the viewer's side has its way, once the contract is made or set.
    #[inline]
    fn decided(&self, table: &Public) -> Option<bool> {
        let mine = self.viewer % 2 == self.declaring;
        if table.banked[self.declaring] >= self.threshold {
            Some(mine)
        } else if table.banked[1 - self.declaring] > self.rules.total - self.threshold {
            Some(!mine)
        } else {
            None
        }
    }

    #[inline]
    fn legal(&self, hand: u32, table: &Public) -> u32 {
        legal(&self.rules, hand, table)
    }

    /// The viewer's tile, laid. The lists do not change: they never held it.
    #[inline]
    fn own(&self, node: &Node, tile: u8, run: &mut Run) -> Node {
        let mut next = *node;
        next.hand &= !(1 << tile);
        run.record.push((self.viewer as u8, tile));
        next.table.play(&self.rules, tile);
        next
    }

    /// Another seat's node: for each tile it plays in some deal of the belief, the deals in
    /// which it does, and the state after. The new lists go on top of the stack.
    fn replies(&self, node: &Node, run: &mut Run) -> Vec<(u64, u8, Node)> {
        let slot = self.slot[node.table.actor()];
        let (from, n) = node.lists[slot];
        let hands = &run.stack[from..from + n];
        match ask(&self.rules, self.reader, &node.table, &run.record, hands, &mut run.asked, &mut run.said) {
            Ok(asked) => run.cost.asked += asked,
            Err(e) => {
                run.fail(e);
                return Vec::new();
            }
        }
        let mut out = Vec::new();
        for t in bits(run.said.iter().fold(0u32, |m, t| m | 1 << t)) {
            let bit = 1u32 << t;
            let mut next = *node;
            for (i, (from, n)) in node.lists.into_iter().enumerate() {
                let start = run.stack.len();
                for j in 0..n {
                    let hand = run.stack[from + j];
                    if i == slot && run.said[j] == t {
                        run.stack.push(hand & !bit);
                    } else if i != slot && hand & bit == 0 {
                        run.stack.push(hand);
                    }
                }
                next.lists[i] = (start, run.stack.len() - start);
            }
            next.table.play(&self.rules, t);
            let mass = join(&mut run.stack, &mut next.lists, self.unseen & !next.table.played, &mut run.seen);
            if mass > 0 {
                out.push((mass, t, next));
            }
        }
        out
    }

    /// The other seats' plays from `node` until the viewer's turn or the contract's end, as
    /// disjoint parts of the belief.
    fn split(&self, root: usize, node: &Node, mass: u64, run: &mut Run, parts: &mut Vec<Part>) {
        if self.decided(&node.table).is_some() || node.table.actor() == self.viewer {
            let (mut lists, mut own) = (Vec::new(), *node);
            for (from, n) in &mut own.lists {
                let start = lists.len();
                lists.extend(&run.stack[*from..*from + *n]);
                *from = start;
            }
            return parts.push(Part { root, node: own, lists, record: run.record.clone(), mass });
        }
        let actor = node.table.actor() as u8;
        for (m, t, next) in self.replies(node, run) {
            run.record.push((actor, t));
            self.split(root, &next, m, run, parts);
            run.record.pop();
        }
    }

    /// The whole state between tricks. The viewer's hand is its deal less the tiles played, and
    /// one side's points give the other's: the tiles played fix the sum.
    fn key(&self, node: &Node, run: &Run) -> Box<[u32]> {
        let mut key = Vec::with_capacity(8 + node.lists.iter().map(|l| l.1).sum::<usize>());
        self.open_key(&node.table, [node.lists[0].1 as u32, node.lists[1].1 as u32], &mut key);
        for (from, n) in node.lists {
            key.extend(&run.stack[from..from + n]);
        }
        key.into()
    }

    /// The part of a key before the lists: the table between tricks, and two lists' lengths.
    #[inline]
    fn open_key(&self, t: &Public, lengths: [u32; 2], key: &mut Vec<u32>) {
        key.push(t.played | u32::from(t.leader) << 28);
        key.push(u32::from(t.banked[0]));
        key.extend(t.lacks);
        key.extend(lengths);
    }

    /// The viewer's best count of won deals from `node`, whose belief holds `mass` deals.
    /// Exact when it is above `floor` (always, when there is none); otherwise some upper bound
    /// that is at most `floor`.
    fn value(&self, node: &Node, mass: u64, floor: Option<u64>, run: &mut Run) -> u64 {
        if let Some(won) = self.decided(&node.table) {
            return if won { mass } else { 0 };
        }
        if floor.is_some_and(|f| mass <= f) {
            return mass;
        }
        if mass == 1 {
            // The join has left one hand on each list.
            let hidden = node.lists.map(|(from, _)| run.stack[from]);
            return u64::from(self.lone(&node.table, node.hand, hidden, run));
        }
        if !run.enter() {
            return 0;
        }
        // Worth remembering with at least two tricks to go.
        let mut key = None;
        if node.table.n == 0 && node.hand.count_ones() >= 2 && !self.reader.reads_record() {
            let k = self.key(node, run);
            let shard = shard(&k);
            let found = run.memo.shards[shard].lock().expect("the memo is unpoisoned").get(&k).copied();
            if let Some((v, exact)) = found
                && (exact || floor.is_some_and(|f| v <= f))
            {
                run.cost.hits += 1;
                return v;
            }
            key = Some((shard, k));
        }
        let stack = run.stack.len();
        let v = if node.table.actor() == self.viewer {
            self.choose(node, mass, floor, run)
        } else {
            self.sum(node, mass, floor, run)
        };
        run.stack.truncate(stack);
        if let Some((shard, k)) = key {
            run.keep(shard, k, v, floor.is_none_or(|f| v > f));
        }
        v
    }

    /// Whether the viewer's side has its way when one deal is left: the viewer knows it, from what
    /// it has seen, and every other seat's tile is settled. The search [`Solver::value`] makes,
    /// without lists; the two share the memory.
    fn lone(&self, table: &Public, hand: u32, hidden: [u32; HIDDEN_SEATS], run: &mut Run) -> bool {
        if let Some(won) = self.decided(table) {
            return won;
        }
        if !run.enter() {
            return false;
        }
        let mut key = None;
        // Closer to the end, solving again is cheaper than looking up.
        if table.n == 0 && hand.count_ones() >= 3 && !self.reader.reads_record() {
            let mut k = Vec::with_capacity(8 + HIDDEN_SEATS);
            self.open_key(table, [1, 1], &mut k);
            k.extend(hidden);
            let (shard, k) = (shard(&k), k.into_boxed_slice());
            if let Some((v, _)) = run.memo.shards[shard].lock().expect("the memo is unpoisoned").get(&k) {
                run.cost.hits += 1;
                return *v == 1;
            }
            key = Some((shard, k));
        }
        let actor = table.actor();
        let menu = if actor == self.viewer {
            self.ranked(hand, table)
        } else {
            let own = hidden[self.slot[actor]];
            match ask(&self.rules, self.reader, table, &run.record, &[own], &mut run.asked, &mut run.said) {
                Ok(asked) => run.cost.asked += asked,
                Err(e) => {
                    run.fail(e);
                    return false;
                }
            }
            vec![run.said[0]]
        };
        let won = menu.into_iter().any(|t| {
            let (mut next, mut own, mut others) = (*table, hand, hidden);
            next.play(&self.rules, t);
            if actor == self.viewer {
                own &= !(1 << t);
            } else {
                others[self.slot[actor]] &= !(1 << t);
            }
            run.record.push((actor as u8, t));
            let won = self.lone(&next, own, others, run);
            run.record.pop();
            won
        });
        if let Some((shard, k)) = key {
            run.keep(shard, k, u64::from(won), true);
        }
        won
    }

    /// The viewer's legal tiles, the strongest first. It orders the search and changes no value.
    fn ranked(&self, hand: u32, table: &Public) -> Vec<u8> {
        let mut tiles: Vec<u8> = bits(self.legal(hand, table)).collect();
        let strength = |t: u8| self.rules.strength(table.down().first().copied().unwrap_or(t), t);
        tiles.sort_unstable_by_key(|t| std::cmp::Reverse((strength(*t), *t)));
        tiles
    }

    /// The viewer's node: one tile for every deal it cannot tell apart.
    fn choose(&self, node: &Node, mass: u64, floor: Option<u64>, run: &mut Run) -> u64 {
        let (mut best, mut bound) = (floor, 0);
        for t in self.ranked(node.hand, &node.table) {
            let next = self.own(node, t, run);
            let v = self.value(&next, mass, best, run);
            run.record.pop();
            if best.is_none_or(|b| v > b) {
                best = Some(v);
                if v == mass {
                    break;
                }
            }
            bound = bound.max(v);
        }
        if best > floor { best.expect("above the floor") } else { bound }
    }

    /// Another seat's node: it plays one tile in each deal, so the parts add.
    fn sum(&self, node: &Node, mass: u64, floor: Option<u64>, run: &mut Run) -> u64 {
        let actor = node.table.actor() as u8;
        let mut parts = self.replies(node, run);
        debug_assert!(
            run.stop.load(Ordering::Relaxed) || parts.iter().map(|p| p.0).sum::<u64>() == mass,
            "a seat's plays part the belief"
        );
        // The heavy parts first: they say soonest that the floor is out of reach.
        parts.sort_unstable_by_key(|p| std::cmp::Reverse(p.0));
        let (mut won, mut rest) = (0, mass);
        for (m, t, next) in &parts {
            rest -= m;
            // Above the floor only if this part wins more than the floor less everything else.
            let need = floor.and_then(|f| f.checked_sub(won + rest));
            run.record.push((actor, *t));
            won += self.value(next, *m, need, run);
            run.record.pop();
            if floor.is_some_and(|f| won + rest <= f) {
                return won + rest;
            }
        }
        won
    }
}

#[inline]
pub(super) fn legal(rules: &Rules, hand: u32, table: &Public) -> u32 {
    match hand & rules.following(table.down()) {
        0 => hand,
        f => f,
    }
}

/// What the seat to play lays from each of `hands`, into `said`. The reader is asked only
/// where there is a choice, and held to the legal tiles. Returns how many hands it was asked.
fn ask(
    rules: &Rules,
    reader: &dyn Reader,
    table: &Public,
    record: &[(u8, u8)],
    hands: &[u32],
    asked: &mut Vec<u32>,
    said: &mut Vec<u8>,
) -> Result<u64> {
    asked.clear();
    asked.extend(hands.iter().filter(|h| !legal(rules, **h, table).is_power_of_two()));
    said.clear();
    let record = if reader.reads_record() { record } else { &[] };
    if !asked.is_empty() {
        reader.act(table, record, asked, said)?;
    }
    if said.len() != asked.len()
        || said
            .iter()
            .zip(asked.iter())
            .any(|(t, h)| legal(rules, *h, table).checked_shr(u32::from(*t)).is_none_or(|l| l & 1 == 0))
    {
        return Err(error("a reader answers each hand with one of its legal tiles"));
    }
    if asked.len() < hands.len() {
        // Open the answers out over the forced hands, from the back.
        let mut from = said.len();
        said.resize(hands.len(), 0);
        for (i, h) in hands.iter().enumerate().rev() {
            let l = legal(rules, *h, table);
            said[i] = if l.is_power_of_two() {
                l.trailing_zeros() as u8
            } else {
                from -= 1;
                said[from]
            };
        }
    }
    Ok(asked.len() as u64)
}

fn shard(key: &[u32]) -> usize {
    let h = key.iter().fold(0u64, |h, w| (h ^ u64::from(*w)).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23));
    (h >> 32) as usize % SHARDS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_join(pool: u32, hands: [Vec<u32>; 3], mass: u64, flags: [Vec<bool>; 3]) {
        let mut stack = vec![u32::MAX];
        let mut lists = core::array::from_fn(|i| {
            let start = stack.len();
            stack.extend_from_slice(&hands[i]);
            (start, hands[i].len())
        });
        let mut seen = Default::default();
        assert_eq!(join(&mut stack, &mut lists, pool, &mut seen), mass);
        assert_eq!(seen, flags);
        let mut end = 1;
        for i in 0..3 {
            let kept: Vec<_> = hands[i].iter().zip(&flags[i]).filter_map(|(&h, &ok)| ok.then_some(h)).collect();
            assert_eq!(lists[i], (end, kept.len()));
            assert_eq!(stack[end..end + kept.len()], kept);
            end += kept.len();
        }
        assert_eq!(stack.len(), end);
        assert_eq!(stack[0], u32::MAX);
    }

    #[test]
    fn sparse_and_dense_joins_match_triples() {
        let pool = 0b10110101 | (1 << 27);
        let pairs = subsets(pool, 2);
        let mut restricted = pairs.clone();
        restricted.retain(|h| h & 1 == 0);
        for hands in [
            [pairs.clone(), vec![pairs[0]], restricted.clone()],
            [restricted.clone(), pairs.clone(), restricted.clone()],
            [pairs.clone(), restricted.clone(), Vec::new()],
            [subsets(pool, 3), pairs, vec![1, 2]],
        ] {
            let mut flags: [Vec<bool>; 3] = core::array::from_fn(|i| vec![false; hands[i].len()]);
            let mut mass = 0;
            for (i, x) in hands[0].iter().enumerate() {
                for (j, y) in hands[1].iter().enumerate() {
                    for (k, z) in hands[2].iter().enumerate() {
                        if x | y | z == pool && x & y == 0 && (x | y) & z == 0 {
                            mass += 1;
                            flags[0][i] = true;
                            flags[1][j] = true;
                            flags[2][k] = true;
                        }
                    }
                }
            }
            check_join(pool, hands, mass, flags);
        }
    }

    #[test]
    fn opening_join_covers_every_hand() {
        let pool = ((1 << 21) - 1) << 7;
        let hands = subsets(pool, 7);
        assert_eq!(hands.len(), 116_280);
        check_join(
            pool,
            core::array::from_fn(|_| hands.clone()),
            116_280 * 3432,
            core::array::from_fn(|_| vec![true; hands.len()]),
        );
    }
}
