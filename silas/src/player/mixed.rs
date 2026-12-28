// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The exact player when the other seats *mix*: from one hand, a seat may play one of several
//! tiles, each with a known probability ([`Mixer`]).
//!
//! **The belief is three weighted lists.** As in [`super::hands`], a seat's play says something
//! about its own hand and nothing about another's. So each hand on a seat's list carries one
//! weight, the chance that seat would have played its part of the record from it, and a deal
//! weighs the product of its three.
//!
//! **Every number is whole.** A seat holding `k` tiles splits its play into [`Mixer::parts`]`(k)` equal
//! draws and gives each tile some of them. A state is counted in deals times all the draws still to come, so
//! the states after a play add up to the state before it, and nothing in the solve is larger than the root's
//! count. The root is refused if that does not fit in 128 bits; past it nothing can overflow.
//! Equal chances for every legal tile fit from trick 1 ([`EVEN`]).
//!
//! The value is the information-state optimum, as in [`super::hands`]. STRATEGY-FUSION FENCE: a
//! deal is only ever counted, never looked into.

use std::collections::HashMap;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher, Hash};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use num_traits::ToPrimitive;

use super::Root;
use super::hands::{Models, Public, legal, subsets, triples};
use super::last::{End, Ends, Fresh, Kept};
use super::orders::{Cost, Rules, bits};
use crate::frame::{Frame, HIDDEN_SEATS};
use crate::nouns::{Domino, DominoSet, Seat};
use crate::{Error, Result, error};

/// By tiles held, a number of draws that splits evenly over any number of legal tiles.
pub const EVEN: [u64; 8] = [1, 1, 2, 6, 12, 60, 60, 420];

/// How the other seats play: for each hand a seat may hold, how many of its draws go to each tile.
pub trait Mixer: Sync {
    /// Whether [`Mixer::act`] uses `record`. When it does not, it is given an empty one, and
    /// histories that leave the same [`Public`] and the same belief are solved once; the last two choices are then
    /// solved deal by deal ([`super::last`]).
    fn reads_record(&self) -> bool;

    /// Whether [`Mixer::act`] uses more than the hand and the tile led. When it does not, the voids shown are no part
    /// of a remembered state, and an answer serves every table with that lead.
    fn reads_table(&self) -> bool;

    /// The draws a seat holding `held` tiles splits its play into; at least one.
    fn parts(&self, held: usize) -> u64;

    /// For each of `hands` (tiles still held, as bits, each with a choice of legal tiles), the tiles the seat
    /// to play may play and the draws of each, adding up to [`Mixer::parts`]. `record` is every play so
    /// far, seat and tile.
    fn act(&self, table: &Public, record: &[(u8, u8)], hands: &[u32]) -> Result<Vec<Vec<(u8, u64)>>>;
}

/// Seat models that may mix, with the draws, by tiles held, that make their chances whole.
pub struct Mixed {
    pub models: Models,
    pub parts: [u64; 8],
}

impl Mixer for Mixed {
    fn reads_record(&self) -> bool {
        self.models.read_record()
    }

    fn reads_table(&self) -> bool {
        // A model that reads no frame is asked with its hand and the tile led.
        self.models.read_record()
    }

    fn parts(&self, held: usize) -> u64 {
        self.parts[held]
    }

    fn act(&self, table: &Public, record: &[(u8, u8)], hands: &[u32]) -> Result<Vec<Vec<(u8, u64)>>> {
        let not_whole = |parts| error(format!("{parts} draws do not make a seat's chances whole"));
        if let Some(law) = self.models.seats[table.actor()].as_law() {
            let lead = table.down().first().map(|t| Domino::ALL[usize::from(*t)]);
            let draws = |hand: &u32| {
                let parts = self.parts[hand.count_ones() as usize];
                let set = DominoSet::from_bits(*hand).expect("a hand is a set of tiles");
                let draws = law.draws(self.models.physics.legal_plays(set, lead), parts);
                let draws = draws.ok_or_else(|| not_whole(parts))?;
                Ok(draws.into_iter().map(|(d, n)| (d.index() as u8, n)).collect())
            };
            return hands.iter().map(draws).collect();
        }
        let laws = self.models.laws(table, record, hands)?;
        let draws = |(law, hand): (super::Law, &u32)| {
            let parts = self.parts[hand.count_ones() as usize];
            let one = |(tile, p): (Domino, super::Q)| {
                let n = p * super::Q::from_integer(parts.into());
                let n = if n.is_integer() { n.to_integer().to_u64() } else { None };
                n.map(|n| (tile.index() as u8, n)).ok_or_else(|| not_whole(parts))
            };
            law.into_iter().map(one).collect()
        };
        laws.into_iter().zip(hands).map(draws).collect()
    }
}

/// A seat's possible hands, ascending, each with its weight.
pub(super) type List = Vec<(u32, u128)>;

/// An information state, and the key it is remembered by.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Node {
    table: Public,
    hand: u32,
    /// By slot.
    lists: [List; HIDDEN_SEATS],
}

/// Every legal tile's value: draws won, out of `mass`.
#[derive(Clone, Debug)]
pub struct Weighed {
    pub actions: Vec<(Domino, u128)>,
    pub mass: u128,
    pub cost: Cost,
}

const SHARDS: usize = 256;

/// What each hand's seat may lay, each tile with its draws.
type Laws = Vec<Vec<(u8, u64)>>;

/// The shard that remembers `key`.
pub(super) fn shard(key: &impl Hash) -> usize {
    BuildHasherDefault::<DefaultHasher>::default().hash_one(key) as usize % SHARDS
}

/// Solved states: a value, and whether it is exact or an upper bound.
type Shard = HashMap<Node, (u128, bool), BuildHasherDefault<DefaultHasher>>;

/// The draws lost from a trick another seat leads, two tiles in each hand.
type LostShard = HashMap<Fresh, u64, BuildHasherDefault<DefaultHasher>>;

/// The deals' outcomes past the viewer's last choice.
type EndShard = HashMap<End, Arc<Ends>, BuildHasherDefault<DefaultHasher>>;

pub(super) struct Run<'a> {
    memo: &'a [Mutex<Shard>],
    ends: &'a [Mutex<EndShard>],
    pub(super) lost: &'a [Mutex<LostShard>],
    /// Hands the memory may still hold.
    room: &'a AtomicUsize,
    spent: &'a AtomicU64,
    stop: &'a AtomicBool,
    budget: u64,
    pub(super) cost: Cost,
    failed: Option<Error>,
    record: Vec<(u8, u8)>,
    pub(super) kept: Kept,
}

impl Run<'_> {
    /// Stops the solve, which then refuses with `e`. Nothing is won.
    fn fail(&mut self, e: Error) -> u128 {
        self.failed.get_or_insert(e);
        self.stop.store(true, Ordering::Relaxed);
        0
    }

    /// Counts a state entered; false when the solve is to stop.
    pub(super) fn enter(&mut self) -> bool {
        self.cost.nodes += 1;
        if self.cost.nodes.is_multiple_of(1 << 10)
            && self.spent.fetch_add(1 << 10, Ordering::Relaxed) + (1 << 10) > self.budget
        {
            self.stop.store(true, Ordering::Relaxed);
        }
        !self.stop.load(Ordering::Relaxed)
    }

    pub(super) fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Takes memory for `hands` more weighted hands, if there is room.
    pub(super) fn take(&self, hands: usize) -> bool {
        self.room.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |r| r.checked_sub(hands)).is_ok()
    }
}

/// One root under one mixer.
pub struct Solver<'a> {
    pub(super) rules: Rules,
    pub(super) mixer: &'a dyn Mixer,
    pub(super) viewer: usize,
    pub(super) unseen: u32,
    pub(super) slot: [usize; Seat::COUNT],
    declaring: usize,
    threshold: u8,
    /// By tiles held: all the draws of a seat's plays still to come.
    pub(super) ahead: [u128; 8],
    start: Node,
    record: Vec<(u8, u8)>,
    mass: u128,
}

/// The weight of all the ways to deal `pool` as one hand from each list. Drops the hands in none of them.
/// None past 128 bits.
fn join(lists: &mut [List; HIDDEN_SEATS], pool: u32) -> Option<u128> {
    let mut by_size = [0, 1, 2];
    by_size.sort_unstable_by_key(|i| lists[*i].len());
    let [a, b, c] = by_size;
    let mut seen = lists.each_ref().map(|l| vec![false; l.len()]);
    // None once past 128 bits.
    let mut mass = Some(0u128);
    triples(
        [&lists[a], &lists[b], &lists[c]],
        pool,
        |h| h.0,
        |i, j, k| {
            let weight = lists[a][i].1.checked_mul(lists[b][j].1).and_then(|w| w.checked_mul(lists[c][k].1));
            mass = mass.and_then(|m| m.checked_add(weight?));
            seen[a][i] = true;
            seen[b][j] = true;
            seen[c][k] = true;
        },
    );
    let mass = mass?;
    for (list, seen) in lists.iter_mut().zip(seen) {
        let mut seen = seen.into_iter();
        list.retain(|_| seen.next() == Some(true));
    }
    Some(mass)
}

pub(super) fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Divides a list's weights by what they share, and returns it.
fn reduce(list: &mut List) -> u128 {
    let mut shared = 0;
    for (_, w) in list.iter() {
        shared = gcd(*w, shared);
        if shared == 1 {
            return 1;
        }
    }
    list.iter_mut().for_each(|h| h.1 /= shared);
    shared.max(1)
}

impl<'a> Solver<'a> {
    /// The viewer's decision in `frame`, the other seats playing as `mixer` says, the belief
    /// read as `root` says. Refused when no deal makes the record, or its count passes 128 bits.
    pub fn new(frame: &Frame, mixer: &'a dyn Mixer, root: Root) -> Result<Solver<'a>> {
        if frame.next_actor() != Some(frame.viewer()) {
            return Err(error("the exact player starts at the viewer's turn"));
        }
        let big = || error("the draws of this root do not fit in 128 bits");
        let rules = Rules::new(frame.physics());
        let viewer = frame.viewer().index();
        let kernel = frame.kernel();
        let mut slot = [HIDDEN_SEATS; Seat::COUNT];
        for (i, h) in kernel.hidden().iter().enumerate() {
            slot[h.seat.index()] = i;
        }
        let mut ahead = [1u128; 8];
        for held in 1..ahead.len() {
            // The largest count stands for all past it, and a root that reaches it is refused.
            ahead[held] = ahead[held - 1].saturating_mul(mixer.parts(held).into());
        }
        let hidden = DominoSet::FULL.difference(frame.dealt()).bits();
        let posterior = root == Root::Posterior;
        let mut lists: [List; HIDDEN_SEATS] = core::array::from_fn(|i| {
            let hands = if posterior {
                subsets(hidden, Domino::COUNT / 4)
            } else {
                let may = kernel.allowed(frame.physics(), i).intersection(kernel.pool());
                subsets(may.bits(), kernel.hidden()[i].capacity)
            };
            hands.into_iter().map(|h| (h, 1)).collect()
        });
        let first = frame.history().first().map_or(frame.leader(), |p| p.0).index() as u8;
        let mut table =
            Public { played: 0, trick: [0; 4], n: 0, leader: first, banked: [0; 2], lacks: [0; Seat::COUNT] };
        let mut record = Vec::new();
        for (s, d) in frame.history() {
            let tile = d.index() as u8;
            if s.index() != viewer && posterior {
                let own = slot[s.index()];
                lists[own].retain(|h| h.0 >> tile & 1 == 1);
                let laws = ask(&rules, mixer, &table, &record, &lists[own])?.0;
                lists[own] = played(&lists[own], &laws, tile).ok_or_else(big)?;
                reduce(&mut lists[own]);
                for (i, list) in lists.iter_mut().enumerate() {
                    if i != own {
                        list.retain(|h| h.0 >> tile & 1 == 0);
                    }
                }
            }
            record.push((s.index() as u8, tile));
            table.play(&rules, tile);
        }
        let weight = join(&mut lists, kernel.pool().bits()).ok_or_else(big)?;
        if weight == 0 {
            return Err(error("the record has probability zero under this mixer"));
        }
        let draws = lists.iter().map(|l| ahead[l[0].0.count_ones() as usize]);
        let mass = draws.into_iter().try_fold(weight, u128::checked_mul);
        let mass = mass.filter(|m| *m < u128::MAX).ok_or_else(big)?;
        Ok(Solver {
            rules,
            mixer,
            viewer,
            unseen: kernel.pool().bits(),
            slot,
            declaring: frame.contract().declarer().team().index(),
            threshold: frame.contract().threshold() as u8,
            ahead,
            start: Node { table, hand: kernel.viewer_hand().bits(), lists },
            record,
            mass,
        })
    }

    /// The root's count: deals, by weight, times the draws to come.
    pub fn mass(&self) -> u128 {
        self.mass
    }

    /// Every legal tile's exact value, on `threads` threads, remembering solved states with at most
    /// `room` hands on their lists together. Refused past about `budget` information states.
    pub fn solve(&self, threads: usize, room: usize, budget: u64) -> Result<Weighed> {
        self.solve_share((0, 1), threads, room, budget)
    }

    /// [`Solver::solve`] on the `k`-th of `n` shares of the belief a few plays on, counted from 0. The
    /// shares' wins add up to the whole's, out of the same mass, so a long solve can be many short ones.
    pub fn solve_share(&self, (k, n): (usize, usize), threads: usize, room: usize, budget: u64) -> Result<Weighed> {
        self.solve_menu(None, (k, n), threads, room, budget)
    }

    /// One legal lead alone. Sum wins across shares and use the root mass once.
    pub fn solve_lead_share(
        &self,
        lead: Domino,
        part: (usize, usize),
        threads: usize,
        room: usize,
        budget: u64,
    ) -> Result<Weighed> {
        self.solve_menu(Some(lead), part, threads, room, budget)
    }

    fn solve_menu(
        &self,
        lead: Option<Domino>,
        (k, n): (usize, usize),
        threads: usize,
        room: usize,
        budget: u64,
    ) -> Result<Weighed> {
        if k >= n {
            return Err(error(format!("invalid share {k}/{n}")));
        }
        let mut menu: Vec<u8> = bits(legal(&self.rules, self.start.hand, &self.start.table)).collect();
        if let Some(tile) = lead {
            menu.retain(|&t| Domino::ALL[usize::from(t)] == tile);
            if menu.is_empty() {
                return Err(error(format!("illegal lead {tile}")));
            }
        }
        let memo: Vec<Mutex<Shard>> = (0..SHARDS).map(|_| Mutex::default()).collect();
        let ends: Vec<Mutex<EndShard>> = (0..SHARDS).map(|_| Mutex::default()).collect();
        let lost: Vec<Mutex<LostShard>> = (0..SHARDS).map(|_| Mutex::default()).collect();
        let (room, spent, stop) = (AtomicUsize::new(room), AtomicU64::new(0), AtomicBool::new(false));
        let run = |record| Run {
            memo: &memo,
            ends: &ends,
            lost: &lost,
            room: &room,
            spent: &spent,
            stop: &stop,
            budget,
            cost: Cost::default(),
            failed: None,
            record,
            kept: Kept::default(),
        };
        // The belief up to three plays on, in parts that share nothing: the threads' work.
        let mut opening = run(self.record.clone());
        let mut parts = Vec::new();
        for (i, t) in menu.iter().enumerate() {
            let node = self.own(&self.start, *t, &mut opening);
            self.split(i, node, self.mass, &mut opening, &mut parts);
            opening.record.pop();
        }
        parts.sort_by_key(|p| p.2);
        let parts: Vec<_> = parts.into_iter().skip(k).step_by(n.max(1)).collect();
        let parts = Mutex::new(parts);
        let done = Mutex::new((vec![0u128; menu.len()], opening.cost, opening.failed));
        std::thread::scope(|scope| {
            for _ in 0..threads.max(1) {
                scope.spawn(|| {
                    let mut run = run(Vec::new());
                    let mut won = vec![0u128; menu.len()];
                    loop {
                        let Some((i, node, mass, record)) = parts.lock().expect("unpoisoned").pop() else { break };
                        run.record = record;
                        won[i] += self.value(&node, mass, None, &mut run);
                    }
                    let mut d = done.lock().expect("unpoisoned");
                    d.0.iter_mut().zip(won).for_each(|(a, b)| *a += b);
                    d.1.nodes += run.cost.nodes;
                    d.1.hits += run.cost.hits;
                    d.1.asked += run.cost.asked;
                    d.2 = d.2.take().or(run.failed);
                });
            }
        });
        let (won, cost, failed) = done.into_inner().expect("unpoisoned");
        if let Some(e) = failed {
            return Err(e);
        }
        if stop.load(Ordering::Relaxed) {
            return Err(error(format!("refused: past {budget} information states")));
        }
        let actions = menu.iter().zip(won).map(|(t, v)| (Domino::ALL[usize::from(*t)], v)).collect();
        Ok(Weighed { actions, mass: self.mass, cost })
    }

    /// Whether the viewer's side has its way, once the contract is made or set.
    pub(super) fn decided(&self, table: &Public) -> Option<bool> {
        let mine = self.viewer % 2 == self.declaring;
        if table.banked[self.declaring] >= self.threshold {
            Some(mine)
        } else if table.banked[1 - self.declaring] > self.rules.total - self.threshold {
            Some(!mine)
        } else {
            None
        }
    }

    /// The viewer's tile, laid and put on the record. The lists never held it.
    fn own(&self, node: &Node, tile: u8, run: &mut Run) -> Node {
        let mut next = node.clone();
        next.hand &= !(1 << tile);
        next.table.play(&self.rules, tile);
        run.record.push((self.viewer as u8, tile));
        next
    }

    /// Another seat's node: for each tile it may play, the count of the state after.
    fn replies(&self, node: &Node, run: &mut Run) -> Vec<(u128, u8, Node)> {
        let slot = self.slot[node.table.actor()];
        let laws = match ask(&self.rules, self.mixer, &node.table, &run.record, &node.lists[slot]) {
            Ok((laws, asked)) => {
                run.cost.asked += asked;
                laws
            }
            Err(e) => {
                run.fail(e);
                return Vec::new();
            }
        };
        let tiles = laws.iter().flatten().fold(0u32, |m, l| m | 1 << l.0);
        let mut out = Vec::new();
        for t in bits(tiles) {
            let mut table = node.table;
            table.play(&self.rules, t);
            let mut lists = core::array::from_fn(|i| match i == slot {
                true => played(&node.lists[i], &laws, t).expect("the root's count bounds every weight"),
                false => node.lists[i].iter().filter(|h| h.0 >> t & 1 == 0).copied().collect(),
            });
            let weight = join(&mut lists, self.unseen & !table.played).expect("the root's count bounds every state's");
            if weight > 0 {
                let draws: u128 = lists.iter().map(|l| self.ahead[l[0].0.count_ones() as usize]).product();
                out.push((weight * draws, t, Node { table, hand: node.hand, lists }));
            }
        }
        out
    }

    /// The other seats' next plays from `node`, up to three and none past the viewer's turn or the contract's end, as
    /// disjoint parts of the belief: the tile that led there, the state, its count and its record.
    #[allow(clippy::type_complexity)]
    fn split(
        &self,
        root: usize,
        node: Node,
        mass: u128,
        run: &mut Run,
        parts: &mut Vec<(usize, Node, u128, Vec<(u8, u8)>)>,
    ) {
        let far = run.record.len() > self.record.len() + 3;
        if far || self.decided(&node.table).is_some() || node.table.actor() == self.viewer {
            return parts.push((root, node, mass, run.record.clone()));
        }
        let actor = node.table.actor() as u8;
        for (m, t, next) in self.replies(&node, run) {
            run.record.push((actor, t));
            self.split(root, next, m, run, parts);
            run.record.pop();
        }
    }

    /// The viewer's best count from `node`, out of `mass`. Exact when it is above `floor` (always, when
    /// there is none); otherwise some upper bound that is at most `floor`.
    fn value(&self, node: &Node, mass: u128, floor: Option<u128>, run: &mut Run) -> u128 {
        if let Some(won) = self.decided(&node.table) {
            return if won { mass } else { 0 };
        }
        if floor.is_some_and(|f| mass <= f) {
            return mass;
        }
        if !run.enter() {
            return 0;
        }
        // Worth remembering with at least two tricks to go.
        if node.table.n != 0 || node.hand.count_ones() < 2 || self.mixer.reads_record() {
            return self.search(node, mass, floor, run);
        }
        // Beliefs in proportion are one state: solve the smallest, and scale. Above `floor` is
        // above `floor / scale` in whole numbers, and the other way round.
        let mut key = node.clone();
        if !self.mixer.reads_table() {
            key.table.lacks = [0; Seat::COUNT];
        }
        let scale: u128 = key.lists.iter_mut().map(reduce).product();
        let floor = floor.map(|f| f / scale);
        let shard = &run.memo[shard(&key)];
        let found = shard.lock().expect("unpoisoned").get(&key).copied();
        if let Some((v, exact)) = found
            && (exact || floor.is_some_and(|f| v <= f))
        {
            run.cost.hits += 1;
            return v * scale;
        }
        let v = self.search(&key, mass / scale, floor, run);
        let hands = key.lists.iter().map(Vec::len).sum();
        if !run.stopped() && run.take(hands) {
            shard.lock().expect("unpoisoned").insert(key, (v, floor.is_none_or(|f| v > f)));
        }
        v * scale
    }

    /// What is known of the deals' outcomes from `end`, `pool` tiles unseen and `first` of them the first slot's;
    /// remembered while there is room.
    pub(super) fn ends_of(&self, end: &End, pool: u32, first: u32, run: &Run) -> Arc<Ends> {
        let mut shard = run.ends[shard(end)].lock().expect("unpoisoned");
        if let Some(ends) = shard.get(end) {
            return ends.clone();
        }
        let ends = Arc::new(Ends::new(pool, first));
        // Four outcomes take the room of one weighted hand.
        if run.take(ends.len().div_ceil(4)) {
            shard.insert(*end, ends.clone());
        }
        ends
    }

    fn search(&self, node: &Node, mass: u128, floor: Option<u128>, run: &mut Run) -> u128 {
        if node.table.actor() == self.viewer {
            if matches!(node.hand.count_ones(), 2 | 3)
                && !self.mixer.reads_record()
                && self.ahead[2].saturating_pow(3) < u64::MAX.into()
                && let Ok(mass) = u64::try_from(mass)
            {
                let end = End { table: node.table, hand: node.hand };
                // A floor past the mass has been dealt with.
                return match self.last_two(&end, &node.lists, mass, floor.map(|f| f as u64), run) {
                    Ok(v) => v.into(),
                    Err(e) => run.fail(e),
                };
            }
            self.choose(node, mass, floor, run)
        } else {
            self.sum(node, mass, floor, run)
        }
    }

    /// The viewer's legal tiles, the strongest on what is led first.
    pub(super) fn strongest_first(&self, hand: u32, table: &Public) -> Vec<u8> {
        let mut tiles: Vec<u8> = bits(legal(&self.rules, hand, table)).collect();
        let lead = table.down().first();
        tiles.sort_unstable_by_key(|t| std::cmp::Reverse((self.rules.strength(*lead.unwrap_or(t), *t), *t)));
        tiles
    }

    /// The viewer's node: one tile for everything it cannot tell apart. The strongest tile first, which
    /// orders the search and changes no value.
    fn choose(&self, node: &Node, mass: u128, floor: Option<u128>, run: &mut Run) -> u128 {
        let (mut best, mut bound) = (floor, 0);
        for t in self.strongest_first(node.hand, &node.table) {
            let next = self.own(node, t, run);
            let v = self.value(&next, mass, best, run);
            run.record.pop();
            bound = bound.max(v);
            if best.is_none_or(|b| v > b) {
                best = Some(v);
            }
            if v == mass {
                break;
            }
        }
        bound
    }

    /// Another seat's node: its draws part the count, so the parts add.
    fn sum(&self, node: &Node, mass: u128, floor: Option<u128>, run: &mut Run) -> u128 {
        let actor = node.table.actor() as u8;
        let mut parts = self.replies(node, run);
        debug_assert!(
            run.stopped() || parts.iter().map(|p| p.0).sum::<u128>() == mass,
            "a seat's draws part the count"
        );
        // The heavy parts first: they say soonest that the floor is out of reach.
        parts.sort_unstable_by_key(|p| std::cmp::Reverse(p.0));
        let (mut won, mut rest) = (0, mass);
        for (m, t, next) in &parts {
            rest -= m;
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

/// The list after its seat plays `tile`: each hand that may, with its weight times the draws of it.
/// None past 128 bits.
fn played(list: &List, laws: &[Vec<(u8, u64)>], tile: u8) -> Option<List> {
    let mut out = List::new();
    for ((hand, w), law) in list.iter().zip(laws) {
        if let Some((_, n)) = law.iter().find(|l| l.0 == tile && l.1 > 0) {
            out.push((hand & !(1 << tile), w.checked_mul(u128::from(*n))?));
        }
    }
    Some(out)
}

/// The draws of the seat to play, from each hand of `list`. The mixer is asked only where there is a
/// choice, and held to legal tiles and whole laws. Also returns how many hands it was asked.
pub(super) fn ask(
    rules: &Rules,
    mixer: &dyn Mixer,
    table: &Public,
    record: &[(u8, u8)],
    list: &List,
) -> Result<(Laws, u64)> {
    let choice = |h: u32| !legal(rules, h, table).is_power_of_two();
    let hands: Vec<u32> = list.iter().map(|h| h.0).filter(|h| choice(*h)).collect();
    let record = if mixer.reads_record() { record } else { &[] };
    let said = if hands.is_empty() { Vec::new() } else { mixer.act(table, record, &hands)? };
    let whole = |(law, hand): (&Vec<(u8, u64)>, &u32)| {
        let may = legal(rules, *hand, table);
        let once =
            law.iter().fold(Some(0u32), |m, l| m.filter(|m| l.0 < 28 && m >> l.0 & 1 == 0).map(|m| m | 1 << l.0));
        once.is_some_and(|m| m & !may == 0)
            && law.iter().map(|l| u128::from(l.1)).sum::<u128>() == mixer.parts(hand.count_ones() as usize).into()
    };
    if said.len() != hands.len() || !said.iter().zip(&hands).all(whole) {
        return Err(error("a mixer splits all of each hand's draws over its legal tiles"));
    }
    let mut said = said.into_iter();
    let laws = list.iter().map(|(h, _)| match choice(*h) {
        true => said.next().expect("one answer a hand"),
        false => vec![(legal(rules, *h, table).trailing_zeros() as u8, mixer.parts(h.count_ones() as usize))],
    });
    Ok((laws.collect(), hands.len() as u64))
}
