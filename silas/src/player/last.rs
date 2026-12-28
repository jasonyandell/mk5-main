// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The viewer's last two choices, for [`super::mixed`].
//!
//! With one tile left to it the viewer decides nothing more. What each deal then comes to, in draws won, depends
//! on the table and that tile and not on the belief: the belief only weighs the deals. So one table of
//! [`Ends`] serves every history that arrives there, however its weights differ, and the value of the last
//! choice is the larger of two weighted sums. STRATEGY-FUSION FENCE: a deal is looked into only where no
//! choice of the viewer's is left; the choice itself is made on the sum.
//!
//! One choice earlier there are at most 1,680 deals, and carrying each with its weight ([`Solver::last_two`])
//! costs less than keeping lists and joining them.
//!
//! Seats that read the table ([`Mixer::reads_table`]) are served too: the voids shown then stay in every key
//! ([`Solver::laid`]), and an answer is good only at the table it was given at ([`Solver::learn`]). Seats that read
//! the record's order are not: two histories of theirs are never one state.

use std::sync::atomic::{AtomicU64, Ordering};

use super::hands::{Public, legal};
#[cfg(doc)]
use super::mixed::Mixer;
use super::mixed::{List, Run, Solver, ask, gcd, shard};
use super::orders::bits;
use crate::Result;
use crate::frame::HIDDEN_SEATS;

/// The table once the viewer has one tile left, and that tile, as bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct End {
    pub table: Public,
    pub hand: u32,
}

/// For each deal of at most six unseen tiles, the draws won, or [`UNKNOWN`] until some belief holds that deal: by the
/// first slot's hand, then the second's, each at its [`Stands::rank`]. Two threads may both work a deal out, and
/// write the same number.
pub(super) struct Ends(Box<[AtomicU64]>);

/// More than any deal's draws: [`Solver::search`] sees to that.
const UNKNOWN: u64 = u64::MAX;

/// One seat holds at most two of at most six tiles.
const HANDS: usize = 15;

/// Where each tile of a pool stands in it.
struct Stands([u8; 28]);

impl Stands {
    fn new(pool: u32) -> Stands {
        let mut stands = [0; 28];
        bits(pool).zip(0..).for_each(|(t, i)| stands[usize::from(t)] = i);
        Stands(stands)
    }

    /// Where a hand of one or two of the pool's tiles stands among those of its size.
    fn rank(&self, hand: u32) -> usize {
        let of = |tiles: u32| usize::from(self.0[tiles.trailing_zeros() as usize]);
        match hand & (hand - 1) {
            0 => of(hand),
            high => of(hand) + of(high) * (of(high) - 1) / 2,
        }
    }

    /// Where a deal stands in [`Ends`].
    fn deal(&self, hands: &[u32; HIDDEN_SEATS]) -> usize {
        HANDS * self.rank(hands[0]) + self.rank(hands[1])
    }
}

impl Ends {
    /// Nothing known yet, for a first slot holding `first` of `pool` tiles.
    pub fn new(pool: u32, first: u32) -> Ends {
        let n = pool as usize;
        let rows = if first == 1 { n } else { n * (n - 1) / 2 };
        Ends((0..HANDS * rows).map(|_| AtomicU64::new(UNKNOWN)).collect())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// A deal the viewer cannot rule out: the hidden hands by slot, and its weight times the draws since.
#[derive(Clone, Copy)]
pub(super) struct Held {
    hands: [u32; HIDDEN_SEATS],
    weight: u64,
}

/// The tiles a seat may play from at most three, each with its draws; the rest have none.
type Few = [(u8, u64); 3];

/// The other seats' plays between two turns of the viewer's, at most.
const BETWEEN: usize = 6;

/// What a thread keeps from one walk to the next.
#[derive(Default)]
pub(super) struct Kept {
    /// By seat and tile led (or none), then by [`place`]: the seat's answer, once asked. Seats that read the
    /// table have one row, [`HERE`], for the table last asked about.
    answers: Vec<Vec<Option<Few>>>,
    /// The places filled in [`HERE`].
    here: Vec<usize>,
    /// By depth, then by tile played: the deals.
    piles: [Vec<Vec<Held>>; BETWEEN],
    deals: Vec<Held>,
}

/// Where a hand of one to three of the 28 tiles stands among all of them.
fn place(hand: u32) -> usize {
    let mut place = 0;
    let mut n = 0;
    for t in bits(hand) {
        let t = usize::from(t);
        place += [t, t * t.saturating_sub(1) / 2, t * t.saturating_sub(1) * t.saturating_sub(2) / 6][n];
        n += 1;
    }
    // One tile: 28 places. Two: 378. Three: 3,276.
    place + [0, 0, 28, 28 + 378][n]
}

const PLACES: usize = 28 + 378 + 3276;

/// The row of answers after those by seat and tile led.
const HERE: usize = 4 * 29;

/// A trick another seat is to lead with two tiles in each hand, and the weights of its 90 deals over what they
/// share. Beliefs in proportion meet here often, unlike earlier.
#[derive(PartialEq, Eq, Hash)]
pub(super) struct Fresh {
    at: End,
    weights: [u32; 90],
}

/// A deal of the unseen tiles: its place in [`Ends`], its hands by slot, and the draws that led here.
type Deal = (usize, [u32; HIDDEN_SEATS], u64);

impl Kept {
    /// An answer in a row [`Solver::learn`] has just filled.
    fn answer(&self, row: usize, hand: u32) -> Few {
        self.answers[row][place(hand)].expect("the seat was asked")
    }
}

impl Solver<'_> {
    /// Works out the deals of `held` that `ends` does not know. The caller has checked that the draws to come fit in
    /// 64 bits.
    fn fill(
        &self,
        end: &End,
        stands: &Stands,
        held: &[Held],
        ends: &Ends,
        kept: &mut Kept,
        run: &mut Run,
    ) -> Result<()> {
        let unknown = |d: &Held| {
            let place = stands.deal(&d.hands);
            (ends.0[place].load(Ordering::Relaxed) == UNKNOWN).then_some((place, d.hands, 1))
        };
        let deals: Vec<Deal> = held.iter().filter_map(unknown).collect();
        if deals.is_empty() {
            return Ok(());
        }
        let places: Vec<usize> = deals.iter().map(|d| d.0).collect();
        let mut won = [0; HANDS * HANDS];
        self.play_out(end, deals, &mut won, kept, run)?;
        places.into_iter().for_each(|p| ends.0[p].store(won[p], Ordering::Relaxed));
        Ok(())
    }

    fn play_out(&self, at: &End, deals: Vec<Deal>, won: &mut [u64], kept: &mut Kept, run: &mut Run) -> Result<()> {
        if let Some(mine) = self.decided(&at.table) {
            for (place, hands, draws) in deals {
                let ahead: u128 = hands.iter().map(|h| self.ahead[h.count_ones() as usize]).product();
                won[place] += if mine { draws * ahead as u64 } else { 0 };
            }
            return Ok(());
        }
        let seat = at.table.actor();
        if seat == self.viewer {
            let next = self.laid(at, at.hand.trailing_zeros() as u8);
            return self.play_out(&next, deals, won, kept, run);
        }
        let slot = self.slot[seat];
        let mut piles: [Vec<Deal>; 28] = std::array::from_fn(|_| Vec::new());
        let row = self.learn(&at.table, deals.iter().map(|d| d.1[slot]), kept, run)?;
        for (place, hands, draws) in deals {
            for (t, n) in kept.answer(row, hands[slot]).iter().take_while(|l| l.1 > 0) {
                let mut hands = hands;
                hands[slot] &= !(1 << t);
                piles[usize::from(*t)].push((place, hands, draws * n));
            }
        }
        for (t, pile) in piles.into_iter().enumerate().filter(|p| !p.1.is_empty()) {
            self.play_out(&self.laid(at, t as u8), pile, won, kept, run)?;
        }
        Ok(())
    }

    /// The viewer's best count from a turn of its own with two or three tiles left, as [`Solver::value`] gives it. For
    /// seats that do not read the record, and a `mass` in 64 bits. Fails when a
    /// seat's answer is refused.
    pub(super) fn last_two(
        &self,
        at: &End,
        lists: &[List; HIDDEN_SEATS],
        mass: u64,
        floor: Option<u64>,
        run: &mut Run,
    ) -> Result<u64> {
        let pool = self.unseen & !at.table.played;
        let mut kept = std::mem::take(&mut run.kept);
        let mut deals = std::mem::take(&mut kept.deals);
        deals.clear();
        for (x, wx) in &lists[0] {
            for (y, wy) in lists[1].iter().filter(|y| x & y.0 == 0) {
                let z = pool & !(x | y);
                if let Ok(k) = lists[2].binary_search_by_key(&z, |h| h.0) {
                    // No more than `mass`.
                    deals.push(Held { hands: [*x, *y, z], weight: (wx * wy * lists[2][k].1) as u64 });
                }
            }
        }
        let best = if at.hand.count_ones() == 2 {
            self.last_choice(at, &deals, &mut kept, run)
        } else {
            self.last_but_one(at, &deals, mass, floor, &mut kept, run)
        };
        kept.deals = deals;
        run.kept = kept;
        best
    }

    /// The last choice but one, the strongest tile first.
    fn last_but_one(
        &self,
        at: &End,
        deals: &[Held],
        mass: u64,
        floor: Option<u64>,
        kept: &mut Kept,
        run: &mut Run,
    ) -> Result<u64> {
        let (mut best, mut bound) = (floor, 0);
        for t in self.strongest_first(at.hand, &at.table) {
            let next = self.laid(at, t);
            // What the viewer's side may still win: every draw, less those seen lost.
            let mut may = mass;
            if run.stopped() {
                return Ok(0);
            }
            self.walk(&next, deals, 0, best, &mut may, kept, run)?;
            bound = bound.max(may);
            if best.is_none_or(|b| may > b) {
                best = Some(may);
            }
            if may == mass {
                break;
            }
        }
        Ok(bound)
    }

    /// Plays `deals` on to the viewer's last choice, and takes the draws lost there from `may`. Stops once
    /// `may` is no more than `floor`.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        at: &End,
        deals: &[Held],
        depth: usize,
        floor: Option<u64>,
        may: &mut u64,
        kept: &mut Kept,
        run: &mut Run,
    ) -> Result<()> {
        let seat = at.table.actor();
        let decided = self.decided(&at.table);
        if decided == Some(true) {
            return Ok(());
        }
        if decided.is_some() || seat == self.viewer {
            // Every deal here has the same tiles in each hand's count, so the same draws to come.
            let ahead: u64 = deals[0].hands.iter().map(|h| self.ahead[h.count_ones() as usize] as u64).product();
            let mass = deals.iter().map(|d| d.weight).sum::<u64>() * ahead;
            let won = if decided.is_some() { 0 } else { self.last_choice(at, deals, kept, run)? };
            *may -= mass - won;
            return Ok(());
        }
        let fresh = if at.table.n == 0 { self.fresh(at, deals) } else { None };
        if let Some((key, scale)) = &fresh {
            let known = run.lost[shard(key)].lock().expect("unpoisoned").get(key).copied();
            if let Some(lost) = known {
                run.cost.hits += 1;
                *may -= lost * scale;
                return Ok(());
            }
        }
        let before = *may;
        let slot = self.slot[seat];
        let mut piles = std::mem::take(&mut kept.piles[depth]);
        piles.resize(28, Vec::new());
        piles.iter_mut().for_each(Vec::clear);
        let row = self.learn(&at.table, deals.iter().map(|d| d.hands[slot]), kept, run)?;
        for d in deals {
            let few = kept.answer(row, d.hands[slot]);
            for (t, n) in few.iter().take_while(|l| l.1 > 0) {
                let mut hands = d.hands;
                hands[slot] &= !(1 << t);
                piles[usize::from(*t)].push(Held { hands, weight: d.weight * n });
            }
        }
        // The heavy piles first: they say soonest that the floor is out of reach.
        let mut order: Vec<(u64, usize)> = piles.iter().map(|p| p.iter().map(|d| d.weight).sum()).zip(0..).collect();
        order.retain(|p| p.0 > 0);
        order.sort_unstable_by_key(|p| std::cmp::Reverse(p.0));
        for (_, t) in order {
            let pile = &piles[t];
            self.walk(&self.laid(at, t as u8), pile, depth + 1, floor, may, kept, run)?;
            if floor.is_some_and(|f| *may <= f) {
                kept.piles[depth] = piles;
                return Ok(());
            }
        }
        kept.piles[depth] = piles;
        // Its key takes the room of about twelve weighted hands.
        if let Some((key, scale)) = fresh
            && !run.stopped()
            && run.take(12)
        {
            run.lost[shard(&key)].lock().expect("unpoisoned").insert(key, (before - *may) / scale);
        }
        Ok(())
    }

    /// The key of a fresh trick, and what its weights were divided by. None when they pass 32 bits.
    fn fresh(&self, at: &End, deals: &[Held]) -> Option<(Fresh, u64)> {
        let mut scale = 0;
        for d in deals {
            scale = gcd(d.weight.into(), scale);
            if scale == 1 {
                break;
            }
        }
        let scale = scale as u64;
        let stands = Stands::new(self.unseen & !at.table.played);
        let mut weights = [0; 90];
        for d in deals {
            let (x, y) = (stands.rank(d.hands[0]), d.hands[1]);
            // The second hand among the six that the first leaves room for: four tiles, by how many of
            // the first hand's lie under each of its own.
            let under = |t: u32| (d.hands[0] & (t - 1)).count_ones() as usize;
            let (low, high) = (y & y.wrapping_neg(), y & (y - 1));
            let place = |t: u32| stands.rank(t) - under(t);
            weights[6 * x + place(low) + place(high) * (place(high) - 1) / 2] = u32::try_from(d.weight / scale).ok()?;
        }
        Some((Fresh { at: *at, weights }, scale))
    }

    /// `at` after the seat to play lays `tile`. The voids shown stay only for seats that read them.
    fn laid(&self, at: &End, tile: u8) -> End {
        let mut next = End { hand: at.hand & !(1 << tile), ..*at };
        next.table.play(&self.rules, tile);
        if !self.mixer.reads_table() {
            next.table.lacks = [0; 4];
        }
        next
    }

    /// Asks the seat to play what it may lay from those of `hands` it has not been asked about, all at once. Returns
    /// the row its answers are in, good until the next call.
    fn learn(&self, table: &Public, hands: impl Iterator<Item = u32>, kept: &mut Kept, run: &mut Run) -> Result<usize> {
        if kept.answers.is_empty() {
            kept.answers.resize(HERE + 1, Vec::new());
        }
        let row = match self.mixer.reads_table() {
            true => HERE,
            false => table.actor() * 29 + table.down().first().map_or(28, |t| usize::from(*t)),
        };
        let answers = &mut kept.answers[row];
        answers.resize(PLACES, None);
        kept.here.drain(..).for_each(|p| answers[p] = None);
        let mut new: List = hands.filter(|h| answers[place(*h)].is_none()).map(|h| (h, 1)).collect();
        if new.is_empty() {
            return Ok(row);
        }
        new.sort_unstable();
        new.dedup();
        let (laws, n) = ask(&self.rules, self.mixer, table, &[], &new)?;
        run.cost.asked += n;
        for ((hand, _), law) in new.iter().zip(laws) {
            let mut few = Few::default();
            few.iter_mut().zip(law.into_iter().filter(|l| l.1 > 0)).for_each(|(f, l)| *f = l);
            answers[place(*hand)] = Some(few);
        }
        if row == HERE {
            kept.here.extend(new.iter().map(|h| place(h.0)));
        }
        Ok(row)
    }

    /// The viewer's last choice: each tile's draws won, summed over the deals from its [`Ends`].
    fn last_choice(&self, at: &End, deals: &[Held], kept: &mut Kept, run: &mut Run) -> Result<u64> {
        if !run.enter() {
            return Ok(0);
        }
        let pool = self.unseen & !at.table.played;
        let stands = Stands::new(pool);
        let mut best = 0;
        for t in bits(legal(&self.rules, at.hand, &at.table)) {
            let end = self.laid(at, t);
            // A state has weight, so there is a first deal; every deal has as many tiles in each hand.
            let ends = self.ends_of(&end, pool.count_ones(), deals[0].hands[0].count_ones(), run);
            self.fill(&end, &stands, deals, &ends, kept, run)?;
            let won = |d: &Held| d.weight * ends.0[stands.deal(&d.hands)].load(Ordering::Relaxed);
            best = best.max(deals.iter().map(won).sum());
        }
        Ok(best)
    }
}
