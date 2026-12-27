// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The mask-belief exact player (`silas::player::orders`) against a second construction
//! written here from the rules: list every deal, keep those whose seats would have played
//! the record, and solve by grouping deals on what the viewer sees. Then against the
//! horizon ladder (`player::trick1`), a third, at its full horizon.

mod common;

use std::collections::BTreeMap;

use common::{Rng, physics};
use silas::player::orders::{Order, Solver};
use silas::player::trick1::Ladder;
use silas::player::{Root, SeatLaw};
use silas::{Auction, Bid, Domino, DominoSet, Frame, Physics, Seat};

const ORDERS: [Order; 3] = [Order::Lowest, Order::Highest, Order::Table];

/// The tile a seat plays from `hand` on the tiles `down`, said the plain way.
fn play(p: &Physics, order: Order, hand: DominoSet, down: &[Domino]) -> Domino {
    let legal: Vec<Domino> = p.legal_plays(hand, down.first().copied()).iter().collect();
    let fewest = |ts: &[Domino]| *ts.iter().min_by_key(|d| (p.count(**d), d.index())).unwrap();
    match order {
        Order::Lowest => legal[0],
        Order::Highest => legal[legal.len() - 1],
        Order::Table => {
            let Some(lead) = down.first() else {
                let doubles: Vec<Domino> = legal.iter().copied().filter(|d| d.is_double()).collect();
                return doubles.last().copied().unwrap_or_else(|| fewest(&legal));
            };
            let q = p.led_context(*lead);
            let strength = |d: Domino| p.trick_key(d, q);
            let mut best = 0;
            for i in 1..down.len() {
                if strength(down[i]) > strength(down[best]) {
                    best = i;
                }
            }
            if down.len() >= 2 && best == down.len() - 2 {
                return *legal.iter().min_by_key(|d| (std::cmp::Reverse(p.count(**d)), d.index())).unwrap();
            }
            let winners = legal.iter().copied().filter(|d| strength(*d) > strength(down[best]));
            winners.min_by_key(|d| (strength(*d), d.index())).unwrap_or_else(|| fewest(&legal))
        }
    }
}

/// The whole hand in one world.
#[derive(Clone)]
struct World {
    hands: [DominoSet; 4],
}

struct Brute<'a> {
    p: &'a Physics,
    orders: [Order; 4],
    viewer: usize,
    declaring: usize,
    threshold: u32,
}

impl Brute<'_> {
    /// The most worlds of `worlds`, which share everything the viewer sees, that one plan wins.
    fn best(&self, worlds: &[World], leader: usize, down: &[Domino], banked: [u32; 2]) -> usize {
        if down.len() == 4 {
            let taker = Seat::ALL[leader].plus(0);
            let taker = self.p.trick_winner(taker, [down[0], down[1], down[2], down[3]]).index();
            let mut b = banked;
            b[taker % 2] += self.p.trick_points([down[0], down[1], down[2], down[3]]);
            return self.best(worlds, taker, &[], b);
        }
        let mine = self.viewer % 2 == self.declaring;
        if banked[self.declaring] >= self.threshold {
            return if mine { worlds.len() } else { 0 };
        }
        if banked[1 - self.declaring] > self.p.total_points() - self.threshold {
            return if mine { 0 } else { worlds.len() };
        }
        let seat = (leader + down.len()) % 4;
        let after = |t: Domino, group: &[World]| {
            let next: Vec<World> = group
                .iter()
                .map(|w| {
                    let mut w = w.clone();
                    w.hands[seat].remove(t);
                    w
                })
                .collect();
            self.best(&next, leader, &[down, &[t]].concat(), banked)
        };
        if seat == self.viewer {
            let legal = self.p.legal_plays(worlds[0].hands[seat], down.first().copied());
            return legal.iter().map(|t| after(t, worlds)).max().unwrap();
        }
        let mut groups: BTreeMap<usize, Vec<World>> = BTreeMap::new();
        for w in worlds {
            let t = play(self.p, self.orders[seat], w.hands[seat], down);
            groups.entry(t.index()).or_default().push(w.clone());
        }
        groups.into_iter().map(|(t, g)| after(Domino::from_index(t).unwrap(), &g)).sum()
    }
}

/// A seeded deal played to the viewer's turn once `n` tiles are down, the others by their
/// orders and the viewer at random.
fn position(rng: &mut Rng, decl: &str, orders: [Order; 4], viewer: Seat, n: usize) -> Option<Frame> {
    let deck = rng.shuffled();
    let hands: [DominoSet; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().copied().collect());
    let p = physics(decl);
    let declarer = Seat::ALL[rng.below(4)];
    let auction = Auction::won_by(declarer, Bid::Points(30 + rng.below(5) as u32)).unwrap();
    let mut frame = Frame::new(auction.clone(), p.clone(), declarer, hands[declarer.index()], vec![]).unwrap();
    while frame.plays().len() < n || frame.next_actor() != Some(viewer) {
        let s = frame.next_actor()?;
        let hand = hands[s.index()].difference(frame.played());
        let d = if s == viewer {
            let l: Vec<Domino> = p.legal_plays(hand, frame.lead()).iter().collect();
            l[rng.below(l.len())]
        } else {
            play(&p, orders[s.index()], hand, frame.prefix())
        };
        frame = frame.after(d).unwrap();
    }
    Frame::new(auction, p, viewer, hands[viewer.index()], frame.plays().to_vec()).ok()
}

/// The deals of the frame whose other seats would have played its record.
fn consistent(frame: &Frame, orders: [Order; 4], root: Root) -> Vec<World> {
    let p = frame.physics();
    frame
        .worlds()
        .map(|w| World { hands: Seat::ALL.map(|s| w.hand(s)) })
        .filter(|w| {
            let mut held = w.hands;
            for (s, d) in frame.history() {
                held[s.index()].insert(*d);
            }
            root == Root::FiberUniform
                || frame.tricks().all(|trick| {
                    let mut down = Vec::new();
                    trick.iter().all(|(s, d)| {
                        let i = s.index();
                        let ok = *s == frame.viewer() || play(p, orders[i], held[i], &down) == *d;
                        held[i].remove(*d);
                        down.push(*d);
                        ok
                    })
                })
        })
        .collect()
}

#[test]
fn the_masks_solve_what_listing_every_deal_solves() {
    let decls = ["NT", "P5", "P0", "DT", "P3", "P6"];
    let mut rng = Rng(4242);
    let (mut checked, mut uncertain, mut against_ladder) = (0, 0, 0);
    for i in 0..150 {
        let viewer = Seat::ALL[i % 4];
        // One order at every seat, or a different one at each.
        let orders = if i % 6 < 3 { [ORDERS[i % 3]; 4] } else { std::array::from_fn(|s| ORDERS[(s + i) % 3]) };
        let n = [12, 13, 14, 16, 18][i % 5];
        let Some(frame) = position(&mut rng, decls[i / 5 % decls.len()], orders, viewer, n) else { continue };
        let root = if i % 4 < 2 { Root::Posterior } else { Root::FiberUniform };
        let p = frame.physics();
        let worlds = consistent(&frame, orders, root);
        let brute = Brute {
            p,
            orders,
            viewer: viewer.index(),
            declaring: frame.contract().declarer().team().index(),
            threshold: frame.contract().threshold(),
        };
        let solver = Solver::new(&frame, orders, root).unwrap();
        // A table of any size, and any number of threads, gives the same values.
        let x = solver.solve(1, 20, u64::MAX).unwrap();
        let tiny = solver.solve(3, 0, u64::MAX).unwrap();
        assert_eq!((&x.actions, x.mass), (&tiny.actions, tiny.mass));
        assert_eq!(x.mass, worlds.len() as u64, "i {i}: the mass is the deals the record allows");
        let one = x.actions[i % x.actions.len()];
        let alone = solver.solve_among(1 << one.0.index(), 2, 16, u64::MAX).unwrap();
        assert_eq!(alone.actions, [one], "a tile solved alone");
        let legal = p.legal_plays(worlds[0].hands[viewer.index()], frame.lead());
        assert_eq!(x.actions.iter().map(|a| a.0).collect::<DominoSet>(), legal);
        let banked = frame.banked();
        for (t, v) in &x.actions {
            let next: Vec<World> = worlds
                .iter()
                .map(|w| {
                    let mut w = w.clone();
                    w.hands[viewer.index()].remove(*t);
                    w
                })
                .collect();
            let down = [frame.prefix(), &[*t]].concat();
            let expected = brute.best(&next, frame.leader().index(), &down, banked);
            assert_eq!(*v, expected as u64, "i {i} {orders:?} {root:?}: {t}");
            uncertain += usize::from(*v != 0 && *v != x.mass);
        }
        if !orders.contains(&Order::Table) {
            let laws = orders.map(|o| if o == Order::Lowest { SeatLaw::Lowest } else { SeatLaw::Highest });
            let rung = Ladder::new(&frame, laws, root).unwrap().solve(6, 2, u64::MAX).unwrap();
            let exact: Vec<_> = x.actions.iter().map(|(t, v)| (*t, *v, *v)).collect();
            assert_eq!((rung.actions, rung.mass), (exact, x.mass));
            against_ladder += 1;
        }
        checked += 1;
    }
    assert!(checked >= 60 && uncertain >= 60 && against_ladder >= 20, "{checked} {uncertain} {against_ladder}");
}

/// A record the orders could not have made is refused, and so is a budget too small.
#[test]
fn impossible_records_and_small_budgets_are_refused() {
    let mut rng = Rng(9);
    let low = [Order::Lowest; 4];
    let mut refused = 0;
    for _ in 0..40 {
        let Some(frame) = position(&mut rng, "P4", low, Seat::S0, 4) else { continue };
        assert!(Solver::new(&frame, low, Root::Posterior).unwrap().mass() > 0);
        refused += usize::from(Solver::new(&frame, [Order::Highest; 4], Root::Posterior).is_err());
    }
    assert!(refused > 0);
    let opening = Frame::new(
        Auction::won_by(Seat::S0, Bid::Points(30)).unwrap(),
        physics("P4"),
        Seat::S0,
        rng.shuffled()[..7].iter().copied().collect(),
        vec![],
    );
    let solver = Solver::new(&opening.unwrap(), low, Root::Posterior).unwrap();
    assert_eq!(solver.mass(), 399_072_960);
    assert!(solver.solve(2, 14, 1 << 16).is_err());
}
