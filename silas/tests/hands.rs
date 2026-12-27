// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The list-belief exact player (`silas::player::hands`), whose other seats read their own
//! hands, against listing every deal (`common/brute.rs`); against the mask solver on the
//! public orders both can play; and with the book's policies in the seats, against the
//! atom-by-atom player (`silas::player::solve`).

mod common;

use std::sync::Arc;

use common::brute::{self, Table, position};
use common::{Rng, physics};
use num_rational::BigRational;
use silas::player::hands::{Models, Public, Reader, Solver};
use silas::player::orders::{self, Order};
use silas::player::{Belief, Budget, Library, Root, SeatLaw, SeatModel, Settle, TableType, solve};
use silas::{Domino, DominoSet, Physics, PolicyProgram, Registry, Result, Seat};

/// A player who counts: it reads its own hand, the tiles gone and the suits shown out.
/// Leading, a tile nothing unseen can beat, if it has one; else from its longest suit, away
/// from a suit the next seat has shown out of. Following, points to a partner who is winning;
/// else its cheapest winner; else the tile whose suit it holds least of.
fn counter(p: &Physics, seat: usize, hand: DominoSet, t: Table) -> Domino {
    let legal = p.legal_plays(hand, t.down.first().copied());
    let suit = |d: Domino| p.incidence(p.led_context(d));
    let long = |d: Domino| hand.intersection(suit(d)).len();
    let Some(lead) = t.down.first() else {
        let unseen = DominoSet::FULL.difference(t.gone).difference(hand);
        let boss = |d: &Domino| p.threat(*d).intersection(unseen).is_empty();
        if let Some(d) = legal.iter().filter(boss).max_by_key(|d| (p.count(*d), d.index())) {
            return d;
        }
        let ruffed = |d: Domino| t.lacks[(seat + 1) % 4].contains(d);
        return legal.iter().min_by_key(|d| (ruffed(*d), usize::MAX - long(*d), p.count(*d), d.index())).unwrap();
    };
    let q = p.led_context(*lead);
    let strength = |d: Domino| p.trick_key(d, q);
    let best = (1..t.down.len()).fold(0, |b, i| if strength(t.down[i]) > strength(t.down[b]) { i } else { b });
    if best + 2 == t.down.len() {
        return legal.iter().max_by_key(|d| (p.count(*d), d.index())).unwrap();
    }
    let winners = legal.iter().filter(|d| strength(*d) > strength(t.down[best]));
    winners
        .min_by_key(|d| (strength(*d), d.index()))
        .unwrap_or_else(|| legal.iter().min_by_key(|d| (long(*d), p.count(*d), d.index())).unwrap())
}

/// A test's rule as a reader, one hand at a time.
struct Asked<F>(Physics, F);

impl<F: Fn(&Physics, usize, DominoSet, Table) -> Domino + Sync> Reader for Asked<F> {
    fn reads_record(&self) -> bool {
        false
    }

    fn act(&self, table: &Public, record: &[(u8, u8)], hands: &[u32], tiles: &mut Vec<u8>) -> Result<()> {
        assert!(record.is_empty(), "a reader that does not read the record is not shown one");
        let set = |b| DominoSet::from_bits(b).unwrap();
        let down: Vec<Domino> = table.down().iter().map(|t| Domino::ALL[*t as usize]).collect();
        let t = Table { gone: set(table.played), down: &down, lacks: table.lacks.map(set) };
        tiles.extend(hands.iter().map(|h| (self.1)(&self.0, table.actor(), set(*h), t).index() as u8));
        Ok(())
    }
}

#[test]
fn the_lists_solve_what_listing_every_deal_solves() {
    let decls = ["NT", "P5", "P0", "DT", "P3", "P6"];
    let mut rng = Rng(105);
    let (mut checked, mut uncertain, mut read) = (0, 0, 0);
    for i in 0..150 {
        let n = [12, 13, 14, 16, 18][i % 5];
        let decl = decls[i / 5 % decls.len()];
        let Some(frame) = position(&mut rng, decl, &counter, Seat::ALL[i % 4], n) else { continue };
        let root = if i % 4 < 2 { Root::Posterior } else { Root::FiberUniform };
        let (expected, mass) = brute::solve(&frame, &counter, root);
        let reader = Asked(physics(decl), counter);
        let solver = Solver::new(&frame, &reader, root).unwrap();
        let x = solver.solve(1, 1 << 24, u64::MAX).unwrap();
        assert_eq!((&x.actions, x.mass), (&expected, mass), "i {i} {root:?}");
        // No memory, and more threads, give the same values.
        let bare = solver.solve(3, 0, u64::MAX).unwrap();
        assert_eq!((&bare.actions, bare.mass, bare.cost.hits), (&expected, mass, 0));
        let one = x.actions[i % x.actions.len()];
        assert_eq!(solver.solve_among(1 << one.0.index(), 2, 1 << 20, u64::MAX).unwrap().actions, [one]);
        // Shares of one lead add up to it.
        let lead = solver.open_lead(one.0).unwrap();
        let shares: Vec<_> =
            (0..3).map(|k| solver.solve_share(&lead, (k, 3), 1, 1 << 20, u64::MAX).unwrap()).collect();
        let sums = shares.iter().fold((0, 0), |s, x| (s.0 + x.actions[0].1, s.1 + x.mass));
        assert_eq!(sums, (one.1, mass), "i {i}");
        uncertain += x.actions.iter().filter(|a| a.1 != 0 && a.1 != x.mass).count();
        // The record must have taught the viewer more than its voids do.
        read += usize::from(root == Root::Posterior && u128::from(mass) < frame.count_worlds());
        checked += 1;
    }
    assert!(checked >= 60 && uncertain >= 60 && read >= 20, "{checked} {uncertain} {read}");
}

/// Public orders are the special case: with five or six tricks to go, past what listing deals
/// can check, the lists give the masks' values.
#[test]
fn public_orders_give_what_the_masks_give() {
    let orders = [Order::Lowest, Order::Table, Order::Highest, Order::Table];
    let ordered = |p: &Physics, s: usize, hand, t: Table| brute::play(p, orders[s], hand, t.down);
    let mut rng = Rng(77);
    let mut checked = 0;
    for (i, n) in [4, 8, 8, 9, 10, 11, 12, 12].into_iter().enumerate() {
        let decl = ["P2", "NT", "P6", "DT"][i % 4];
        let Some(frame) = position(&mut rng, decl, &ordered, Seat::ALL[i % 4], n) else { continue };
        let masks = orders::Solver::new(&frame, orders, Root::Posterior).unwrap().solve(2, 20, u64::MAX).unwrap();
        let reader = Asked(physics(decl), ordered);
        let lists = Solver::new(&frame, &reader, Root::Posterior).unwrap().solve(2, 1 << 24, u64::MAX).unwrap();
        assert_eq!((lists.actions, lists.mass), (masks.actions, masks.mass), "i {i}");
        checked += 1;
    }
    assert!(checked >= 6, "{checked}");
}

fn policy(source: &str, p: &Physics) -> SeatModel {
    let program: PolicyProgram = source.parse().unwrap();
    SeatModel::policy(Arc::new(program.compile(&Registry::standard(), p).unwrap()))
}

/// The book's policies in the seats, each reading its own frame, record and all. The other
/// player lists worlds and carries rationals; the values are the same.
#[test]
fn book_policies_give_what_the_atoms_give() {
    let p = physics("P5");
    let pounce = policy(include_str!("../examples/book/pounce.silas"), &p);
    let low = policy(include_str!("../examples/book/follow-low.silas"), &p);
    let lowest = |p: &Physics, _: usize, hand, t: Table| brute::play(p, Order::Lowest, hand, t.down);
    let mut rng = Rng(9);
    let (mut checked, mut uncertain) = (0, 0);
    for i in 0..12 {
        let Some(frame) = position(&mut rng, "P5", &lowest, Seat::S0, [16, 20][i % 2]) else { continue };
        let seats = [SeatModel::from(SeatLaw::Lowest), pounce.clone(), low.clone(), pounce.clone()];
        let library = Library::one(TableType::new("book", seats.clone()));
        let belief = Belief::new(&frame, &library, Root::FiberUniform).unwrap();
        let budget = Budget { reads: u64::MAX };
        let atoms = solve(&frame, &library, &belief, Settle::Decided, budget).unwrap();
        let reader = Models { seats, auction: frame.auction().clone(), physics: p.clone() };
        let x = Solver::new(&frame, &reader, Root::FiberUniform).unwrap().solve(4, 1 << 20, u64::MAX).unwrap();
        assert_eq!(x.mass, belief.worlds() as u64);
        assert_eq!(x.cost.hits, 0, "a policy that reads the record is never answered from another");
        let share = |v: u64| BigRational::new(v.into(), x.mass.into());
        let values: Vec<BigRational> = x.actions.iter().map(|a| share(a.1)).collect();
        if !frame.to_make_and_set().0.min(frame.to_make_and_set().1).eq(&0) {
            assert_eq!(values, atoms.values(&BigRational::from_integer(0.into())).unwrap(), "i {i}");
            uncertain += x.actions.iter().filter(|a| a.1 != 0 && a.1 != x.mass).count();
            checked += 1;
        }
    }
    assert!(checked >= 3 && uncertain > 0, "{checked} {uncertain}");
}

/// A reader that breaks its promises is refused, and so is a budget too small.
#[test]
fn bad_answers_mixtures_and_small_budgets_are_refused() {
    let p = physics("P4");
    let mut rng = Rng(3);
    // Five tricks to go, and nothing decided: the solver has to ask, and has thousands of states.
    let open = |f: &silas::Frame| f.to_make_and_set().0.min(f.to_make_and_set().1) > 10;
    let frame = (0..).find_map(|_| position(&mut rng, "P4", &counter, Seat::S0, 8).filter(open)).unwrap();
    let illegal = Asked(p.clone(), |_: &Physics, _: usize, hand: DominoSet, _: Table| {
        DominoSet::FULL.difference(hand).iter().next().unwrap()
    });
    let refused = |e: Result<_>| e.map(|_: silas::player::orders::Exact| ()).unwrap_err().0;
    let e = refused(Solver::new(&frame, &illegal, Root::FiberUniform).unwrap().solve(2, 0, u64::MAX));
    assert!(e.contains("legal"), "{e}");
    let mixed = Models {
        seats: std::array::from_fn(|_| SeatLaw::UniformLegal.into()),
        auction: frame.auction().clone(),
        physics: p.clone(),
    };
    let e = refused(Solver::new(&frame, &mixed, Root::FiberUniform).unwrap().solve(2, 0, u64::MAX));
    assert!(e.contains("mixes"), "{e}");
    let reader = Asked(p, counter);
    let e = refused(Solver::new(&frame, &reader, Root::FiberUniform).unwrap().solve(1, 0, 1));
    assert!(e.contains("refused"), "{e}");
}
