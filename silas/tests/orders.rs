// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The mask-belief exact player (`silas::player::orders`) against a second construction
//! (`common/brute.rs`), written from the rules. Then against the
//! horizon ladder (`player::trick1`), a third, at its full horizon.

mod common;

use common::brute::{self, play, position};
use common::{Rng, physics};
use silas::player::orders::{Order, Solver};
use silas::player::trick1::Ladder;
use silas::player::{Root, SeatLaw};
use silas::{Auction, Bid, Frame, Physics, Seat};

const ORDERS: [Order; 3] = [Order::Lowest, Order::Highest, Order::Table];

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
        let rule = |p: &Physics, s: usize, hand, t: brute::Table| play(p, orders[s], hand, t.down);
        let Some(frame) = position(&mut rng, decls[i / 5 % decls.len()], &rule, viewer, n) else { continue };
        let root = if i % 4 < 2 { Root::Posterior } else { Root::FiberUniform };
        let (expected, mass) = brute::solve(&frame, &rule, root);
        let solver = Solver::new(&frame, orders, root).unwrap();
        // A table of any size, and any number of threads, gives the same values.
        let x = solver.solve(1, 20, u64::MAX).unwrap();
        let tiny = solver.solve(3, 0, u64::MAX).unwrap();
        assert_eq!((&x.actions, x.mass), (&tiny.actions, tiny.mass));
        assert_eq!(x.mass, mass, "i {i}: the mass is the deals the record allows");
        let one = x.actions[i % x.actions.len()];
        let alone = solver.solve_among(1 << one.0.index(), 2, 16, u64::MAX).unwrap();
        assert_eq!(alone.actions, [one], "a tile solved alone");
        let shares: Vec<_> = (0..3).map(|k| solver.solve_share(one.0, (k, 3), 2, 16, u64::MAX).unwrap()).collect();
        let sums = (shares.iter().map(|s| s.actions[0].1).sum::<u64>(), shares.iter().map(|s| s.mass).sum::<u64>());
        assert_eq!(sums, (one.1, x.mass), "a tile solved in shares");
        assert_eq!(x.actions, expected, "i {i} {orders:?} {root:?}");
        uncertain += x.actions.iter().filter(|a| a.1 != 0 && a.1 != x.mass).count();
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
    let lowest = |p: &Physics, _: usize, hand, t: brute::Table| play(p, Order::Lowest, hand, t.down);
    let mut refused = 0;
    for _ in 0..40 {
        let Some(frame) = position(&mut rng, "P4", &lowest, Seat::S0, 4) else { continue };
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
