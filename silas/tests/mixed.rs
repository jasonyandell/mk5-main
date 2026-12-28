// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The weighted-list exact player (`silas::player::mixed`), whose other seats mix their plays, against the
//! atom-by-atom player (`silas::player::solve`), which lists worlds and carries rationals; and, where no
//! seat mixes, against the plain lists (`silas::player::hands`).

mod common;

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use common::brute::{Table, play, position};
use common::{Rng, physics};
use num_rational::BigRational;
use silas::player::hands::{self, Models};
use silas::player::mixed::{EVEN, Mixed, Mixer, Solver, Weighed};
use silas::player::orders::Order;
use silas::player::{Belief, Budget, Library, Root, SeatLaw, SeatModel, Settle, TableType, solve};
use silas::{Auction, Bid, Domino, DominoSet, Frame, Physics, PolicyProgram, Registry, Result, Seat};

const DECLS: [&str; 6] = ["NT", "P5", "P0", "DT", "P3", "P6"];

/// Half a chance on one tile and the rest even: twice the draws of [`EVEN`].
const LEAN: [u64; 8] = [2, 2, 4, 12, 24, 120, 120, 840];

fn mixed(frame: &Frame, seats: [SeatModel; 4], parts: [u64; 8]) -> Mixed {
    let models = Models { seats, auction: frame.auction().clone(), physics: frame.physics().clone() };
    Mixed { models, parts }
}

fn share(v: u128, mass: u128) -> BigRational {
    BigRational::new(v.into(), mass.into())
}

/// A position the seats' laws can reach: lowest tiles, which every law here may play.
fn reached(rng: &mut Rng, decl: &str, viewer: Seat, n: usize) -> Option<Frame> {
    let lowest = |p: &Physics, _: usize, hand, t: Table| play(p, Order::Lowest, hand, t.down);
    let open = |f: &Frame| f.to_make_and_set().0.min(f.to_make_and_set().1) > 0;
    position(rng, decl, &lowest, viewer, n).filter(open)
}

fn atoms(frame: &Frame, seats: [SeatModel; 4], root: Root) -> Vec<BigRational> {
    let library = Library::one(TableType::new("mixed", seats));
    let belief = Belief::new(frame, &library, root).unwrap();
    let solved = solve(frame, &library, &belief, Settle::Decided, Budget { reads: u64::MAX }).unwrap();
    solved.values(&BigRational::from_integer(0.into())).unwrap()
}

#[test]
fn the_weighted_lists_give_what_the_atoms_give() {
    let mut rng = Rng(247);
    let (mut checked, mut uncertain, mut taught) = (0, 0, 0);
    for i in 0..60 {
        let n = [16, 17, 18, 20][i % 4];
        let Some(frame) = reached(&mut rng, DECLS[i / 4 % 6], Seat::ALL[i % 3], n) else { continue };
        let laws = [SeatLaw::UniformLegal, SeatLaw::LeanLow, SeatLaw::Lowest, SeatLaw::LeanHigh, SeatLaw::UniformLegal];
        let seats: [SeatModel; 4] = std::array::from_fn(|s| laws[(i + s) % 5].into());
        let mixer = mixed(&frame, seats.clone(), LEAN);
        let values = |root| {
            let solver = Solver::new(&frame, &mixer, root).unwrap();
            let x = solver.solve(1, 1 << 20, u64::MAX).unwrap();
            // No memory, and more threads, give the same values.
            let bare = solver.solve(3, 0, u64::MAX).unwrap();
            assert_eq!((&bare.actions, bare.mass, bare.cost.hits), (&x.actions, x.mass, 0));
            x.actions.iter().map(|a| share(a.1, x.mass)).collect::<Vec<_>>()
        };
        let read = values(Root::Posterior);
        let flat = values(Root::FiberUniform);
        assert_eq!(read, atoms(&frame, seats.clone(), Root::Posterior), "i {i}");
        assert_eq!(flat, atoms(&frame, seats, Root::FiberUniform), "i {i}");
        let sure = |v: &BigRational| *v == share(0, 1) || *v == share(1, 1);
        uncertain += read.iter().filter(|v| !sure(v)).count();
        taught += usize::from(read != flat);
        checked += 1;
    }
    assert!(checked >= 25 && uncertain >= 25 && taught >= 10, "{checked} {uncertain} {taught}");
}

/// The same seats, claiming to read the whole table, or the record too: then nothing is remembered, and the solve
/// is on lists to the end, never deal by deal.
struct Claims<M> {
    mixer: M,
    record: bool,
}

impl<M: Mixer> Mixer for Claims<M> {
    fn reads_record(&self) -> bool {
        self.record
    }

    fn reads_table(&self) -> bool {
        true
    }

    fn parts(&self, held: usize) -> u64 {
        self.mixer.parts(held)
    }

    fn act(&self, t: &hands::Public, record: &[(u8, u8)], hands: &[u32]) -> Result<Vec<Vec<(u8, u64)>>> {
        self.mixer.act(t, record, hands)
    }
}

/// Wavers between two of its legal tiles, or settles on one: which, and how readily, turns on its hand and on
/// everything the table shows.
struct Restless;

impl Mixer for Restless {
    fn reads_record(&self) -> bool {
        false
    }

    fn reads_table(&self) -> bool {
        true
    }

    fn parts(&self, _: usize) -> u64 {
        4
    }

    fn act(&self, t: &hands::Public, _: &[(u8, u8)], hands: &[u32]) -> Result<Vec<Vec<(u8, u64)>>> {
        let p = physics("P5");
        let lead = t.down().first().map(|t| Domino::ALL[usize::from(*t)]);
        let law = |hand: &u32| {
            let legal = p.legal_plays(DominoSet::from_bits(*hand).unwrap(), lead);
            let legal: Vec<u8> = legal.iter().map(|d| d.index() as u8).collect();
            let mut hasher = DefaultHasher::new();
            (t, hand).hash(&mut hasher);
            let h = hasher.finish() as usize;
            let (i, step, first) = (h % legal.len(), 1 + (h >> 8) % (legal.len() - 1), 1 + (h >> 16) as u64 % 4);
            let mut law = vec![(legal[i], first), (legal[(i + step) % legal.len()], 4 - first)];
            law.retain(|l| l.1 > 0);
            law
        };
        Ok(hands.iter().map(law).collect())
    }
}

/// Solves with the memory and the last two choices deal by deal, then on lists alone.
fn both_ways(frame: &Frame, mixer: impl Mixer, root: Root) -> (Weighed, Weighed) {
    let solved = |m: &dyn Mixer| Solver::new(frame, m, root).unwrap().solve(2, 1 << 20, u64::MAX).unwrap();
    let x = solved(&mixer);
    let lists = solved(&Claims { mixer, record: true });
    assert_eq!(lists.cost.hits, 0);
    (x, lists)
}

/// The last two choices deal by deal, against the lists, at positions past the atoms; and in shares.
#[test]
fn deal_by_deal_and_in_shares_the_values_are_the_same() {
    let mut rng = Rng(325);
    let (mut checked, mut uncertain) = (0, 0);
    for i in 0..40 {
        let Some(frame) = reached(&mut rng, DECLS[i % 6], Seat::ALL[i % 4], [14, 15, 17, 18][i % 4]) else { continue };
        let laws = [SeatLaw::UniformLegal, SeatLaw::LeanLow, SeatLaw::LeanHigh, SeatLaw::UniformLegal];
        let mixer = || mixed(&frame, std::array::from_fn(|s| laws[(i + s) % 4].into()), LEAN);
        let (x, lists) = both_ways(&frame, mixer(), Root::Posterior);
        assert_eq!((&x.actions, x.mass), (&lists.actions, lists.mass), "i {i}");
        let blind = mixer();
        let solver = Solver::new(&frame, &blind, Root::Posterior).unwrap();
        let mut sum: Vec<(Domino, u128)> = x.actions.iter().map(|a| (a.0, 0)).collect();
        for k in 0..3 {
            let part = solver.solve_share((k, 3), 1, 1 << 20, u64::MAX).unwrap();
            assert_eq!(part.mass, x.mass);
            sum.iter_mut().zip(part.actions).for_each(|(s, a)| s.1 += a.1);
        }
        assert_eq!(sum, x.actions, "i {i}");
        for &(lead, wins) in &x.actions {
            let mut total = 0;
            for k in 0..3 {
                let part = solver.solve_lead_share(lead, (k, 3), 1, 1 << 20, u64::MAX).unwrap();
                assert_eq!(part.mass, x.mass);
                assert_eq!(part.actions.len(), 1);
                assert_eq!(part.actions[0].0, lead);
                total += part.actions[0].1;
            }
            assert_eq!(total, wins, "i {i} lead {lead}");
        }
        // Keeping the voids in every key, for seats that do not read them, moves nothing.
        let table = Claims { mixer: blind, record: false };
        let table = Solver::new(&frame, &table, Root::Posterior).unwrap().solve(1, 1 << 20, u64::MAX).unwrap();
        assert_eq!(table.actions, x.actions, "i {i}");
        uncertain += x.actions.iter().filter(|a| a.1 != 0 && a.1 != x.mass).count();
        checked += 1;
    }
    assert!(checked >= 12 && uncertain >= 12, "{checked} {uncertain}");
}

/// Seats that waver by what the table shows, up to four tricks to go: an answer or an outcome carried from one table to
/// another would show.
#[test]
fn seats_that_read_the_table_give_what_the_lists_give() {
    let mut rng = Rng(338);
    let (mut checked, mut uncertain, mut remembered) = (0, 0, 0);
    for i in 0..40 {
        let Some(frame) = reached(&mut rng, "P5", Seat::ALL[i % 4], [13, 14, 16, 17][i % 4]) else { continue };
        let (x, lists) = both_ways(&frame, Restless, Root::FiberUniform);
        assert_eq!((&x.actions, x.mass), (&lists.actions, lists.mass), "i {i}");
        remembered += x.cost.hits;
        uncertain += x.actions.iter().filter(|a| a.1 != 0 && a.1 != x.mass).count();
        checked += 1;
    }
    assert!(checked >= 12 && uncertain >= 20 && remembered > 0, "{checked} {uncertain} {remembered}");
}

/// A seat that never mixes, asked the new way, at positions past the atoms.
#[test]
fn pure_seats_give_what_the_plain_lists_give() {
    let mut rng = Rng(31);
    let mut checked = 0;
    for i in 0..12 {
        let Some(frame) = reached(&mut rng, DECLS[i % 6], Seat::ALL[i % 4], [12, 13][i % 2]) else { continue };
        let laws = [SeatLaw::Lowest, SeatLaw::Highest, SeatLaw::Lowest, SeatLaw::Highest];
        let mixer = mixed(&frame, laws.map(SeatModel::from), [1; 8]);
        let root = Root::FiberUniform;
        let plain = hands::Solver::new(&frame, &mixer.models, root).unwrap().solve(2, 1 << 20, u64::MAX).unwrap();
        let x = Solver::new(&frame, &mixer, root).unwrap().solve(2, 1 << 20, u64::MAX).unwrap();
        let wide: Vec<(Domino, u128)> = plain.actions.iter().map(|a| (a.0, a.1.into())).collect();
        assert_eq!((x.actions, x.mass), (wide, plain.mass.into()), "i {i}");
        checked += 1;
    }
    assert!(checked >= 6, "{checked}");
}

/// A book policy that permits several tiles, each as likely, reading its frame and the record.
#[test]
fn a_policy_that_permits_several_tiles_mixes_them() {
    let mut rng = Rng(9);
    let (mut checked, mut uncertain) = (0, 0);
    for i in 0..12 {
        let Some(frame) = reached(&mut rng, "P5", Seat::S0, [16, 20][i % 2]) else { continue };
        let program: PolicyProgram = include_str!("../examples/book/pounce.silas").parse().unwrap();
        let policy = Arc::new(program.compile(&Registry::standard(), frame.physics()).unwrap());
        let seats: [SeatModel; 4] = std::array::from_fn(|_| SeatModel::permits(policy.clone()));
        let mixer = mixed(&frame, seats.clone(), EVEN);
        let x = Solver::new(&frame, &mixer, Root::FiberUniform).unwrap().solve(4, 1 << 20, u64::MAX).unwrap();
        assert_eq!(x.cost.hits, 0, "a policy that reads the record is never answered from another");
        let values: Vec<BigRational> = x.actions.iter().map(|a| share(a.1, x.mass)).collect();
        assert_eq!(values, atoms(&frame, seats, Root::FiberUniform), "i {i}");
        uncertain += x.actions.iter().filter(|a| a.1 != 0 && a.1 != x.mass).count();
        checked += 1;
    }
    assert!(checked >= 3 && uncertain > 0, "{checked} {uncertain}");
}

/// Loses a draw at every hand it is asked about.
struct Short(Mixed);

impl Mixer for Short {
    fn reads_record(&self) -> bool {
        false
    }

    fn reads_table(&self) -> bool {
        false
    }

    fn parts(&self, held: usize) -> u64 {
        self.0.parts(held)
    }

    fn act(&self, t: &hands::Public, record: &[(u8, u8)], hands: &[u32]) -> Result<Vec<Vec<(u8, u64)>>> {
        let mut laws = self.0.act(t, record, hands)?;
        laws.iter_mut().for_each(|l| l[0].1 -= 1);
        Ok(laws)
    }
}

#[test]
fn chances_that_do_not_add_up_and_roots_too_large_are_refused() {
    let mut rng = Rng(3);
    // Five tricks to go and nothing nearly decided: the solver has to ask.
    let open = |f: &Frame| f.to_make_and_set().0.min(f.to_make_and_set().1) > 10;
    let frame = (0..).find_map(|_| reached(&mut rng, "P4", Seat::S0, 8).filter(open)).unwrap();
    let uniform = || std::array::from_fn(|_| SeatLaw::UniformLegal.into());
    let refused = |e: Result<Weighed>| e.unwrap_err().0;
    let solved = |m: &dyn Mixer, budget| Solver::new(&frame, m, Root::FiberUniform)?.solve(2, 0, budget);

    let e = refused(solved(&mixed(&frame, uniform(), [1; 8]), u64::MAX));
    assert!(e.contains("whole"), "{e}");
    let e = refused(solved(&Short(mixed(&frame, uniform(), EVEN)), u64::MAX));
    assert!(e.contains("splits all"), "{e}");
    let e = refused(solved(&mixed(&frame, uniform(), EVEN.map(|n| n << 40)), u64::MAX));
    assert!(e.contains("128 bits"), "{e}");
    let e = refused(solved(&mixed(&frame, uniform(), EVEN), 1));
    assert!(e.contains("refused"), "{e}");

    // Even chances fit from the opening lead: every deal, times all the draws of 21 tiles.
    let hand = Rng(1).shuffled()[..7].iter().copied().collect();
    let auction = Auction::won_by(Seat::S0, Bid::Points(30)).unwrap();
    let opening = Frame::new(auction, physics("P4"), Seat::S0, hand, vec![]).unwrap();
    let draws: u128 = EVEN.iter().map(|n| u128::from(*n)).product();
    let mixer = mixed(&opening, uniform(), EVEN);
    assert_eq!(Solver::new(&opening, &mixer, Root::FiberUniform).unwrap().mass(), 399_072_960 * draws.pow(3));
}
