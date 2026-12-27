// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The exact player (`silas::player`): its course builder against the note's ending, its
//! values against a second construction written apart from it (`player::recount`), its
//! re-planning against its own plan (Bayes and Bellman), and its determinism.

mod common;

use std::sync::Arc;

use common::{Rng, physics, tile, tiles};
use num_rational::BigRational;
use num_traits::{One, Zero};
use silas::family::{Affine, Reach, representatives};
use silas::player::{
    Belief, Budget, Library, PolicyMode, Root, SeatKernel, SeatLaw, SeatModel, Settle, Solved, TableType, play_hand,
    recount, solve,
};
use silas::quotient::Interface;
use silas::{Auction, Bid, Domino, DominoSet, Frame, PolicyProgram, Registry, Seat, World};

type Q = BigRational;

fn q(n: i64, d: i64) -> Q {
    Q::new(n.into(), d.into())
}

const BUDGET: Budget = Budget { reads: 100_000_000 };

/// The note's ending (`tests/controller.rs`): seat 3 at 31 no-trump before its trick-4 play.
fn note_frame() -> Frame {
    let plays =
        ["6-3", "6-1", "6-4", "6-0", "0-0", "2-2", "5-0", "2-0", "4-3", "4-2", "4-0", "5-4", "1-1", "3-0", "3-3"]
            .iter()
            .map(|s| tile(s))
            .collect();
    let dealt = tiles(&["6-3", "5-0", "4-0", "2-1", "5-1", "4-1", "3-1"]);
    Frame::new(Auction::won_by(Seat::S3, Bid::Points(31)).unwrap(), physics("NT"), Seat::S3, dealt, plays).unwrap()
}

/// The note's family: the partner (seat 1) Low with probability 1 - p, High with p; the
/// opponents low.
fn note_library() -> Library {
    let low = TableType::all(SeatLaw::Lowest);
    let mut high = TableType::all(SeatLaw::Lowest);
    high.name = "partner-high".to_string();
    high.seats[Seat::S1.index()] = SeatLaw::Highest;
    Library::new(vec![low, high], vec![Affine::new(Q::one(), Q::zero()), Affine::new(Q::zero(), Q::one())]).unwrap()
}

fn uniform() -> Library {
    Library::one(TableType::all(SeatLaw::UniformLegal))
}

/// The table leans low (each other seat half the time its lowest legal tile, otherwise
/// uniform) with probability 1 - p, high with p: every record is possible.
fn lean() -> Library {
    Library::new(
        vec![TableType::all(SeatLaw::LeanLow), TableType::all(SeatLaw::LeanHigh)],
        vec![Affine::new(Q::one(), Q::zero()), Affine::new(Q::zero(), Q::one())],
    )
    .unwrap()
}

/// The second construction agrees with the player in every class: the record's mass, each
/// root tile's value, the maximizing set. Returns the classes checked.
fn recounted(frame: &Frame, library: &Library, root: Root, solved: &Solved) -> usize {
    recounted_at_most(frame, library, root, solved, usize::MAX)
}

/// As [`recounted`], at no more than `cap` classes: the first, the last, and every
/// `len / cap`-th between.
fn recounted_at_most(frame: &Frame, library: &Library, root: Root, solved: &Solved, cap: usize) -> usize {
    let f = &solved.family;
    let all =
        if library.constant() { vec![Q::zero()] } else { representatives(&f.thresholds(&f.reachable(&[solved.root]))) };
    let step = all.len().div_ceil(cap).max(1);
    let mut reps: Vec<&Q> = all.iter().step_by(step).collect();
    if reps.last() != all.last().as_ref() {
        reps.push(all.last().unwrap());
    }
    let mut n = 0;
    for r in reps {
        let mass = f.choice(solved.root).mass.at(r);
        if mass.is_zero() {
            continue;
        }
        let (m, v) = recount::values(frame, library, root, r).unwrap();
        assert_eq!(m, mass, "mass at {r}");
        assert_eq!(v.iter().map(|(d, _)| *d).collect::<Vec<_>>(), solved.menu());
        assert_eq!(v.into_iter().map(|(_, x)| x).collect::<Vec<_>>(), solved.values(r).unwrap(), "values at {r}");
        n += 1;
    }
    n
}

#[test]
fn the_players_course_is_the_notes_ending_and_its_767_state_controller() {
    let frame = note_frame();
    let library = note_library();
    let belief = Belief::new(&frame, &library, Root::FiberUniform).unwrap();
    assert_eq!((belief.worlds(), belief.atoms()), (560, 1_120));
    let solved = solve(&frame, &library, &belief, Settle::Hand, BUDGET).unwrap();
    let f = &solved.family;
    assert_eq!(f.len(), 24_089);
    let all: Vec<usize> = (0..f.len()).collect();
    let thresholds = f.thresholds(&all);
    assert_eq!(
        thresholds,
        [
            (1, 16),
            (1, 7),
            (2, 11),
            (1, 5),
            (1, 4),
            (1, 3),
            (2, 5),
            (5, 12),
            (3, 7),
            (1, 2),
            (7, 13),
            (4, 7),
            (2, 3),
            (8, 11)
        ]
        .map(|(n, d)| q(n, d))
    );
    let reps = representatives(&thresholds);
    assert_eq!(reps.len(), 31);
    assert!(reps.iter().all(|p| solved.best(p) == vec![tile("2-1")]));
    let (course, roots) = f.controller(solved.root, &reps, Reach::Every).unwrap();
    let raw = course.quotient(Interface::Raw).unwrap();
    assert_eq!((raw.states, raw.ladder_of(&roots)), (767, vec![1, 18, 31, 31]));
    let fork = course.quotient(Interface::Fork).unwrap();
    assert_eq!((fork.states, fork.ladder_of(&roots)), (76, vec![1, 3, 22, 22]));
    // The second construction agrees in all 31 classes.
    assert_eq!(recounted(&frame, &library, Root::FiberUniform, &solved), 31);
}

/// Settling as soon as the contract is decided changes the course, never a value.
#[test]
fn settling_when_decided_keeps_every_value() {
    let frame = note_frame();
    let library = note_library();
    let belief = Belief::new(&frame, &library, Root::FiberUniform).unwrap();
    let hand = solve(&frame, &library, &belief, Settle::Hand, BUDGET).unwrap();
    let decided = solve(&frame, &library, &belief, Settle::Decided, BUDGET).unwrap();
    assert!(decided.family.len() < hand.family.len());
    assert_eq!(decided.family.value(decided.root), hand.family.value(hand.root));
}

/// Under the exact posterior the note's record is impossible for both of the note's types
/// (no other seat played only its lowest, nor the partner only its highest), so the player
/// refuses rather than act on an empty belief. Under the uniform-legal kernel every world
/// of the fiber lives, and the posterior is not the fiber's uniform measure.
#[test]
fn the_posterior_reads_the_record() {
    let frame = note_frame();
    let e = Belief::new(&frame, &note_library(), Root::Posterior).err().unwrap();
    assert!(e.0.contains("probability zero"), "{}", e.0);
    let library = uniform();
    let belief = Belief::new(&frame, &library, Root::Posterior).unwrap();
    assert_eq!((belief.worlds(), belief.atoms()), (560, 560));
    assert_eq!(belief.mass(), Affine::new(q(1, 384), q(1, 384)));
    let exact = solve(&frame, &library, &belief, Settle::Decided, BUDGET).unwrap();
    let flat = Belief::new(&frame, &library, Root::FiberUniform).unwrap();
    let walt_kind = solve(&frame, &library, &flat, Settle::Decided, BUDGET).unwrap();
    let p = Q::zero();
    assert_eq!(
        exact.values(&p).unwrap(),
        vec![q(150_523, 311_040), q(24_533, 51_840), q(31_717, 103_680), q(153_337, 311_040)]
    );
    assert_eq!(
        walt_kind.values(&p).unwrap(),
        vec![q(415, 896), q(54_557, 120_960), q(75_883, 241_920), q(14_293, 30_240)]
    );
    assert_eq!((exact.best(&p), walt_kind.best(&p)), (vec![tile("5-1")], vec![tile("5-1")]));
    assert_eq!((exact.counts.choices, exact.counts.reads), (362_446, 1_735_486));
    assert_eq!(recounted(&frame, &library, Root::Posterior, &exact), 1);
    assert_eq!(recounted(&frame, &library, Root::FiberUniform, &walt_kind), 1);
}

/// The full deal behind a frame: its first world, with every played tile given back.
fn truth(frame: &Frame) -> World {
    let w = frame.physics().worlds(frame.kernel()).next().unwrap();
    let mut hands = Seat::ALL.map(|s| w.hand(s));
    for &(s, d) in frame.history() {
        hands[s.index()].insert(d);
    }
    World::deal(hands).unwrap()
}

/// Every decision after the first is the previous course's child: the fresh posterior's
/// mass is the child's mass and the fresh maximizing set is the child's (Bayes' rule and
/// Bellman's, checked at every turn). The belief that ignores the likelihood does not
/// have this property in general.
#[test]
fn replanning_from_the_posterior_is_the_plan() {
    let frame = note_frame();
    let library = uniform();
    let world = truth(&frame);
    let p = Q::zero();
    for seed in 0..6 {
        let mut walls = 0;
        let played =
            play_hand(&frame, &world, &library, 0, &p, Root::Posterior, Settle::Decided, BUDGET, seed, |_, _, _| {
                walls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(played.history.len(), Domino::COUNT);
        assert!(played.decisions >= 1 && played.decisions == walls);
        assert_eq!(played.consistent, played.decisions - 1, "seed {seed}");
    }
}

/// The same frame, library and prior give the same values, sets and counts.
#[test]
fn the_player_is_deterministic() {
    let frame = note_frame();
    let library = note_library();
    let run = || {
        let b = Belief::new(&frame, &library, Root::FiberUniform).unwrap();
        let s = solve(&frame, &library, &b, Settle::Decided, BUDGET).unwrap();
        (s.family.value(s.root).to_vec(), s.counts)
    };
    assert_eq!(run(), run());
}

/// A budget of kernel reads refuses; it never truncates.
#[test]
fn a_budget_refuses() {
    let frame = note_frame();
    let library = uniform();
    let b = Belief::new(&frame, &library, Root::Posterior).unwrap();
    let e = solve(&frame, &library, &b, Settle::Decided, Budget { reads: 10_000 }).err().unwrap();
    assert!(e.0.contains("kernel reads"), "{}", e.0);
}

/// Seeded deals played by every seat uniformly at random to two or three tricks left; at
/// each, the player and the second construction agree: under the exact posterior of the
/// uniform-legal kernel and under the note's two-type family on the fiber in every class, and
/// at a quarter of them under the leaning mixture's posterior at three classes or more.
#[test]
fn the_second_construction_agrees_on_random_endgames() {
    let decls = ["NT", "P5", "P0", "DT", "P3"];
    let mut rng = Rng(42);
    let (mut positions, mut classes, mut mixed) = (0, 0, 0);
    for k in 0..20 {
        let deck = rng.shuffled();
        let hands: [DominoSet; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().copied().collect());
        let p = physics(decls[k % decls.len()]);
        let declarer = Seat::ALL[k % 4];
        let auction = Auction::won_by(declarer, Bid::Points(30 + (k % 5) as u32)).unwrap();
        let n = if k % 2 == 0 { 16 } else { 20 };
        let mut frame = Frame::new(auction.clone(), p.clone(), declarer, hands[declarer.index()], vec![]).unwrap();
        while frame.plays().len() < n {
            let s = frame.next_actor().unwrap();
            let legal: Vec<Domino> =
                p.legal_plays(hands[s.index()].difference(frame.played()), frame.lead()).iter().collect();
            let d = legal[rng.below(legal.len())];
            frame = frame.after(d).unwrap();
        }
        let viewer = frame.next_actor().unwrap();
        let frame = Frame::new(auction, p, viewer, hands[viewer.index()], frame.plays().to_vec()).unwrap();
        for (library, root) in [(uniform(), Root::Posterior), (note_library(), Root::FiberUniform)] {
            let b = Belief::new(&frame, &library, root).unwrap();
            let s = solve(&frame, &library, &b, Settle::Decided, BUDGET).unwrap();
            classes += recounted(&frame, &library, root, &s);
        }
        if k % 4 == 1 {
            let library = lean();
            let b = Belief::new(&frame, &library, Root::Posterior).unwrap();
            let s = solve(&frame, &library, &b, Settle::Decided, BUDGET).unwrap();
            mixed += recounted_at_most(&frame, &library, Root::Posterior, &s, 3);
        }
        positions += 1;
    }
    assert_eq!(positions, 20);
    assert!(classes >= 40, "{classes}");
    assert!(mixed >= 10, "{mixed}");
}

const POUNCE_BOOK: &str = include_str!("../examples/book/pounce.silas");
const FOLLOW_LOW_BOOK: &str = include_str!("../examples/book/follow-low.silas");

fn compile_book(source: &str, phys: &silas::Physics) -> Arc<silas::CompiledPolicy> {
    let prog: PolicyProgram = source.parse().unwrap();
    Arc::new(prog.compile(&Registry::standard(), phys).unwrap())
}

/// Exact tremble `(1 - 1/2) * Lowest + (1/2) * UniformLegal` is identical to `SeatLaw::LeanLow`
/// (and likewise for `Highest` / `LeanHigh`) in posterior mass, root values, and `recount`.
#[test]
fn tremble_matches_lean_law_exactly() {
    assert!(SeatModel::from(SeatLaw::Lowest).tremble(q(-1, 2)).is_err());
    assert!(SeatModel::from(SeatLaw::Lowest).tremble(q(3, 2)).is_err());

    let frame = {
        let mut rng = Rng(17);
        let deck = rng.shuffled();
        let hands: [DominoSet; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().copied().collect());
        let p = physics("NT");
        let auction = Auction::won_by(Seat::S0, Bid::Points(30)).unwrap();
        let mut f = Frame::new(auction.clone(), p.clone(), Seat::S0, hands[0], vec![]).unwrap();
        while f.plays().len() < 20 {
            let s = f.next_actor().unwrap();
            let legal: Vec<Domino> = p.legal_plays(hands[s.index()].difference(f.played()), f.lead()).iter().collect();
            f = f.after(legal[rng.below(legal.len())]).unwrap();
        }
        let v = f.next_actor().unwrap();
        Frame::new(auction, p, v, hands[v.index()], f.plays().to_vec()).unwrap()
    };
    let t_low = TableType::all_model("tremble-low", SeatModel::from(SeatLaw::Lowest).tremble(q(1, 2)).unwrap());
    let t_high = TableType::all_model("tremble-high", SeatModel::from(SeatLaw::Highest).tremble(q(1, 2)).unwrap());
    let trembled = Library::new(
        vec![t_low, t_high],
        vec![Affine::new(Q::one(), Q::zero()), Affine::new(Q::zero(), Q::one())],
    )
    .unwrap();
    let expected = lean();

    let b_trem = Belief::new(&frame, &trembled, Root::Posterior).unwrap();
    let b_lean = Belief::new(&frame, &expected, Root::Posterior).unwrap();
    assert_eq!(b_trem.mass(), b_lean.mass());
    assert_eq!(b_trem.atoms(), b_lean.atoms());

    let s_trem = solve(&frame, &trembled, &b_trem, Settle::Decided, BUDGET).unwrap();
    let s_lean = solve(&frame, &expected, &b_lean, Settle::Decided, BUDGET).unwrap();
    for p in [Q::zero(), q(1, 2), Q::one()] {
        assert_eq!(s_trem.values(&p), s_lean.values(&p), "values at {p}");
        assert_eq!(s_trem.best(&p), s_lean.best(&p), "best at {p}");
    }
    assert!(recounted_at_most(&frame, &trembled, Root::Posterior, &s_trem, 3) >= 1);
}

/// Real compiled Silas book policies (`pounce.silas`, `follow-low.silas`) as seat models in
/// both deterministic (`choose`) and probabilistic (`permits`) modes: exact posterior
/// weighting, optimal viewer value verified by `recount`, and Bayes/Bellman consistency in
/// `play_hand`.
#[test]
fn real_book_policies_exact_posterior_and_values() {
    let phys = physics("P5");
    let pounce = compile_book(POUNCE_BOOK, &phys);
    let follow_low = compile_book(FOLLOW_LOW_BOOK, &phys);
    let det_table = TableType::new(
        "book-det",
        [
            SeatModel::from(SeatLaw::Lowest),
            SeatModel::policy(Arc::clone(&pounce)),
            SeatModel::policy(Arc::clone(&follow_low)),
            SeatModel::policy(Arc::clone(&pounce)),
        ],
    );

    let mut rng = Rng(251);
    let (hands, frame) = loop {
        let deck = rng.shuffled();
        let hands: [DominoSet; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().copied().collect());
        let declarer = Seat::S0;
        let viewer = Seat::S0;
        let auction = Auction::won_by(declarer, Bid::Points(31)).unwrap();

        // Build a 2-tricks-left endgame played by the real book policies (S2 = partner uses
        // follow-low, setters S1 & S3 use pounce; viewer S0 plays lowest legal during the prefix).
        let mut frame = Frame::new(auction.clone(), phys.clone(), viewer, hands[viewer.index()], vec![]).unwrap();
        while frame.plays().len() < 20 {
            let s = frame.next_actor().unwrap();
            let d = if s == viewer {
                phys.legal_plays(hands[s.index()].difference(frame.played()), frame.lead()).iter().next().unwrap()
            } else {
                let sf =
                    Frame::new(auction.clone(), phys.clone(), s, hands[s.index()], frame.plays().to_vec()).unwrap();
                det_table.seat_model(s).law_at(&sf).unwrap()[0].0
            };
            frame = frame.after(d).unwrap();
        }
        let (to_make, to_set) = frame.to_make_and_set();
        if frame.next_actor() == Some(viewer) && to_make > 0 && to_set > 0 {
            break (hands, frame);
        }
    };

    // Deterministic book-policy library: exact posterior narrows the fiber and matches recount.
    let det_lib = Library::one(det_table);
    let b_det = Belief::new(&frame, &det_lib, Root::Posterior).unwrap();
    let b_flat = Belief::new(&frame, &det_lib, Root::FiberUniform).unwrap();
    assert!(b_det.atoms() <= b_flat.atoms());
    let s_det = solve(&frame, &det_lib, &b_det, Settle::Decided, BUDGET).unwrap();
    assert_eq!(recounted(&frame, &det_lib, Root::Posterior, &s_det), 1);

    let truth = World::deal(hands).unwrap();
    let played =
        play_hand(&frame, &truth, &det_lib, 0, &Q::zero(), Root::Posterior, Settle::Hand, BUDGET, 7, |_, _, _| {
            Ok(())
        })
        .unwrap();
    assert_eq!(played.history.len(), Domino::COUNT);
    assert!(played.decisions >= 2);
    assert_eq!(played.consistent, played.decisions - 1);

    // Probabilistic `PermitsUniform` book-policy library: exact rational posterior and recount.
    let perm_table = TableType::new(
        "book-permits",
        [
            SeatModel::from(SeatLaw::Lowest),
            SeatModel::permits(Arc::clone(&pounce)),
            SeatModel::policy_with(Arc::clone(&follow_low), PolicyMode::PermitsUniform, 1_000_000),
            SeatModel::permits(Arc::clone(&pounce)),
        ],
    );
    let perm_lib = Library::one(perm_table);
    let b_perm = Belief::new(&frame, &perm_lib, Root::Posterior).unwrap();
    assert!(b_perm.mass().at0 > Q::zero());
    let s_perm = solve(&frame, &perm_lib, &b_perm, Settle::Decided, BUDGET).unwrap();
    assert_eq!(recounted(&frame, &perm_lib, Root::Posterior, &s_perm), 1);
    let played_perm =
        play_hand(&frame, &truth, &perm_lib, 0, &Q::zero(), Root::Posterior, Settle::Hand, BUDGET, 11, |_, _, _| {
            Ok(())
        })
        .unwrap();
    assert_eq!(played_perm.history.len(), Domino::COUNT);
    assert!(played_perm.decisions >= 2);
    assert_eq!(played_perm.consistent, played_perm.decisions - 1);
}

/// Custom probabilistic `SeatKernel`: prefers count tiles (total weight 3/4) over non-count
/// tiles (total weight 1/4) when both are legal, uniform within each group. Reads only the
/// seat's own frame (STRATEGY-FUSION FENCE).
struct CountPreferringKernel;

impl SeatKernel for CountPreferringKernel {
    fn name(&self) -> &str {
        "count-preferring"
    }

    fn law(&self, frame: &Frame) -> silas::Result<Vec<(Domino, Q)>> {
        let phys = frame.physics();
        let legal: Vec<Domino> = phys.legal_plays(frame.kernel().viewer_hand(), frame.lead()).iter().collect();
        let count: Vec<Domino> = legal.iter().copied().filter(|&d| phys.count(d) > 0).collect();
        let plain: Vec<Domino> = legal.iter().copied().filter(|&d| phys.count(d) == 0).collect();
        if count.is_empty() || plain.is_empty() {
            let share = Q::new(1.into(), (legal.len() as i64).into());
            return Ok(legal.into_iter().map(|d| (d, share.clone())).collect());
        }
        let c_share = q(3, 4) / Q::from_integer((count.len() as i64).into());
        let p_share = q(1, 4) / Q::from_integer((plain.len() as i64).into());
        Ok(legal
            .into_iter()
            .map(|d| (d, if phys.count(d) > 0 { c_share.clone() } else { p_share.clone() }))
            .collect())
    }
}

/// A mixed-type `Library` combining real book policies (trembled and `permits`), a custom
/// probabilistic `SeatKernel`, and built-in `SeatLaw`s across seats and across table types,
/// solved for all `p` in `[0, 1]` at once and verified against `recount` in every class.
#[test]
fn mixed_type_library_with_policies_and_custom_kernel() {
    let phys = physics("P6");
    let pounce = compile_book(POUNCE_BOOK, &phys);
    let follow_low = compile_book(FOLLOW_LOW_BOOK, &phys);

    let mut rng = Rng(99);
    let deck = rng.shuffled();
    let hands: [DominoSet; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().copied().collect());
    let declarer = Seat::S2;
    let auction = Auction::won_by(declarer, Bid::Points(30)).unwrap();
    let mut frame = Frame::new(auction.clone(), phys.clone(), declarer, hands[declarer.index()], vec![]).unwrap();
    while frame.plays().len() < 20 {
        let s = frame.next_actor().unwrap();
        let legal: Vec<Domino> = phys.legal_plays(hands[s.index()].difference(frame.played()), frame.lead()).iter().collect();
        let d = legal[rng.below(legal.len())];
        frame = frame.after(d).unwrap();
    }
    let viewer = frame.next_actor().unwrap();
    let frame = Frame::new(auction, phys, viewer, hands[viewer.index()], frame.plays().to_vec()).unwrap();

    let t0 = TableType::all(SeatLaw::UniformLegal)
        .with_seat(viewer.plus(1), SeatModel::policy(Arc::clone(&pounce)).tremble(q(1, 4)).unwrap())
        .with_seat(viewer.plus(2), SeatModel::permits(Arc::clone(&follow_low)).tremble(q(1, 5)).unwrap())
        .with_seat(viewer.plus(3), SeatModel::from(SeatLaw::UniformLegal));
    let mut t1 = TableType::all(SeatLaw::LeanHigh)
        .with_seat(viewer.plus(1), SeatModel::kernel(CountPreferringKernel))
        .with_seat(viewer.plus(2), SeatModel::from(SeatLaw::LeanHigh))
        .with_seat(viewer.plus(3), SeatModel::permits(Arc::clone(&pounce)).tremble(q(1, 3)).unwrap());
    t1.name = "custom-mixed".to_string();

    let library = Library::new(
        vec![t0, t1],
        vec![Affine::new(Q::one(), Q::zero()), Affine::new(Q::zero(), Q::one())],
    )
    .unwrap();

    let belief = Belief::new(&frame, &library, Root::Posterior).unwrap();
    assert!(belief.mass().at0 > Q::zero() && belief.mass().at1 > Q::zero());
    let solved = solve(&frame, &library, &belief, Settle::Decided, BUDGET).unwrap();
    let checked = recounted(&frame, &library, Root::Posterior, &solved);
    assert!(checked >= 1, "expected at least one parameter class checked");

    let truth = World::deal(hands).unwrap();
    let p_mid = q(1, 2);
    for table_idx in [0, 1] {
        let played = play_hand(
            &frame,
            &truth,
            &library,
            table_idx,
            &p_mid,
            Root::Posterior,
            Settle::Decided,
            BUDGET,
            table_idx as u64 + 3,
            |_, _, _| Ok(()),
        )
        .unwrap();
        assert_eq!(played.history.len(), Domino::COUNT);
        assert_eq!(played.consistent, played.decisions - 1, "table {table_idx}");
    }
}

/// Invalid custom `SeatKernel` outputs (illegal tile, non-positive weight, duplicate tile,
/// probabilities not summing to 1) are cleanly refused.
#[test]
fn invalid_seat_kernels_are_refused() {
    struct BadKernel(&'static str, fn(&Frame) -> Vec<(Domino, Q)>);
    impl SeatKernel for BadKernel {
        fn name(&self) -> &str {
            self.0
        }
        fn law(&self, frame: &Frame) -> silas::Result<Vec<(Domino, Q)>> {
            Ok((self.1)(frame))
        }
    }

    let frame = note_frame();
    let illegal = SeatModel::kernel(BadKernel("illegal", |_| vec![(tile("6-3"), Q::one())]));
    assert!(illegal.law_at(&frame).err().unwrap().0.contains("illegal"));

    let zero_w = SeatModel::kernel(BadKernel("zero", |f| {
        let d = f.physics().legal_plays(f.kernel().viewer_hand(), f.lead()).iter().next().unwrap();
        vec![(d, Q::zero())]
    }));
    assert!(zero_w.law_at(&frame).err().unwrap().0.contains("non-positive"));

    let dup = SeatModel::kernel(BadKernel("dup", |f| {
        let d = f.physics().legal_plays(f.kernel().viewer_hand(), f.lead()).iter().next().unwrap();
        vec![(d, q(1, 2)), (d, q(1, 2))]
    }));
    assert!(dup.law_at(&frame).err().unwrap().0.contains("duplicate"));

    let bad_sum = SeatModel::kernel(BadKernel("sum", |f| {
        let d = f.physics().legal_plays(f.kernel().viewer_hand(), f.lead()).iter().next().unwrap();
        vec![(d, q(1, 2))]
    }));
    assert!(bad_sum.law_at(&frame).err().unwrap().0.contains("sum to"));
}
