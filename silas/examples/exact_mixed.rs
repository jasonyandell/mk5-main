// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! `exact_mixed DECL SEED TRICKS THREADS [LAW] [K/N]`: a seeded deal at 30, every seat playing LAW (default
//! `uniform`; `lean-low`, `lean-high`) up to S0's turn with TRICKS to go; then every tile of S0's, exactly,
//! against three seats that go on doing so ([`silas::player::mixed`]). With `K/N`, only the K-th (from 0) of N
//! shares of the work; the shares' wins add up.

use std::time::Instant;

use silas::player::hands::Models;
use silas::player::mixed::{EVEN, Mixed, Solver};
use silas::player::{Root, SeatLaw};
use silas::reference::Straight42;
use silas::{Auction, Bid, Domino, DominoSet, Frame, Seat};

/// Splitmix64.
fn draw(state: &mut u64, below: usize) -> usize {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) % below as u64) as usize
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [decl, seed, tricks, threads, rest @ ..] = args.as_slice() else {
        panic!("exact_mixed DECL SEED TRICKS THREADS [LAW] [K/N]");
    };
    let physics = decl.parse::<Straight42>().expect("a declaration").physics();
    let mut state: u64 = seed.parse().expect("a seed");
    let tricks: usize = tricks.parse().expect("tricks to go");
    let laws = [SeatLaw::UniformLegal, SeatLaw::LeanLow, SeatLaw::LeanHigh];
    let name = rest.first().map_or("uniform", String::as_str);
    let law = laws.into_iter().find(|l| l.name() == name).expect("a law that mixes");

    let share = rest.get(1).map_or((0, 1), |s| {
        let (k, n) = s.split_once('/').expect("a share K/N");
        (k.parse().expect("K"), n.parse().expect("N"))
    });

    let mut deck = Domino::ALL.to_vec();
    for i in (1..deck.len()).rev() {
        deck.swap(i, draw(&mut state, i + 1));
    }
    let hands: [DominoSet; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().copied().collect());
    let auction = Auction::won_by(Seat::S0, Bid::Points(30)).expect("an opening bid");
    let at = |s: usize, plays| Frame::new(auction.clone(), physics.clone(), Seat::ALL[s], hands[s], plays);
    let mut frame = at(0, Vec::new()).expect("a deal");
    while frame.plays().len() < 4 * (7 - tricks) || frame.next_actor() != Some(Seat::S0) {
        let s = frame.next_actor().expect("the hand goes on").index();
        let legal: Vec<Domino> =
            physics.legal_plays(hands[s].difference(frame.played()), frame.lead()).iter().collect();
        let tile = legal[draw(&mut state, legal.len())];
        frame = at(s, [frame.plays(), &[tile]].concat()).expect("a legal play");
    }
    let frame = at(0, frame.plays().to_vec()).expect("S0's own view");

    let models = Models { seats: std::array::from_fn(|_| law.into()), auction, physics };
    let parts = if law == SeatLaw::UniformLegal { EVEN } else { EVEN.map(|n| 2 * n) };
    let mixer = Mixed { models, parts };
    let start = Instant::now();
    let solver = Solver::new(&frame, &mixer, Root::Posterior).expect("the record is possible");
    let x = solver.solve_share(share, threads.parse().expect("threads"), 1 << 26, u64::MAX).expect("solved");
    println!(
        "{name} {decl} seed {seed} plays {} banked {:?} deals {}",
        frame.plays().len(),
        frame.banked(),
        frame.count_worlds()
    );
    for (tile, won) in &x.actions {
        // Ten-thousandths, rounded down: the counts are the answer.
        println!("  {tile} {won} of {} = 0.{:04}", x.mass, won / (x.mass / 10_000).max(1));
    }
    println!(
        "  states {} hits {} asked {} ms {}",
        x.cost.nodes,
        x.cost.hits,
        x.cost.asked,
        start.elapsed().as_millis()
    );
}
