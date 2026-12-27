// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! The exact player with the field net in the other three seats: every legal tile's exact
//! value at one of S0's turns in recorded deals, S0 bidding 30. All four seats play the net up
//! to that turn, so the record is one the model can make.
//!
//! ```text
//! cargo run --release --features silas --example exact_net -- NET DIR --deals 0,1 --tiles 5 --threads 3
//! ```
//!
//! `DIR` holds a pour's `hands.npy` and `decl.npy`; `--tiles` is how many S0 still holds.
//! `--lead 6-5` solves that tile alone, and `--share 3/40` the fourth of its forty shares: the wins and
//! the masses of all forty add up to the lead's.

use std::time::Instant;

use scenario_core::field::FieldNet;
use scenario_core::physics::ZebPhysics;
use scenario_core::planner::Rec;
use scenario_core::reader::NetReader;
use scenario_core::rules::Rules;
use silas::player::hands::Solver;
use silas::player::Root;
use silas::{Auction, Bid, Domino, DominoSet, Frame, Seat};

fn npy(path: &str) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "{path} is not .npy");
    let header = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    bytes[10 + header..].to_vec()
}

fn arg<'a>(args: &'a [String], name: &str, default: &'a str) -> &'a str {
    args.iter().position(|a| a == name).map_or(default, |i| args[i + 1].as_str())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let net = FieldNet::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap();
    let hands: Vec<u32> = npy(&format!("{}/hands.npy", args[2]))
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let decls = npy(&format!("{}/decl.npy", args[2]));
    let tiles: u32 = arg(&args, "--tiles", "5").parse().unwrap();
    let threads: usize = arg(&args, "--threads", "3").parse().unwrap();
    let room: usize = arg(&args, "--room", "500000000").parse().unwrap();
    let budget: u64 = arg(&args, "--budget", "1000000000000").parse().unwrap();
    for d in arg(&args, "--deals", "0").split(',').map(|s| s.parse::<usize>().unwrap()) {
        let decl = decls[d];
        let rules = Rules::new(decl).unwrap();
        let (mut rec, mut plays) = (Rec::opening(0), Vec::new());
        let held = |rec: &Rec| hands[4 * d + rec.seat() as usize] & !rec.played;
        while rec.seat() != 0 || held(&rec).count_ones() > tiles {
            let tile = net.decide(&rules, rec.seat(), held(&rec), &rec, 30, 0);
            plays.push(Domino::ALL[tile as usize]);
            rec = rec.advance(tile, &rules);
        }
        let auction = Auction::won_by(Seat::S0, Bid::Points(30)).unwrap();
        let physics = ZebPhysics::new(decl).unwrap().physics();
        let dealt = DominoSet::from_bits(hands[4 * d]).unwrap();
        let frame = Frame::new(auction, physics, Seat::S0, dealt, plays).unwrap();
        let reader = NetReader::new(net.clone(), decl, frame.contract()).expect("the net plays the pip suits");
        let t = Instant::now();
        let solver = Solver::new(&frame, &reader, Root::Posterior).unwrap();
        let (belief, own) = (t.elapsed(), net.decide(&rules, 0, held(&rec), &rec, 30, 0));
        let t = Instant::now();
        let head = format!(
            "deal {d} P{decl} tiles {} banked {:?} deals {} of {} hands {:?} belief {belief:.1?}",
            held(&rec).count_ones(),
            rec.banked,
            solver.mass(),
            frame.count_worlds(),
            solver.hands(),
        );
        let share: Vec<usize> = arg(&args, "--share", "0/1").split('/').map(|n| n.parse().unwrap()).collect();
        let solved = match arg(&args, "--lead", "") {
            "" => solver.solve(threads, room, budget),
            lead => {
                let lead = Domino::ALL.into_iter().find(|d| d.to_string() == lead).expect("a tile");
                solver.solve_share(lead, (share[0], share[1]), threads, room, budget)
            }
        };
        match solved {
            Ok(x) => {
                let values: Vec<String> = x.actions.iter().map(|(a, v)| format!("{a}={v}")).collect();
                println!(
                    "{head} | {} of {} | choice {} net {} | states {} hits {} asked {} wall {:.1?}",
                    values.join(" "),
                    x.mass,
                    x.choice(),
                    Domino::ALL[own as usize],
                    x.cost.nodes,
                    x.cost.hits,
                    x.cost.asked,
                    t.elapsed()
                );
            }
            Err(e) => println!("{head} | {} wall {:.1?}", e.0, t.elapsed()),
        }
    }
}
