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
//!
//! `--lead 6-5 --shares 40 --out FILE --seconds 240` solves that tile alone, in forty shares whose wins and
//! masses add up to the lead's, one thread to a share. Each share is a line of FILE as soon as it is done. A run takes the shares
//! FILE does not have yet, the last first with `--from-end`, and starts none after `--seconds`.

use std::io::Write;
use std::sync::Mutex;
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

/// Solves the shares of one lead that `--out` lacks, a line each: share, wins, mass, states, seconds.
fn shares(args: &[String], solver: &Solver, lead: Domino, (threads, room, budget): (usize, usize, u64), head: &str) {
    let t = Instant::now();
    let n: usize = arg(args, "--shares", "1").parse().unwrap();
    let seconds: u64 = arg(args, "--seconds", "240").parse().unwrap();
    let out = arg(args, "--out", "shares.txt");
    let has = |k: usize| {
        let done = std::fs::read_to_string(out).unwrap_or_default();
        done.lines().any(|l| l.split(' ').next() == Some(&k.to_string()))
    };
    let opened = solver.open_lead(lead).unwrap();
    println!("{head} | lead {lead} opened in {:.1?}", t.elapsed());
    let mut order: Vec<usize> = (0..n).filter(|k| !has(*k)).collect();
    if !args.iter().any(|a| a == "--from-end") {
        order.reverse();
    }
    // One heavy part can be most of a share, and a part is one thread's work: so each thread has its own share.
    let (order, file) = (Mutex::new(order), Mutex::new(()));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while t.elapsed().as_secs() < seconds {
                    let Some(k) = order.lock().unwrap().pop() else { break };
                    let at = Instant::now();
                    let x = solver.solve_share(&opened, (k, n), 1, room / threads, budget).unwrap();
                    let (won, secs) = (x.actions[0].1, at.elapsed().as_secs_f64());
                    let line = format!("{k} {won} {} {} {secs:.1}\n", x.mass, x.cost.nodes);
                    let _one = file.lock().unwrap();
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
                    f.write_all(line.as_bytes()).unwrap();
                    print!("{line}");
                }
            });
        }
    });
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
            "deal {d} P{decl} tiles {} banked {:?} deals {} of {} hands {:?} belief {belief:.1?} net {}",
            held(&rec).count_ones(),
            rec.banked,
            solver.mass(),
            frame.count_worlds(),
            solver.hands(),
            Domino::ALL[own as usize],
        );
        let lead = arg(&args, "--lead", "");
        if !lead.is_empty() {
            let lead = Domino::ALL.into_iter().find(|d| d.to_string() == lead).expect("a tile");
            shares(&args, &solver, lead, (threads, room, budget), &head);
            continue;
        }
        match solver.solve(threads, room, budget) {
            Ok(x) => {
                let values: Vec<String> = x.actions.iter().map(|(a, v)| format!("{a}={v}")).collect();
                println!(
                    "{head} | {} | choice {} | states {} hits {} asked {} wall {:.1?}",
                    values.join(" "),
                    x.choice(),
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
