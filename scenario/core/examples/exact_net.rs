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
//! `DIR` holds a pour's `hands.npy` and `decl.npy`; `--tiles` is how many S0 still holds. `--deals 1000-1199` is a
//! range. `--tally` ends with how often the net's own tile is a best one ([`Tally`]).
//!
//! `--margin M` lets the other three seats waver: each plays any tile the net scores within M of its best, all alike
//! ([`NetMixer`]). Such a solve can go in shares, whose wins add up: `--part K/N` is the K-th (from 0) of N.
//!
//! `--lead 6-5 --shares 40 --out FILE --seconds 240` solves that tile alone, one thread per share.
//! Each completed share adds a line to FILE. A run takes missing shares, last first with `--from-end`,
//! and starts none after `--seconds`. Sum wins and masses for deterministic play.
//! With `--margin`, sum wins but count the common root mass once. Use a separate file for each
//! deal, position, model, margin, lead and share count.

use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

use scenario_core::field::FieldNet;
use scenario_core::physics::ZebPhysics;
use scenario_core::planner::Rec;
use scenario_core::reader::{NetMixer, NetReader};
use scenario_core::rules::Rules;
use silas::player::Root;
use silas::player::hands::Solver;
use silas::player::mixed;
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

/// Over the deals solved: is the net's own tile a best answer to the net? A deal is live when its tiles differ in value.
#[derive(Default)]
struct Tally {
    dead: usize,
    /// For each live deal: whether the net's tile is best, a random legal tile's chance to be, and what the net's tile gives up.
    live: Vec<(bool, f64, f64)>,
    unsolved: usize,
    /// Deals whose declaration is not a pip suit: the reader does not play them.
    skipped: usize,
}

impl Tally {
    fn add(&mut self, actions: &[(Domino, u64)], mass: u64, own: Domino) {
        let best = actions.iter().map(|a| a.1).max().unwrap();
        let ties = actions.iter().filter(|a| a.1 == best).count();
        if ties == actions.len() {
            self.dead += 1;
            return;
        }
        let won = actions.iter().find(|a| a.0 == own).unwrap().1;
        self.live.push((won == best, ties as f64 / actions.len() as f64, (best - won) as f64 / mass as f64));
    }

    fn print(&self) {
        let n = self.live.len() as f64;
        // A mean and its 95% interval over deals (normal).
        let mean = |x: &dyn Fn(&(bool, f64, f64)) -> f64| {
            let m = self.live.iter().map(x).sum::<f64>() / n;
            let var = self.live.iter().map(|l| (x(l) - m).powi(2)).sum::<f64>() / (n - 1.0);
            let half = 1.96 * (var / n).sqrt();
            format!("{m:.4} [{:.4}, {:.4}]", m - half, m + half)
        };
        println!("live {} dead {} unsolved {} skipped {}", self.live.len(), self.dead, self.unsolved, self.skipped);
        if self.live.len() < 2 {
            return;
        }
        println!("net's tile is a best one: {}", mean(&|l| f64::from(u8::from(l.0))));
        println!("a random legal tile is:   {}", mean(&|l| l.1));
        println!("the net's tile gives up:  {}", mean(&|l| l.2));
        let mut gaps: Vec<f64> = self.live.iter().map(|l| l.2).collect();
        gaps.sort_by(f64::total_cmp);
        println!("median and worst given up: {:.4} {:.4}", gaps[gaps.len() / 2], gaps[gaps.len() - 1]);
    }
}

/// Solves the shares of one lead that `--out` lacks, a line each: share, wins, mass, states, seconds.
fn shares(
    args: &[String],
    lead: Domino,
    threads: usize,
    head: &str,
    solve: impl Fn(usize, usize) -> (u128, u128, u64) + Sync,
) {
    let t = Instant::now();
    let n: usize = arg(args, "--shares", "1").parse().unwrap();
    let seconds: u64 = arg(args, "--seconds", "240").parse().unwrap();
    let out = arg(args, "--out", "shares.txt");
    let has = |k: usize| {
        let done = std::fs::read_to_string(out).unwrap_or_default();
        done.lines().any(|l| l.split(' ').next() == Some(&k.to_string()))
    };
    assert!(n > 0 && threads > 0);
    println!("{head} | lead {lead}");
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
                    let (won, mass, nodes) = solve(k, n);
                    let secs = at.elapsed().as_secs_f64();
                    let line = format!("{k} {won} {mass} {nodes} {secs:.1}\n");
                    let _one = file.lock().unwrap();
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
                    f.write_all(line.as_bytes()).unwrap();
                    print!("{line}");
                }
            });
        }
    });
}

/// Every tile's value against the net wavering within `margin`, or one share of it.
fn waver(
    args: &[String],
    net: &FieldNet,
    decl: u8,
    frame: &Frame,
    margin: i64,
    (threads, room, budget): (usize, usize, u64),
    head: &str,
) {
    let (k, n) = arg(args, "--part", "0/1").split_once('/').expect("a share K/N");
    let mixer = NetMixer::new(net.clone(), decl, frame.contract(), margin).expect("the net plays the pip suits");
    let t = Instant::now();
    let solver = mixed::Solver::new(frame, &mixer, Root::Posterior).unwrap();
    if let Some(lead) = lead(args) {
        return shares(args, lead, threads, head, |k, n| {
            let x = solver.solve_lead_share(lead, (k, n), 1, room / threads, budget).unwrap();
            (x.actions[0].1, x.mass, x.cost.nodes)
        });
    }
    match solver.solve_share((k.parse().unwrap(), n.parse().unwrap()), threads, room, budget) {
        Ok(x) => {
            let share = |v: u128| v as f64 / x.mass as f64;
            let values: Vec<String> = x.actions.iter().map(|(a, v)| format!("{a}={v} ({:.4})", share(*v))).collect();
            println!(
                "{head} part {k}/{n} | mass {} | {} | states {} hits {} asked {} wall {:.1?}",
                x.mass,
                values.join(" "),
                x.cost.nodes,
                x.cost.hits,
                x.cost.asked,
                t.elapsed()
            );
        }
        Err(e) => println!("{head} part {k}/{n} | {} wall {:.1?}", e.0, t.elapsed()),
    }
}

fn lead(args: &[String]) -> Option<Domino> {
    let tile = arg(args, "--lead", "");
    (!tile.is_empty()).then(|| Domino::ALL.into_iter().find(|d| d.to_string() == tile).expect("a tile"))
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
    let number = |s: &str| s.parse::<usize>().unwrap();
    let deals = arg(&args, "--deals", "0").split(',').flat_map(|s| {
        let (a, b) = s.split_once('-').unwrap_or((s, s));
        number(a)..=number(b)
    });
    let mut tally = Tally::default();
    for d in deals {
        let decl = decls[d];
        if decl > 6 {
            tally.skipped += 1;
            continue;
        }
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
        let margin = arg(&args, "--margin", "");
        if !margin.is_empty() {
            let own = Domino::ALL[net.decide(&rules, 0, held(&rec), &rec, 30, 0) as usize];
            let head = format!("deal {d} P{decl} tiles {} margin {margin} net {own}", held(&rec).count_ones());
            waver(&args, &net, decl, &frame, margin.parse().unwrap(), (threads, room, budget), &head);
            continue;
        }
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
        if let Some(lead) = lead(&args) {
            let opened = solver.open_lead(lead).unwrap();
            shares(&args, lead, threads, &head, |k, n| {
                let x = solver.solve_share(&opened, (k, n), 1, room / threads, budget).unwrap();
                (x.actions[0].1.into(), x.mass.into(), x.cost.nodes)
            });
            continue;
        }
        match solver.solve(threads, room, budget) {
            Ok(x) => {
                tally.add(&x.actions, x.mass, Domino::ALL[own as usize]);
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
            Err(e) => {
                tally.unsolved += 1;
                println!("{head} | {} wall {:.1?}", e.0, t.elapsed());
            }
        }
    }
    if args.iter().any(|a| a == "--tally") {
        tally.print();
    }
}
