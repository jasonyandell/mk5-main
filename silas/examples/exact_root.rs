// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The exact player (`silas::player::orders`) at the trick-1 decisions of a recorded pour:
//! every legal tile's exact value, one line per root. Reads the same `.npy` columns as
//! `trick1_roots`.
//!
//! ```text
//! cargo run --release --example exact_root -- DIR --deals 0,1 --viewer 0 --order lowest --threads 8
//! ```
//!
//! `--root 6-5` solves one tile, for a root too long for one run; `--root 6-5 --share 0/4` solves the first
//! of four shares of it, whose values and `worlds` add up to the tile's. `--within A.txt,B.txt` checks each value against the horizon ladder's recorded intervals
//! (`deal [viewer [k]] tile L U mass ...`, whole tiles only) and stops at the first outside.

use std::time::Instant;

use silas::player::Root;
use silas::player::orders::{Order, Solver};
use silas::reference::Straight42;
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

/// The recorded intervals of one root: (tile, lower, upper, mass).
fn intervals(files: &str, deal: usize, viewer: usize) -> Vec<(Domino, [u64; 3])> {
    let mut found = Vec::new();
    for file in files.split(',').filter(|f| !f.is_empty()) {
        for line in std::fs::read_to_string(file).unwrap().lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            let Some(at) = words.iter().position(|w| w.contains('-')) else { continue };
            let head: Option<Vec<usize>> = words[..at].iter().map(|w| w.parse().ok()).collect();
            let Some(head) = head else { continue };
            if head.first() != Some(&deal) || *head.get(1).unwrap_or(&0) != viewer {
                continue;
            }
            // A piece of a tile (`6-4/1-0`) is not a tile, and a refusal has no numbers.
            let Ok(tile) = words[at].parse() else { continue };
            let numbers: Vec<u64> = words[at + 1..].iter().take(3).map_while(|w| w.parse().ok()).collect();
            if let Ok(n) = numbers.try_into() {
                found.push((tile, n));
            }
        }
    }
    found
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = &args[1];
    let hands: Vec<u32> =
        npy(&format!("{dir}/hands.npy")).chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let decls = npy(&format!("{dir}/decl.npy"));
    let plays = npy(&format!("{dir}/plays.npy"));
    let viewer = Seat::ALL[arg(&args, "--viewer", "0").parse::<usize>().unwrap()];
    let threads: usize = arg(&args, "--threads", "8").parse().unwrap();
    let log2: u32 = arg(&args, "--table", "24").parse().unwrap();
    let budget: u64 = arg(&args, "--budget", "1000000000000").parse().unwrap();
    let order = match arg(&args, "--order", "lowest") {
        "lowest" => Order::Lowest,
        "highest" => Order::Highest,
        "table" => Order::Table,
        x => panic!("unknown order {x}"),
    };
    for d in arg(&args, "--deals", "0").split(',').map(|s| s.parse::<usize>().unwrap()) {
        let decl = usize::from(decls[d]);
        assert!(decl < 7, "deal {d} declares {decl}, not a pip suit");
        let record: Vec<(usize, Domino)> = (0..4)
            .map(|i| {
                let at = 56 * d + 2 * i;
                (usize::from(plays[at]), Domino::from_index(usize::from(plays[at + 1])).unwrap())
            })
            .collect();
        let at = record.iter().position(|(s, _)| *s == viewer.index()).expect("the viewer plays in trick 1");
        let auction = Auction::won_by(Seat::S0, Bid::Points(30)).unwrap();
        let dealt = DominoSet::from_bits(hands[4 * d + viewer.index()]).unwrap();
        let prefix = record[..at].iter().map(|r| r.1).collect();
        let frame = Frame::new(auction, Straight42::ALL[decl].physics(), viewer, dealt, prefix).unwrap();
        // A follower's belief reads the recorded lead through its voids alone, as `trick1_roots` does.
        let root = if at == 0 { Root::Posterior } else { Root::FiberUniform };
        let solver = Solver::new(&frame, [order; 4], root).unwrap();
        let t = Instant::now();
        let tile: Option<Domino> =
            args.iter().any(|a| a == "--root").then(|| arg(&args, "--root", "").parse().unwrap());
        let solved = match (tile, arg(&args, "--share", "").split_once('/')) {
            (None, None) => solver.solve(threads, log2, budget),
            (Some(t), None) => solver.solve_among(1 << t.index(), threads, log2, budget),
            (Some(t), Some((k, n))) => {
                solver.solve_share(t, (k.parse().unwrap(), n.parse().unwrap()), threads, log2, budget)
            }
            (None, Some(_)) => panic!("--share takes a --root"),
        };
        match solved {
            Ok(x) => {
                let values: Vec<String> = x.actions.iter().map(|(a, v)| format!("{a}={v}")).collect();
                println!(
                    "deal {d} P{decl} viewer {} {order:?} worlds {} | {} | choice {} | walt {} | states {} hits {} wall {:?}",
                    viewer.index(),
                    x.mass,
                    values.join(" "),
                    x.choice(),
                    record[at].1,
                    x.cost.nodes,
                    x.cost.hits,
                    t.elapsed()
                );
                let recorded = intervals(arg(&args, "--within", ""), d, viewer.index());
                for (tile, [lower, upper, mass]) in &recorded {
                    let Some(&(_, v)) = x.actions.iter().find(|a| a.0 == *tile) else { continue };
                    assert_eq!(*mass, x.mass, "{tile}: the ladder counted other worlds");
                    assert!((*lower..=*upper).contains(&v), "{tile}: {v} is outside [{lower}, {upper}]");
                }
                let checked = recorded.iter().filter(|r| x.actions.iter().any(|a| a.0 == r.0)).count();
                if checked > 0 {
                    println!("  inside all {checked} recorded intervals");
                }
            }
            Err(e) => println!("deal {d} P{decl} viewer {} {order:?} {} wall {:?}", viewer.index(), e.0, t.elapsed()),
        }
    }
}
