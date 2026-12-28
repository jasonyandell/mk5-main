// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! Adds up `exact_root --share` lines for a drawn sample of opening leads and reads the rates off
//! them: how often the best lead changes between two orders, and how often the recorded lead is a
//! best one. The registration is `wiki/experiments/lead-sample-2026-12-27.md`.
//!
//! ```text
//! cat out/*.txt | cargo run --release --example lead_sample -- 578,4445,829
//! ```
//!
//! The deals are given in draw order. A lead counts only when its shares' worlds add up to every
//! deal its hand allows; a deal, only when all seven leads do; a rate over some orders, only the
//! unbroken run of such deals from the front of the draw.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

const WORLDS: u64 = 399_072_960;
const ORDERS: [&str; 3] = ["Lowest", "Highest", "Table"];

/// One deal under one order: each lead's exact count.
type Leads = BTreeMap<String, u64>;

fn best(leads: &Leads) -> BTreeSet<&str> {
    let top = leads.values().max().expect("a hand has leads");
    leads.iter().filter(|l| l.1 == top).map(|l| l.0.as_str()).collect()
}

/// The chance of at most `k` successes in `n` at rate `p`.
fn at_most(k: usize, n: usize, p: f64) -> f64 {
    let mut choose = 1.0;
    let mut sum = 0.0;
    for i in 0..=k {
        sum += choose * p.powi(i as i32) * (1.0 - p).powi((n - i) as i32);
        choose *= (n - i) as f64 / (i + 1) as f64;
    }
    sum
}

/// The 95% Clopper-Pearson interval for `k` of `n`.
fn interval(k: usize, n: usize) -> (f64, f64) {
    // The rate at which `f`, falling in the rate, reaches `level`.
    let solve = |f: &dyn Fn(f64) -> f64, level: f64| {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..60 {
            let mid = (lo + hi) / 2.0;
            if f(mid) > level { lo = mid } else { hi = mid }
        }
        lo
    };
    let lower = if k == 0 { 0.0 } else { solve(&|p| at_most(k - 1, n, p), 0.975) };
    let upper = if k == n { 1.0 } else { solve(&|p| at_most(k, n, p), 0.025) };
    (lower, upper)
}

fn rate(name: &str, k: usize, n: usize) {
    if n > 0 {
        let (lo, hi) = interval(k, n);
        println!("{name}: {k} of {n} = {:.3} [{lo:.3}, {hi:.3}]", k as f64 / n as f64);
    }
}

fn losses(name: &str, lost: &[u64]) {
    if let Some(worst) = lost.iter().max() {
        let share = |x: u64| x as f64 / WORLDS as f64;
        println!("{name}: mean {:.4}, worst {:.4}", share(lost.iter().sum::<u64>()) / lost.len() as f64, share(*worst));
    }
}

fn main() {
    // No sample, no answer: the interval at two known points (one of ten; none of ten).
    assert!((interval(1, 10).0 - 0.0025).abs() < 5e-5 && (interval(1, 10).1 - 0.4450).abs() < 5e-5);
    assert!((interval(0, 10).1 - 0.3085).abs() < 5e-5);

    let draw: Vec<usize> =
        std::env::args().nth(1).expect("the deals, in draw order").split(',').map(|d| d.parse().unwrap()).collect();
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    // (order, deal, lead) -> worlds won, worlds held; a deal's recorded lead and trumps.
    let mut sums: BTreeMap<(String, usize, String), (u64, u64)> = BTreeMap::new();
    let mut recorded: BTreeMap<usize, (String, String)> = BTreeMap::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split('|').map(str::trim).collect();
        let head: Vec<&str> = fields[0].split_whitespace().collect();
        let ["deal", deal, trumps, "viewer", "0", order, "worlds", worlds] = head[..] else {
            panic!("not a solved share: {line}")
        };
        let deal: usize = deal.parse().unwrap();
        let (lead, won) = fields[1].split_once('=').expect("one lead a share");
        let walt = fields[3].strip_prefix("walt ").expect("the recorded lead");
        let sum = sums.entry((order.into(), deal, lead.into())).or_default();
        sum.0 += won.parse::<u64>().unwrap();
        sum.1 += worlds.parse::<u64>().unwrap();
        recorded.insert(deal, (trumps.into(), walt.into()));
    }
    let mut solved: BTreeMap<(&str, usize), Leads> = BTreeMap::new();
    for ((order, deal, lead), (won, worlds)) in &sums {
        assert!(worlds <= &WORLDS, "{order} deal {deal} {lead}: a share was counted twice");
        if *worlds == WORLDS {
            solved.entry((order.as_str(), *deal)).or_default().insert(lead.clone(), *won);
        }
    }
    solved.retain(|_, leads| leads.len() == 7);
    let front = |orders: &[&str]| -> Vec<usize> {
        draw.iter().copied().take_while(|d| orders.iter().all(|o| solved.contains_key(&(*o, *d)))).collect()
    };

    for order in ORDERS {
        println!(
            "\n### `{order}`\n\n| deal | every legal lead, exact | Walt's lead | it gives up |\n|---|---|---|---|"
        );
        for d in front(&[order]) {
            let leads = &solved[&(order, d)];
            let (trumps, walt) = &recorded[&d];
            let mut ranked: Vec<(&String, &u64)> = leads.iter().collect();
            ranked.sort_by_key(|l| (std::cmp::Reverse(l.1), l.0));
            let cells: Vec<String> = ranked.iter().map(|(t, v)| format!("{t} {v}")).collect();
            println!("| {d} ({trumps}) | {} | {walt} | {} |", cells.join(" · "), ranked[0].1 - leads[walt]);
        }
    }
    println!("\n### Rates\n");
    for (a, b) in [("Lowest", "Table"), ("Lowest", "Highest"), ("Highest", "Table")] {
        let deals = front(&[a, b]);
        let changed: Vec<usize> =
            deals.iter().copied().filter(|d| best(&solved[&(a, *d)]).is_disjoint(&best(&solved[&(b, *d)]))).collect();
        rate(&format!("best lead changes, {a} to {b}"), changed.len(), deals.len());
        println!("  on deals {changed:?}");
        for (from, to) in [(a, b), (b, a)] {
            let lost: Vec<u64> = deals
                .iter()
                .map(|d| {
                    let there = &solved[&(to, *d)];
                    let kept = best(&solved[&(from, *d)]).iter().map(|t| there[*t]).max().unwrap();
                    there.values().max().unwrap() - kept
                })
                .collect();
            losses(&format!("  the best lead against {from} gives up, against {to}"), &lost);
            println!("    by deal {lost:?}");
        }
    }
    let deals = front(&ORDERS);
    let apart = deals.iter().filter(|d| {
        let sets = ORDERS.map(|o| best(&solved[&(o, **d)]));
        !sets[0].iter().any(|t| sets[1].contains(t) && sets[2].contains(t))
    });
    rate("no lead is best under all three", apart.count(), deals.len());
    for order in ORDERS {
        let deals = front(&[order]);
        let is_best = |d: &&usize| best(&solved[&(order, **d)]).contains(recorded[d].1.as_str());
        rate(&format!("Walt's lead is a best one, {order}"), deals.iter().filter(is_best).count(), deals.len());
        let ties: usize = deals.iter().map(|d| best(&solved[&(order, *d)]).len()).sum();
        if !deals.is_empty() {
            println!("  a lead at random: {:.3}", ties as f64 / (7 * deals.len()) as f64);
        }
        let lost: Vec<u64> = deals
            .iter()
            .map(|d| {
                let leads = &solved[&(order, *d)];
                leads.values().max().unwrap() - leads[&recorded[d].1]
            })
            .collect();
        losses("  it gives up", &lost);
    }
}
