// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0 AND MIT

//! cargo test --release planner::lean
//! Executable mirror of Texas42/Walt.lean (texas-42@239ab0c3).
//! Share the Game inputs (rules, uniform sampler, field, dice), never the
//! planner's backup, partition, rollout, memo or lower player. Rows are
//! indices, so two draws of one deal still have separate tapes.

use super::*;
use std::collections::BTreeMap;

struct Sample<'a> {
    cfg: &'a Config,
    rules: &'a Rules,
    k: usize,
    viewer: u8,
    worlds: Vec<[u32; 4]>,
    tapes: Vec<u64>,
    weights: Vec<i64>,
    floor: usize,
}

impl<'a> Sample<'a> {
    fn new(cfg: &'a Config, rules: &'a Rules, k: usize, rec: Rec, own: u32) -> Self {
        let viewer = rec.seat();
        let seed = invocation_seed(cfg, viewer, own, &rec);
        let (worlds, exact) = worlds_for(cfg, k, viewer, own, &rec, seed, rec.forbid);
        let tapes = (0..worlds.len()).map(|i| mix(&[seed, i as u64])).collect();
        Self {
            cfg,
            rules,
            k,
            viewer,
            tapes,
            weights: vec![1; worlds.len()],
            worlds,
            floor: if exact { 0 } else { cfg.rungs[k].2 },
        }
    }

    fn hand(&self, rec: Rec, i: usize) -> u32 {
        self.worlds[i][rec.seat() as usize] & !rec.played
    }

    fn roll(&self, rec: Rec, i: usize) -> u8 {
        dice(self.tapes[i], rec.pack(), self.rules.legal(self.hand(rec, i), rec.led()))
    }

    fn lower(&self, rec: Rec, hand: u32) -> u8 {
        if self.k == 0 {
            return self.cfg.field.as_ref().unwrap().decide(self.rules, rec.seat(), hand, &rec, 31, 0);
        }
        let child = Self::new(self.cfg, self.rules, self.k - 1, rec, hand);
        child.root(rec).0
    }

    // Utility from this invocation's viewer. The fixture's bidder is seat 0.
    fn sign(&self) -> i64 {
        if self.viewer % 2 == 0 {
            1
        } else {
            -1
        }
    }

    fn value(&self, rec: Rec, n: usize, rows: &[usize]) -> i64 {
        if n == 0 || rec.finished() {
            return rows
                .iter()
                .map(|&i| {
                    let mut end = rec;
                    while !end.finished() {
                        end = end.advance(self.roll(end, i), self.rules);
                    }
                    let [a, b] = end.banked.map(i64::from);
                    let u = if self.cfg.make { i64::from(a >= 31) } else { a - b };
                    self.sign() * self.weights[i] * u
                })
                .sum();
        }
        if rec.seat() == self.viewer {
            let hand = self.hand(rec, rows[0]);
            let score = |t| self.value(rec.advance(t, self.rules), n - 1, rows);
            if rows.len() < self.floor {
                return score(self.lower(rec, hand));
            }
            return tiles(self.rules.legal(hand, rec.led())).map(score).max().unwrap();
        }
        let mut cells = BTreeMap::<u8, Vec<usize>>::new();
        for &i in rows {
            let t = if self.k == 0 && explores(self.cfg.field_eps, self.tapes[i], rec.pack()) {
                self.roll(rec, i)
            } else {
                self.lower(rec, self.hand(rec, i))
            };
            cells.entry(t).or_default().push(i);
        }
        cells.into_iter().map(|(t, cell)| self.value(rec.advance(t, self.rules), n - 1, &cell)).sum()
    }

    fn root(&self, rec: Rec) -> (u8, Vec<(u8, i64)>) {
        let rows: Vec<_> = (0..self.worlds.len()).collect();
        let n = self.cfg.rungs[self.k].1.unwrap_or(28).saturating_sub(1);
        let scores: Vec<_> = tiles(self.rules.legal(self.hand(rec, 0), rec.led()))
            .map(|t| (t, self.value(rec.advance(t, self.rules), n, &rows)))
            .collect();
        let top = scores.iter().map(|&(_, v)| v).max().unwrap();
        let first = scores.iter().find(|&&(_, v)| v == top).unwrap().0;
        (first, scores)
    }
}

#[test]
fn first_best() {
    let rules = Rules::new(3).unwrap();
    let net = include_bytes!("../../../../zeb/net/margin_d250k_h128x64.fnet");
    let mut cfg = Config {
        rungs: vec![],
        make: false,
        seed: 43,
        field: Some(FieldNet::from_bytes(net).unwrap()),
        field_eps: 0.5,
        draw: Draw::Uniform,
        draw_budget: 0,
        reading: None,
        convention: None,
        tie: Tie::Lowest,
        void_miss: 0.0,
        cohort: None,
    };
    let mut hands = [0u32; 4];
    for t in 0..28 {
        hands[t % 4] |= 1 << t;
    }
    let mut rec = Rec::opening(0);
    let mut plays = Vec::new();
    for depth in 0..=20 {
        let viewer = rec.seat();
        let own = hands[viewer as usize];
        if depth == 16 || depth == 20 {
            for k in 0..=1 {
                for horizon in [Some(1), Some(5), None] {
                    let exact = depth == 20;
                    cfg.rungs = vec![(3, Some(2), 2); k];
                    cfg.rungs.push((if exact { 90 } else { 4 }, horizon, if exact { 100 } else { 3 }));
                    for make in [false, true] {
                        cfg.make = make;
                        let mut sample = Sample::new(&cfg, &rules, k, rec, own);
                        assert_eq!(sample.floor == 0, exact);
                        assert_eq!(sample.worlds.len(), if exact { 90 } else { 4 });
                        // Small integer products and sums fit exactly in f64. Compare
                        // after a single division, never by multiplying a rounded mean.
                        for (i, w) in sample.weights.iter_mut().enumerate() {
                            *w = 1 + (i % 3) as i64;
                        }
                        let d = Decision {
                            rules: &rules,
                            viewer,
                            own,
                            rec,
                            bid: 31,
                            bidder: 0,
                            plays: &plays,
                            auction: None,
                        };
                        let weights: Vec<_> = sample.weights.iter().map(|&w| w as f64).collect();
                        let actual = analyze_line(&cfg, &d, Some(&weights));
                        if horizon.is_none() && !make {
                            let line = actual.line.unwrap();
                            let steps: Vec<_> = line.iter().flat_map(|(_, steps)| steps).collect();
                            assert!(steps.iter().any(|s| s.cell.len() < sample.cfg.rungs[k].2));
                            assert_eq!(steps.iter().any(|s| s.floored), !exact);
                        }
                        let (first, scores) = sample.root(rec);
                        let mass = sample.weights.iter().sum::<i64>();
                        let expected: Vec<_> =
                            scores.iter().map(|&(t, v)| (t, (sample.sign() * v) as f64 / mass as f64)).collect();
                        assert_eq!((actual.tile, actual.q), (first, expected), "{depth} {k} {horizon:?}");
                    }
                }
            }
        }
        let t = rules.legal(own, rec.led()).trailing_zeros() as u8;
        plays.push((viewer, t));
        hands[viewer as usize] ^= 1 << t;
        rec = rec.advance(t, &rules);
    }
}
