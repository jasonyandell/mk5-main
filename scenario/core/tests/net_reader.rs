// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! The shipped field net in the other three seats of Silas's exact player, against a second
//! construction: list every deal, keep those in which the net plays the record
//! (`FieldNet::decide`, one seat at a time on the planner's own `Rec`), and group them by what
//! the viewer sees. Then the same net wavering between its near ties, each deal weighed by the draws
//! that lead to it.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use scenario_core::field::FieldNet;
use scenario_core::physics::ZebPhysics;
use scenario_core::planner::{Rec, SplitMix};
use scenario_core::reader::{NetMixer, NetReader};
use scenario_core::rules::Rules;
use silas::player::hands::Solver;
use silas::player::mixed::{self, EVEN};
use silas::player::Root;
use silas::{Auction, Bid, Domino, DominoSet, Frame, Seat};

const NET: &[u8] = include_bytes!("../../../zeb/net/margin_d250k_h128x64.fnet");

struct Brute {
    net: FieldNet,
    rules: Rules,
    viewer: u8,
    bid: i32,
    bt: usize,
    /// None: the net plays its best tile. Else any within this of it, all alike.
    margin: Option<i64>,
    /// What the net has said, by table and hand: deals share hands, and a debug net is slow.
    said: RefCell<HashMap<(Rec, u32), u32>>,
}

/// The hands by seat, and the draws that led here.
type Deal = ([u32; 4], u128);

impl Brute {
    /// The tiles the net may play, as bits.
    fn net_plays(&self, hand: u32, rec: &Rec) -> u32 {
        let ask = || match self.margin {
            None => 1 << self.net.decide(&self.rules, rec.seat(), hand, rec, self.bid, self.bt),
            Some(m) => self.net.allowed(&self.rules, rec.seat(), hand, rec, self.bid, self.bt, m),
        };
        *self.said.borrow_mut().entry((*rec, hand)).or_insert_with(ask)
    }

    /// The draws a seat holding `held` tiles makes at one play.
    fn parts(&self, held: u32) -> u128 {
        self.margin.map_or(1, |_| EVEN[held as usize].into())
    }

    /// The draws of `tile` from `hand`.
    fn draws(&self, tile: u8, hand: u32, rec: &Rec) -> u128 {
        let may = self.net_plays(hand, rec);
        u128::from(may >> tile & 1) * self.parts(hand.count_ones()) / u128::from(may.count_ones())
    }

    /// Deals, by weight, times the draws still to come.
    fn count(&self, deals: &[Deal]) -> u128 {
        let others = |d: &Deal| (0..4).filter(|s| *s != self.viewer as usize).map(|s| d.0[s].count_ones()).collect();
        let ahead = |d: &Deal| {
            let held: Vec<u32> = others(d);
            held.into_iter().flat_map(|n| 1..=n).map(|n| self.parts(n)).product::<u128>()
        };
        deals.iter().map(|d| d.1 * ahead(d)).sum()
    }

    /// The most of `deals`, which look alike to the viewer, that one plan wins.
    fn best(&self, deals: &[Deal], rec: &Rec) -> u128 {
        let mine = self.viewer as usize % 2 == self.bt;
        if i32::from(rec.banked[self.bt]) >= self.bid {
            return if mine { self.count(deals) } else { 0 };
        }
        if i32::from(rec.banked[1 - self.bt]) > 42 - self.bid {
            return if mine { 0 } else { self.count(deals) };
        }
        let seat = rec.seat();
        if seat == self.viewer {
            let legal = self.rules.legal(deals[0].0[seat as usize], rec.led());
            return (0..28).filter(|t| legal >> t & 1 == 1).map(|t| self.after(t, deals, rec)).max().unwrap();
        }
        let mut groups: BTreeMap<u8, Vec<Deal>> = BTreeMap::new();
        for (hands, weight) in deals {
            for t in (0..28).filter(|t| hands[seat as usize] >> t & 1 == 1) {
                let draws = self.draws(t, hands[seat as usize], rec);
                if draws > 0 {
                    groups.entry(t).or_default().push((*hands, weight * draws));
                }
            }
        }
        groups.iter().map(|(t, g)| self.after(*t, g, rec)).sum()
    }

    fn after(&self, tile: u8, deals: &[Deal], rec: &Rec) -> u128 {
        let seat = rec.seat() as usize;
        let mut next = deals.to_vec();
        next.iter_mut().for_each(|d| d.0[seat] &= !(1 << tile));
        self.best(&next, &rec.advance(tile, &self.rules))
    }
}

#[test]
fn the_net_in_the_seats_gives_what_listing_every_deal_gives() {
    let (checked, uncertain, taught) = against_every_deal(105, 60, None);
    assert!(checked >= 40 && uncertain >= 10 && taught >= 20, "{checked} {uncertain} {taught}");
}

/// The margin Zeb reads the other seats by (`planner::READING`), and one four times as wide.
#[test]
fn the_net_wavering_gives_what_listing_every_deal_gives() {
    for margin in [1 << 22, 1 << 24] {
        let (checked, uncertain, taught) = against_every_deal(338, 30, Some(margin));
        assert!(checked >= 20 && uncertain >= 10 && taught >= 10, "{checked} {uncertain} {taught}");
    }
}

/// `a / b` in lowest terms.
fn lowest(a: u128, b: u128) -> (u128, u128) {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a / x, b / x)
}

/// Up to `n` endgames, each solved both ways: how many, the values neither lost nor sure, and the times the record
/// said something.
fn against_every_deal(seed: u64, n: usize, margin: Option<i64>) -> (usize, usize, usize) {
    let mut rng = SplitMix::new(seed);
    let (mut checked, mut uncertain, mut taught) = (0, 0, 0);
    for i in 0..n {
        let decl = (i % 7) as u8;
        let mut deck: [u8; 28] = std::array::from_fn(|i| i as u8);
        for i in (1..28).rev() {
            deck.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let hands: [u32; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().fold(0, |m, t| m | 1 << t));
        let physics = ZebPhysics::new(decl).unwrap().physics();
        let declarer = Seat::ALL[i % 4];
        let auction = Auction::won_by(declarer, Bid::Points(30)).unwrap();
        let brute = Brute {
            net: FieldNet::from_bytes(NET).unwrap(),
            rules: Rules::new(decl).unwrap(),
            viewer: (i / 4 % 4) as u8,
            bid: 30,
            bt: i % 2,
            margin,
            said: RefCell::default(),
        };
        // The net plays every seat up to the viewer's turn with two to four tiles left.
        let (mut rec, mut record) = (Rec::opening(declarer.index() as u8), Vec::new());
        while rec.plays() < [14, 16, 17][i % 3] || rec.seat() != brute.viewer {
            if rec.finished() {
                break;
            }
            let may = brute.net_plays(hands[rec.seat() as usize] & !rec.played, &rec);
            let nth = (rng.next_u64() % u64::from(may.count_ones())) as usize;
            let tile = (0..28).filter(|t| may >> t & 1 == 1).nth(nth).unwrap();
            record.push((rec, tile));
            rec = rec.advance(tile, &brute.rules);
        }
        if rec.finished() {
            continue;
        }
        let viewer = brute.viewer as usize;
        let dealt = DominoSet::from_bits(hands[viewer]).unwrap();
        let plays: Vec<Domino> = record.iter().map(|p| Domino::ALL[p.1 as usize]).collect();
        let frame = Frame::new(auction, physics, Seat::ALL[viewer], dealt, plays).unwrap();
        let weight = |d: &[u32; 4]| {
            let one = |(k, (at, tile)): (usize, &(Rec, u8))| {
                let seat = at.seat();
                // What the seat held then: what it holds now and what it has played since.
                let since = record[k..].iter().filter(|p| p.0.seat() == seat).fold(0u32, |m, p| m | 1 << p.1);
                if seat == brute.viewer { 1 } else { brute.draws(*tile, d[seat as usize] | since, at) }
            };
            record.iter().enumerate().map(one).product::<u128>()
        };
        let worlds = frame.worlds().map(|w| Seat::ALL.map(|s| w.hand(s).bits()));
        let deals: Vec<Deal> = worlds.map(|d| (d, weight(&d))).filter(|d| d.1 > 0).collect();
        let net = || FieldNet::from_bytes(NET).unwrap();
        let (root, contract) = (Root::Posterior, frame.contract());
        let (actions, mass): (Vec<(Domino, u128)>, u128) = if let Some(m) = margin {
            let mixer = NetMixer::new(net(), decl, contract, m).unwrap();
            let x = mixed::Solver::new(&frame, &mixer, root).unwrap().solve(2, 1 << 22, u64::MAX).unwrap();
            (x.actions, x.mass)
        } else {
            let reader = NetReader::new(net(), decl, contract).unwrap();
            let x = Solver::new(&frame, &reader, root).unwrap().solve(2, 1 << 22, u64::MAX).unwrap();
            assert_eq!(x.mass, deals.len() as u64, "i {i}: the deals the net's plays allow");
            (x.actions.iter().map(|a| (a.0, a.1.into())).collect(), x.mass.into())
        };
        // The solver divides out what a seat's weights share, so the two agree as fractions.
        let all = brute.count(&deals);
        for (t, v) in &actions {
            let won = brute.after(t.index() as u8, &deals, &rec);
            assert_eq!(lowest(*v, mass), lowest(won, all), "i {i}: {t}");
            uncertain += usize::from(*v != 0 && *v != mass);
        }
        taught += usize::from((deals.len() as u128) < frame.count_worlds());
        checked += 1;
    }
    (checked, uncertain, taught)
}
