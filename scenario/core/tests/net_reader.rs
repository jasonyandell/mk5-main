// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! The shipped field net in the other three seats of Silas's exact player, against a second
//! construction: list every deal, keep those in which the net plays the record
//! (`FieldNet::decide`, one seat at a time on the planner's own `Rec`), and group them by what
//! the viewer sees.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use scenario_core::field::FieldNet;
use scenario_core::physics::ZebPhysics;
use scenario_core::planner::{Rec, SplitMix};
use scenario_core::reader::NetReader;
use scenario_core::rules::Rules;
use silas::player::hands::Solver;
use silas::player::Root;
use silas::{Auction, Bid, Domino, DominoSet, Frame, Seat};

const NET: &[u8] = include_bytes!("../../../zeb/net/margin_d250k_h128x64.fnet");

struct Brute {
    net: FieldNet,
    rules: Rules,
    viewer: u8,
    bid: i32,
    bt: usize,
    /// What the net has said, by table and hand: deals share hands, and a debug net is slow.
    said: RefCell<HashMap<(Rec, u32), u8>>,
}

impl Brute {
    fn net_plays(&self, hand: u32, rec: &Rec) -> u8 {
        let ask = || self.net.decide(&self.rules, rec.seat(), hand, rec, self.bid, self.bt);
        *self.said.borrow_mut().entry((*rec, hand)).or_insert_with(ask)
    }

    /// The most deals of `deals`, which look alike to the viewer, that one plan wins.
    fn best(&self, deals: &[[u32; 4]], rec: &Rec) -> u64 {
        let mine = self.viewer as usize % 2 == self.bt;
        let all = deals.len() as u64;
        if i32::from(rec.banked[self.bt]) >= self.bid {
            return if mine { all } else { 0 };
        }
        if i32::from(rec.banked[1 - self.bt]) > 42 - self.bid {
            return if mine { 0 } else { all };
        }
        let seat = rec.seat();
        let mut groups: BTreeMap<u8, Vec<[u32; 4]>> = BTreeMap::new();
        if seat == self.viewer {
            let legal = self.rules.legal(deals[0][seat as usize], rec.led());
            return (0..28).filter(|t| legal >> t & 1 == 1).map(|t| self.after(t, deals, rec)).max().unwrap();
        }
        for d in deals {
            groups.entry(self.net_plays(d[seat as usize], rec)).or_default().push(*d);
        }
        groups.iter().map(|(t, g)| self.after(*t, g, rec)).sum()
    }

    fn after(&self, tile: u8, deals: &[[u32; 4]], rec: &Rec) -> u64 {
        let seat = rec.seat() as usize;
        let next: Vec<[u32; 4]> = deals
            .iter()
            .map(|d| {
                let mut d = *d;
                d[seat] &= !(1 << tile);
                d
            })
            .collect();
        self.best(&next, &rec.advance(tile, &self.rules))
    }
}

#[test]
fn the_net_in_the_seats_gives_what_listing_every_deal_gives() {
    let mut rng = SplitMix::new(105);
    let (mut checked, mut uncertain, mut taught) = (0, 0, 0);
    for i in 0..60usize {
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
            said: RefCell::default(),
        };
        // The net plays every seat up to the viewer's turn with two to four tiles left.
        let (mut rec, mut record) = (Rec::opening(declarer.index() as u8), Vec::new());
        while rec.plays() < [14, 16, 17][i % 3] || rec.seat() != brute.viewer {
            if rec.finished() {
                break;
            }
            let tile = brute.net_plays(hands[rec.seat() as usize] & !rec.played, &rec);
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
        let deals: Vec<[u32; 4]> = frame
            .worlds()
            .map(|w| Seat::ALL.map(|s| w.hand(s).bits()))
            .filter(|d| {
                record.iter().enumerate().all(|(k, (at, tile))| {
                    let seat = at.seat();
                    // What the seat held then: what it holds now and what it has played since.
                    let since = record[k..].iter().filter(|p| p.0.seat() == seat).fold(0u32, |m, p| m | 1 << p.1);
                    seat == brute.viewer || brute.net_plays(d[seat as usize] | since, at) == *tile
                })
            })
            .collect();
        let reader = NetReader::new(FieldNet::from_bytes(NET).unwrap(), decl, frame.contract()).unwrap();
        let x = Solver::new(&frame, &reader, Root::Posterior).unwrap().solve(2, 1 << 22, u64::MAX).unwrap();
        assert_eq!(x.mass, deals.len() as u64, "i {i}: the deals the net's plays allow");
        for (t, v) in &x.actions {
            assert_eq!(*v, brute.after(t.index() as u8, &deals, &rec), "i {i}: {t}");
            uncertain += usize::from(*v != 0 && *v != x.mass);
        }
        taught += usize::from(u128::from(x.mass) < frame.count_worlds());
        checked += 1;
    }
    assert!(checked >= 40 && uncertain >= 10 && taught >= 20, "{checked} {uncertain} {taught}");
}
