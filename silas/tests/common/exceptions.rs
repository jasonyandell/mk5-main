// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! STRATEGY-FUSION FENCE, sanctioned: single known deals, played face up for a
//! reader to check; no value here is a seat's. The ruling:
//! wiki/topics/strategy-fusion-fence.md.
//!
//! The picked exception deals (`examples/book/exceptions.json`): read, and
//! written out as the wiki page `repaired-book` shows them. The test checks
//! the page against this text, and `--example exceptions -- page` prints it.
#![allow(dead_code)]

use serde_json::Value;
use silas::reference::Straight42;
use silas::*;

const SOURCE: &str = include_str!("../../examples/book/exceptions.json");
pub const ROLE: [&str; 4] = ["bidder", "left setter", "partner", "right setter"];
const SUITS: [&str; 7] = ["blanks", "aces", "deuces", "treys", "fours", "fives", "sixes"];

/// A hidden fact of a deal: a seat holds a tile, or is out of a suit.
pub enum Fact {
    Holds(Seat, Domino),
    OutOf(Seat, String, DominoSet),
}

impl Fact {
    pub fn holds_in(&self, hands: &[DominoSet; 4]) -> bool {
        match self {
            Fact::Holds(s, d) => hands[s.index()].contains(*d),
            Fact::OutOf(s, _, suit) => hands[s.index()].is_disjoint(*suit),
        }
    }

    fn text(&self) -> String {
        match self {
            Fact::Holds(s, d) => format!("the {} holds the {d}", ROLE[s.index()]),
            Fact::OutOf(s, suit, _) => format!("the {} is out of {suit}", ROLE[s.index()]),
        }
    }
}

pub struct Exception {
    pub policy: String,
    pub rule: String,
    pub trump: String,
    pub contract: Contract,
    pub plays: Vec<Domino>,
    /// What each seat still holds, from the bidder round.
    pub hands: [DominoSet; 4],
    pub book: Domino,
    pub other: Domino,
    /// All the mover cannot tell apart; those only the rule's tile wins; those
    /// only the other tile wins.
    pub deals: [usize; 3],
    pub fact: Fact,
    pub fact_elsewhere: usize,
    pub book_line: Vec<Domino>,
    pub other_line: Vec<Domino>,
    pub reason: String,
}

fn tiles(v: &Value) -> Vec<Domino> {
    v.as_str().unwrap().split_whitespace().map(|d| d.parse().unwrap()).collect()
}

fn list(set: impl IntoIterator<Item = Domino>) -> String {
    set.into_iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ")
}

pub fn picked() -> Vec<Exception> {
    let root: Value = serde_json::from_str(SOURCE).expect("exceptions.json is JSON");
    let read = |e: &Value| {
        let text = |k: &str| e[k].as_str().unwrap().to_owned();
        let physics = text("trump").parse::<Straight42>().unwrap().physics();
        let seat = Seat::ALL[ROLE.iter().position(|r| *r == e["fact"]["seat"]).unwrap()];
        let fact = match (e["fact"]["holds"].as_str(), e["fact"]["out_of"].as_str()) {
            (Some(d), None) => Fact::Holds(seat, d.parse().unwrap()),
            (None, Some("trump")) => Fact::OutOf(seat, "trump".into(), physics.incidence(physics.trump().unwrap())),
            (None, Some(pip)) => {
                let p: usize = pip.parse().unwrap();
                let suit = Context::Natural(Pip::new(p as u8).unwrap());
                Fact::OutOf(seat, SUITS[p].into(), physics.incidence(suit))
            }
            _ => panic!("a fact holds a tile or is out of a suit"),
        };
        let number = |v: &Value| v.as_u64().unwrap();
        let trump: usize = text("trump")[1..].parse().unwrap();
        Exception {
            policy: text("policy"),
            rule: text("rule"),
            trump: SUITS[trump].into(),
            contract: Contract::new(Seat::S0, Bid::number(number(&e["bid"]) as u32).unwrap(), physics).unwrap(),
            plays: tiles(&e["plays"]),
            hands: std::array::from_fn(|s| tiles(&e["hands"][s]).into_iter().collect()),
            book: text("book").parse().unwrap(),
            other: text("other").parse().unwrap(),
            deals: std::array::from_fn(|i| number(&e["deals"][i]) as usize),
            fact,
            fact_elsewhere: number(&e["fact_elsewhere"]) as usize,
            book_line: tiles(&e["book_line"]),
            other_line: tiles(&e["other_line"]),
            reason: text("reason"),
        }
    };
    root["exceptions"].as_array().unwrap().iter().map(read).collect()
}

impl Exception {
    /// The mover's frame: his own tiles dealt back from the record.
    pub fn frame(&self) -> Frame {
        let physics = self.contract.declaration();
        let mut dealt = self.hands;
        let (mut leader, mut trick) = (Seat::S0, Vec::new());
        for d in &self.plays {
            dealt[leader.plus(trick.len()).index()].insert(*d);
            trick.push(*d);
            if let Ok(full) = <[Domino; 4]>::try_from(trick.as_slice()) {
                leader = physics.trick_winner(leader, full);
                trick.clear();
            }
        }
        let mover = leader.plus(trick.len());
        let auction = Auction::won_by(Seat::S0, self.contract.bid()).unwrap();
        Frame::new(auction, physics.clone(), mover, dealt[mover.index()], self.plays.clone()).unwrap()
    }

    /// The deal, every hand face up.
    pub fn open(&self) -> OpenPosition {
        let frame = self.frame();
        OpenPosition::new(self.contract.clone(), self.hands, frame.leader(), frame.prefix().to_vec(), frame.banked())
            .unwrap()
    }

    /// The position after `line`, every play checked legal.
    pub fn after(&self, line: &[Domino]) -> OpenPosition {
        line.iter().fold(self.open(), |at, d| {
            assert!(at.legal().contains(*d), "{}: {d} is not legal", self.policy);
            at.play(*d).unwrap()
        })
    }

    /// The line, the trick it finishes and each later one apart.
    fn tricks(&self, line: &[Domino]) -> String {
        let first = 4 - self.frame().prefix().len();
        let (head, rest) = line.split_at(first.min(line.len()));
        std::iter::once(head).chain(rest.chunks(4)).map(|t| list(t.iter().copied())).collect::<Vec<_>>().join(", ")
    }

    /// The deal as the page shows it.
    pub fn text(&self) -> String {
        let frame = self.frame();
        let role = |s: Seat| ROLE[s.index()];
        let [us, them] = frame.banked();
        let mover = role(frame.viewer());
        let bid = match self.contract.bid().value() {
            84 => "84 bid".to_owned(),
            b => format!("{b} bid"),
        };
        let trick = match frame.prefix() {
            [] => format!("The {mover} leads."),
            plays => {
                let leader = role(frame.leader());
                format!("The {leader} led, and the trick so far is {}; the {mover} plays.", list(plays.iter().copied()))
            }
        };
        let hands: Vec<String> =
            Seat::ALL.iter().map(|&s| format!("{} {}", role(s), list(self.hands[s.index()].iter()))).collect();
        let [all, usual, rare] = self.deals;
        let points = |line: &[Domino]| {
            let final_points = self.after(line).banked()[0];
            format!("{final_points}, {}", if self.contract.makes(final_points) { "made" } else { "set" })
        };
        let exceptions = match rare {
            1 => "In that one".to_owned(),
            2 => "In both".to_owned(),
            _ => format!("In all {rare}"),
        };
        format!(
            "{} trump, {bid}, points {us} to {them}. {trick}\n\n\
             - *Hands:* {}.\n\
             - *The rule's {}:* {} ({}).\n\
             - *The {} instead:* {} ({}).\n\
             - *Why:* {}\n\
             - *How often:* of the {all} deals the {mover} cannot tell apart, only the {} wins in {usual} and only the \
             {} in {rare}. {exceptions} {}, and in {} of the {usual}.\n",
            self.trump[..1].to_uppercase() + &self.trump[1..],
            hands.join("; "),
            self.book,
            self.tricks(&self.book_line),
            points(&self.book_line),
            self.other,
            self.tricks(&self.other_line),
            points(&self.other_line),
            self.reason,
            self.book,
            self.other,
            self.fact.text(),
            if self.fact_elsewhere == 0 { "none".to_owned() } else { self.fact_elsewhere.to_string() },
        )
    }
}
