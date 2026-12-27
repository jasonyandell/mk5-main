// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The second construction the exact solvers (`silas::player::orders`, `silas::player::hands`)
//! are held to, written from the rules: list every deal, keep those whose seats would have
//! played the record, and solve by grouping deals on what the viewer sees.

use std::collections::BTreeMap;

use silas::player::Root;
use silas::player::orders::Order;
use silas::{Auction, Bid, Domino, DominoSet, Frame, Physics, Seat};

use super::{Rng, physics};

/// What the table has seen: every tile played, the open trick, and by seat the tiles of the
/// suits it has failed to follow.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    pub gone: DominoSet,
    pub down: &'a [Domino],
    pub lacks: [DominoSet; 4],
}

/// The tile a seat plays from its hand at a table.
pub type Rule<'a> = &'a dyn Fn(&Physics, usize, DominoSet, Table) -> Domino;

/// The tile a seat plays from `hand` on the tiles `down`, under a public order, said the plain way.
pub fn play(p: &Physics, order: Order, hand: DominoSet, down: &[Domino]) -> Domino {
    let legal: Vec<Domino> = p.legal_plays(hand, down.first().copied()).iter().collect();
    let fewest = |ts: &[Domino]| *ts.iter().min_by_key(|d| (p.count(**d), d.index())).unwrap();
    match order {
        Order::Lowest => legal[0],
        Order::Highest => legal[legal.len() - 1],
        Order::Table => {
            let Some(lead) = down.first() else {
                let doubles: Vec<Domino> = legal.iter().copied().filter(|d| d.is_double()).collect();
                return doubles.last().copied().unwrap_or_else(|| fewest(&legal));
            };
            let q = p.led_context(*lead);
            let strength = |d: Domino| p.trick_key(d, q);
            let mut best = 0;
            for i in 1..down.len() {
                if strength(down[i]) > strength(down[best]) {
                    best = i;
                }
            }
            if down.len() >= 2 && best == down.len() - 2 {
                return *legal.iter().min_by_key(|d| (std::cmp::Reverse(p.count(**d)), d.index())).unwrap();
            }
            let winners = legal.iter().copied().filter(|d| strength(*d) > strength(down[best]));
            winners.min_by_key(|d| (strength(*d), d.index())).unwrap_or_else(|| fewest(&legal))
        }
    }
}

fn shown(p: &Physics, seat: usize, t: Table, d: Domino) -> [DominoSet; 4] {
    let mut lacks = t.lacks;
    if let Some(lead) = t.down.first() {
        let suit = p.incidence(p.led_context(*lead));
        if !suit.contains(d) {
            lacks[seat] = lacks[seat].union(suit);
        }
    }
    lacks
}

#[derive(Clone)]
pub struct Deal {
    pub hands: [DominoSet; 4],
}

pub struct Brute<'a> {
    pub p: &'a Physics,
    pub rule: Rule<'a>,
    pub viewer: usize,
    pub declaring: usize,
    pub threshold: u32,
}

impl Brute<'_> {
    /// The most deals of `deals`, which share everything the viewer sees, that one plan wins.
    fn best(&self, deals: &[Deal], leader: usize, t: Table, banked: [u32; 2]) -> usize {
        if let [a, b, c, d] = *t.down {
            let taker = self.p.trick_winner(Seat::ALL[leader], [a, b, c, d]).index();
            let mut now = banked;
            now[taker % 2] += self.p.trick_points([a, b, c, d]);
            return self.best(deals, taker, Table { down: &[], ..t }, now);
        }
        let mine = self.viewer % 2 == self.declaring;
        if banked[self.declaring] >= self.threshold {
            return if mine { deals.len() } else { 0 };
        }
        if banked[1 - self.declaring] > self.p.total_points() - self.threshold {
            return if mine { 0 } else { deals.len() };
        }
        let seat = (leader + t.down.len()) % 4;
        if seat == self.viewer {
            let legal = self.p.legal_plays(deals[0].hands[seat], t.down.first().copied());
            return legal.iter().map(|d| self.after(d, seat, deals, leader, t, banked)).max().unwrap();
        }
        let mut groups: BTreeMap<usize, Vec<Deal>> = BTreeMap::new();
        for w in deals {
            groups.entry((self.rule)(self.p, seat, w.hands[seat], t).index()).or_default().push(w.clone());
        }
        groups.into_iter().map(|(i, g)| self.after(Domino::ALL[i], seat, &g, leader, t, banked)).sum()
    }

    fn after(&self, d: Domino, seat: usize, deals: &[Deal], leader: usize, t: Table, banked: [u32; 2]) -> usize {
        let next: Vec<Deal> = deals
            .iter()
            .map(|w| {
                let mut w = w.clone();
                w.hands[seat].remove(d);
                w
            })
            .collect();
        let mut gone = t.gone;
        gone.insert(d);
        let down = [t.down, &[d]].concat();
        self.best(&next, leader, Table { gone, down: &down, lacks: shown(self.p, seat, t, d) }, banked)
    }
}

/// Every legal tile's value at the frame, and how many deals its record allows.
pub fn solve(frame: &Frame, rule: Rule, root: Root) -> (Vec<(Domino, u64)>, u64) {
    let (p, viewer) = (frame.physics(), frame.viewer().index());
    let (deals, lacks) = consistent(frame, rule, root);
    let contract = frame.contract();
    let brute =
        Brute { p, rule, viewer, declaring: contract.declarer().team().index(), threshold: contract.threshold() };
    let t = Table { gone: frame.played(), down: frame.prefix(), lacks };
    let legal = p.legal_plays(frame.kernel().viewer_hand(), frame.lead());
    let values =
        legal.iter().map(|d| (d, brute.after(d, viewer, &deals, frame.leader().index(), t, frame.banked()) as u64));
    (values.collect(), deals.len() as u64)
}

/// The deals of the frame whose other seats would have played its record, and what each seat
/// has shown it lacks.
fn consistent(frame: &Frame, rule: Rule, root: Root) -> (Vec<Deal>, [DominoSet; 4]) {
    let p = frame.physics();
    let mut lacks = [DominoSet::EMPTY; 4];
    let mut gone = DominoSet::EMPTY;
    let mut steps = Vec::new();
    for trick in frame.tricks() {
        let mut down = Vec::new();
        for (s, d) in trick {
            steps.push((s.index(), *d, gone, down.clone(), lacks));
            lacks = shown(p, s.index(), Table { gone, down: &down, lacks }, *d);
            gone.insert(*d);
            down.push(*d);
        }
    }
    let deals = frame
        .worlds()
        .map(|w| Deal { hands: Seat::ALL.map(|s| w.hand(s)) })
        .filter(|w| {
            let mut held = w.hands;
            for (s, d) in frame.history() {
                held[s.index()].insert(*d);
            }
            root == Root::FiberUniform
                || steps.iter().all(|(s, d, gone, down, lacks)| {
                    let t = Table { gone: *gone, down, lacks: *lacks };
                    let ok = *s == frame.viewer().index() || rule(p, *s, held[*s], t) == *d;
                    held[*s].remove(*d);
                    ok
                })
        })
        .collect();
    (deals, lacks)
}

/// A seeded deal played to the viewer's turn once `n` tiles are down, the others by the rule
/// and the viewer at random. None when the hand ends first.
pub fn position(rng: &mut Rng, decl: &str, rule: Rule, viewer: Seat, n: usize) -> Option<Frame> {
    let deck = rng.shuffled();
    let hands: [DominoSet; 4] = std::array::from_fn(|s| deck[7 * s..7 * s + 7].iter().copied().collect());
    let p = physics(decl);
    let declarer = Seat::ALL[rng.below(4)];
    let auction = Auction::won_by(declarer, Bid::Points(30 + rng.below(5) as u32)).unwrap();
    let mut frame = Frame::new(auction.clone(), p.clone(), declarer, hands[declarer.index()], vec![]).unwrap();
    let mut lacks = [DominoSet::EMPTY; 4];
    while frame.plays().len() < n || frame.next_actor() != Some(viewer) {
        let s = frame.next_actor()?;
        let hand = hands[s.index()].difference(frame.played());
        let t = Table { gone: frame.played(), down: frame.prefix(), lacks };
        let d = if s == viewer {
            let l: Vec<Domino> = p.legal_plays(hand, frame.lead()).iter().collect();
            l[rng.below(l.len())]
        } else {
            rule(&p, s.index(), hand, t)
        };
        lacks = shown(&p, s.index(), t, d);
        frame = frame.after(d).unwrap();
    }
    Frame::new(auction, p, viewer, hands[viewer.index()], frame.plays().to_vec()).ok()
}
