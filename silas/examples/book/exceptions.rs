// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! STRATEGY-FUSION FENCE, a sanctioned showcase: the clairvoyant solver sorts
//! the hidden deals of one position into those where a book rule's tile works
//! and those where it does not. The counts say how the deals divide; they are
//! never a seat's value. The ruling: wiki/topics/strategy-fusion-fence.md.
//!
//! Find exception deals for the book's rules (issue #121). Random deals are
//! played by the book's rules in the book player's order, and each late
//! decision is asked: the rule allows one tile; is it the better tile in most
//! of the deals the mover cannot tell apart, with a few where another tile
//! wins the hand and the rule's tile loses it? Those few are the exceptions.
//! For each, the one hidden fact that best tells them from the rest is named.
//!
//! `cargo run --release --features clairvoyant --example exceptions -- SEED DEALS BID [LEFT [POLICY]]`
//! prints one JSON object a line, for positions of at most LEFT tiles a hand
//! (and of one policy's decisions only, after random legal play). The deals
//! picked for the page are in `exceptions.json`, and `-- page` prints them as
//! the page shows them; `tests/book_exceptions.rs` checks them.

use std::collections::HashMap;

use serde_json::json;
use silas::reference::Straight42;
use silas::*;

#[path = "../../tests/common/exceptions.rs"]
mod picked;

use picked::ROLE;

const LEAD: [(&str, &str); 7] = [
    ("first-lead", include_str!("first-lead.silas")),
    ("crisis", include_str!("crisis.silas")),
    ("dead-double", include_str!("dead-double.silas")),
    ("bidders-plan", include_str!("bidders-plan.silas")),
    ("partner-leads", include_str!("partner-leads.silas")),
    ("trump-set", include_str!("trump-set.silas")),
    ("setter-leads", include_str!("setter-leads.silas")),
];
const FOLLOW: [(&str, &str); 13] = [
    ("defend-the-84", include_str!("defend-the-84.silas")),
    ("trump-set", include_str!("trump-set.silas")),
    ("partner-plays-the-top-trump", include_str!("partner-plays-the-top-trump.silas")),
    ("donate-when-safe", include_str!("donate-when-safe.silas")),
    ("protect-the-count", include_str!("protect-the-count.silas")),
    ("pounce", include_str!("pounce.silas")),
    ("take-the-trick", include_str!("take-the-trick.silas")),
    ("helper-stretch", include_str!("helper-stretch.silas")),
    ("dead-double", include_str!("dead-double.silas")),
    ("shed-for-a-void", include_str!("shed-for-a-void.silas")),
    ("low-from-a-pair", include_str!("low-from-a-pair.silas")),
    ("follow-with-the-off", include_str!("follow-with-the-off.silas")),
    ("follow-low", include_str!("follow-low.silas")),
];

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    fn deal(&mut self) -> [DominoSet; 4] {
        let mut tiles = Domino::ALL.to_vec();
        for i in (1..tiles.len()).rev() {
            tiles.swap(i, self.below(i + 1));
        }
        std::array::from_fn(|s| tiles[7 * s..7 * s + 7].iter().copied().collect())
    }

    fn pick(&mut self, set: DominoSet) -> Domino {
        set.iter().nth(self.below(set.len())).expect("a tile to pick")
    }
}

fn shown(set: DominoSet) -> String {
    set.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" ")
}

/// Hidden facts a person can check in a deal: who holds a tile, who holds
/// none of a suit.
fn facts(frame: &Frame) -> Vec<(String, Box<dyn Fn(&World) -> bool>)> {
    let mut all: Vec<(String, Box<dyn Fn(&World) -> bool>)> = Vec::new();
    for s in Seat::ALL.into_iter().filter(|s| *s != frame.viewer()) {
        for d in frame.kernel().pool().iter() {
            all.push((format!("the {} holds the {d}", ROLE[s.index()]), Box::new(move |w| w.hand(s).contains(d))));
        }
        for q in Context::ALL {
            let suit = frame.physics().incidence(q);
            if !suit.is_disjoint(frame.kernel().pool()) {
                all.push((
                    format!("the {} is out of {q:?}", ROLE[s.index()]),
                    Box::new(move |w| w.hand(s).is_disjoint(suit)),
                ));
            }
        }
    }
    all
}

/// The rest of the hand after `first`, every seat playing its best open-handed
/// tile (the bid first, then points), and the bidder's side's final points.
fn line(at: &OpenPosition, first: Domino, solver: &mut ClairvoyantSolver) -> (String, u32) {
    let mut plays = vec![first];
    let mut at = at.play(first).unwrap();
    while at.next_actor().is_some() {
        let make = solver.solve(&at, Objective::Make).unwrap();
        let margin = solver.solve(&at, Objective::Margin).unwrap();
        let sign = if make.declaring { 1 } else { -1 };
        let best = |d: &Domino| (sign * make.value(*d).unwrap(), sign * margin.value(*d).unwrap());
        let tile = at.legal().iter().max_by_key(best).unwrap();
        plays.push(tile);
        at = at.play(tile).unwrap();
    }
    (plays.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" "), at.banked()[0])
}

/// The decision's exceptions, if the rule's one tile is the better tile in
/// more of the hidden deals than some rival is.
fn exceptions(frame: &Frame, policy: &str, rule: &str, book: Domino) -> Vec<serde_json::Value> {
    let physics = frame.physics();
    let viewer = frame.viewer();
    let declaring = viewer.team() == frame.contract().declarer().team();
    let worlds: Vec<World> = frame.worlds().collect();
    let mut solver = ClairvoyantSolver::new(physics);
    // Per world, whether each legal tile wins the hand for the mover's side.
    let wins: Vec<RootValues> =
        worlds.iter().map(|w| solver.solve(&OpenPosition::at(frame, w).unwrap(), Objective::Make).unwrap()).collect();
    let won = |i: usize, d: Domino| (wins[i].value(d).unwrap() == 1) == declaring;
    let legal = physics.legal_plays(frame.kernel().viewer_hand(), frame.lead());
    let mut found = Vec::new();
    for rival in legal.iter().filter(|d| *d != book) {
        let only = |a: Domino, b: Domino| (0..worlds.len()).filter(|&i| won(i, a) && !won(i, b)).collect::<Vec<_>>();
        let (rule_only, rival_only) = (only(book, rival), only(rival, book));
        if rival_only.is_empty() || rule_only.len() <= rival_only.len() {
            continue;
        }
        // The fact true in most exceptions and fewest deals where the rule wins.
        let (fact, hit, miss) = facts(frame)
            .into_iter()
            .map(|(name, holds)| {
                let hit = rival_only.iter().filter(|&&i| holds(&worlds[i])).count();
                let miss = rule_only.iter().filter(|&&i| holds(&worlds[i])).count();
                (name, hit, miss)
            })
            .max_by_key(|(_, hit, miss)| *hit as i64 * rule_only.len() as i64 - *miss as i64 * rival_only.len() as i64)
            .unwrap();
        let open = OpenPosition::at(frame, &worlds[rival_only[0]]).unwrap();
        let (book_line, rival_line) = (line(&open, book, &mut solver), line(&open, rival, &mut solver));
        let deal = |i: usize| Seat::ALL.map(|s| shown(worlds[i].hand(s)));
        found.push(json!({
            "policy": policy, "rule": rule, "trump": physics.name(), "bid": frame.contract().bid().value(),
            "left": frame.capacity_of_viewer(), "mover": ROLE[viewer.index()],
            "plays": frame.plays().iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" "),
            "trick": frame.prefix().iter().map(|d| d.to_string()).collect::<Vec<_>>().join(" "),
            "leader": ROLE[frame.leader().index()], "banked": frame.banked(),
            "book": book.to_string(), "rival": rival.to_string(),
            "deals": worlds.len(), "rule_only": rule_only.len(), "rival_only": rival_only.len(),
            "fact": fact, "fact_hit": hit, "fact_miss": miss,
            "book_line": book_line, "rival_line": rival_line,
            "exception": deal(rival_only[0]), "usual": deal(rule_only[0]),
        }));
    }
    found
}

trait Capacity {
    fn capacity_of_viewer(&self) -> usize;
}

impl Capacity for Frame {
    /// Tiles in the mover's hand.
    fn capacity_of_viewer(&self) -> usize {
        self.kernel().viewer_hand().len()
    }
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["page"] {
        for e in picked::picked() {
            println!("### {}\n\n{}", e.policy, e.text());
        }
        return Ok(());
    }
    let wanted = (args.len() > 4).then(|| args.remove(4));
    let args: Vec<u64> = args.iter().map(|a| a.parse().expect("a number")).collect();
    let (seed, deals, bid, left) = (args[0], args[1], args[2] as u32, args.get(3).map_or(3, |n| *n as usize));
    let suits: Vec<Physics> = Straight42::ALL.iter().take(7).map(|r| r.physics()).collect();
    let mut compiled: HashMap<(&str, usize), CompiledPolicy> = HashMap::new();
    for (p, physics) in suits.iter().enumerate() {
        for (name, source) in LEAD.iter().chain(&FOLLOW) {
            let program: PolicyProgram = source.parse()?;
            compiled.insert((name, p), program.compile(&Registry::standard(), physics)?);
        }
    }
    let mut rng = Rng(seed);
    for _ in 0..deals {
        let hands = rng.deal();
        // The bidder calls his longest suit, and passes the deal by with under four.
        let held = |p: usize| suits[p].incidence(suits[p].trump().unwrap()).intersection(hands[0]).len();
        let trump = (0..7).max_by_key(|&p| held(p)).unwrap();
        if held(trump) < 4 {
            continue;
        }
        let physics = &suits[trump];
        let contract = Contract::new(Seat::S0, Bid::number(bid)?, physics.clone())?;
        let auction = Auction::won_by(Seat::S0, contract.bid())?;
        let mut plays: Vec<Domino> = Vec::new();
        let mut seat = Some(Seat::S0);
        while let Some(viewer) = seat {
            let frame = Frame::new(auction.clone(), physics.clone(), viewer, hands[viewer.index()], plays.clone())?;
            let (to_make, to_set) = frame.to_make_and_set();
            if to_make == 0 || to_set == 0 {
                break;
            }
            let order: &[(&str, &str)] = if frame.lead().is_none() { &LEAD } else { &FOLLOW };
            let mut choice = None;
            for (name, _) in order {
                let allowed = compiled[&(*name, trump)].allowed(&frame, &mut Budget::new(1_000_000_000))?;
                if let DecisionProvenance::RelationalRule { name: rule } = allowed.provenance {
                    choice = Some((*name, rule, allowed.tiles));
                    break;
                }
            }
            let legal = physics.legal_plays(frame.kernel().viewer_hand(), frame.lead());
            let tiles = match &choice {
                Some((policy, rule, tiles)) => {
                    let small = frame.capacity_of_viewer() <= left
                        && frame.count_worlds() <= if wanted.is_some() { 40_000 } else { 2_000 };
                    let small = small && wanted.as_ref().is_none_or(|w| w == policy);
                    if small && tiles.len() == 1 && legal.len() > 1 {
                        for e in exceptions(&frame, policy, rule, tiles.iter().next().unwrap()) {
                            println!("{e}");
                        }
                    }
                    *tiles
                }
                None => legal,
            };
            // One policy alone is asked wherever legal play leads: the book's own
            // bidder reaches some of its positions only on the first trick.
            plays.push(rng.pick(if wanted.is_some() { legal } else { tiles }));
            seat = frame.after(*plays.last().unwrap())?.next_actor();
        }
    }
    Ok(())
}
