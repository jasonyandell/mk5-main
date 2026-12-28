// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! STRATEGY-FUSION FENCE, sanctioned: the clairvoyant solver sorts the hidden
//! deals of single positions, a count of deals and never a seat's value. The
//! ruling: wiki/topics/strategy-fusion-fence.md.
//!
//! The exception deals of `examples/book/exceptions.json`, one for each of the
//! book's rules but the first lead (whose two are `tests/book_repaired.rs`'s):
//! the rule allows its one tile there, the deal is one the mover cannot rule
//! out, the counts and the hidden fact are as stated, both lines are legal and
//! end as stated, and the wiki page shows exactly this.
#[path = "common/exceptions.rs"]
mod exceptions;

use exceptions::picked;
use silas::*;

const PAGE: &str = include_str!("../../wiki/topics/repaired-book.md");

fn source(policy: &str) -> String {
    let path = format!("{}/examples/book/{policy}.silas", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn each_rule_but_the_first_lead_has_one_exception() {
    let names: Vec<String> = picked().into_iter().map(|e| e.policy).collect();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/book");
    let mut policies: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|f| f.unwrap().file_name().to_str().unwrap().strip_suffix(".silas").map(str::to_owned))
        // crisis-read is crisis.silas with another trigger.
        .filter(|p| source(p).contains("(policy ") && p != "first-lead" && p != "crisis-read")
        .collect();
    policies.sort();
    assert_eq!(names, policies);
}

#[test]
fn the_rule_allows_its_one_tile_there() {
    for e in picked() {
        let policy: PolicyProgram = source(&e.policy).parse().unwrap();
        let frame = e.frame();
        let compiled = policy.compile(&Registry::standard(), frame.physics()).unwrap();
        let allowed = compiled.allowed(&frame, &mut Budget::new(1_000_000_000)).unwrap();
        assert_eq!(allowed.provenance, DecisionProvenance::RelationalRule { name: e.rule.clone() }, "{}", e.policy);
        assert_eq!(allowed.tiles, DominoSet::single(e.book), "{}", e.policy);
    }
}

#[test]
fn the_deals_divide_as_stated() {
    for e in picked() {
        let frame = e.frame();
        let declaring = frame.viewer().team() == frame.contract().declarer().team();
        let mut solver = ClairvoyantSolver::new(frame.physics());
        let (mut all, mut usual, mut rare) = (0, Vec::new(), Vec::new());
        for world in frame.worlds() {
            let values = solver.solve(&OpenPosition::at(&frame, &world).unwrap(), Objective::Make).unwrap();
            let wins = |d: Domino| (values.value(d).unwrap() == 1) == declaring;
            let hands = Seat::ALL.map(|s| world.hand(s));
            all += 1;
            match (wins(e.book), wins(e.other)) {
                (true, false) => usual.push(hands),
                (false, true) => rare.push(hands),
                _ => {}
            }
        }
        assert_eq!([all, usual.len(), rare.len()], e.deals, "{}", e.policy);
        assert!(usual.len() > rare.len(), "{}: the exception is the rarer case", e.policy);
        assert!(rare.contains(&e.hands), "{}: the deal shown is an exception", e.policy);
        assert!(rare.iter().all(|h| e.fact.holds_in(h)), "{}", e.policy);
        assert_eq!(usual.iter().filter(|h| e.fact.holds_in(h)).count(), e.fact_elsewhere, "{}", e.policy);
    }
}

#[test]
fn both_lines_are_best_play_to_the_end() {
    for e in picked() {
        let declaring = e.frame().viewer().team() == Seat::S0.team();
        let mut solver = ClairvoyantSolver::new(e.contract.declaration());
        for (line, tile, wins) in [(&e.book_line, e.book, false), (&e.other_line, e.other, true)] {
            assert_eq!(line[0], tile);
            // Every play after the first keeps the bid's value.
            let mut at = e.after(&line[..1]);
            for d in &line[1..] {
                let values = solver.solve(&at, Objective::Make).unwrap();
                assert!(values.tied_best().contains(*d), "{}: {d} gives the hand away", e.policy);
                at = at.play(*d).unwrap();
            }
            assert_eq!(at.next_actor(), None);
            assert_eq!(e.contract.makes(at.banked()[0]) == declaring, wins, "{}", e.policy);
        }
    }
}

#[test]
fn the_page_shows_these_deals() {
    for e in picked() {
        let text = e.text();
        assert!(PAGE.contains(&text), "{}: the page should read (--example exceptions -- page):\n{text}", e.policy);
    }
}
