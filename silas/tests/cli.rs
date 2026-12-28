// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! STRATEGY-FUSION FENCE: one test asks the command for `(clairvoyant-dd-make)`,
//! to show it refused above the cap. The ruling:
//! wiki/topics/strategy-fusion-fence.md.
//!
//! The `silas` command on the book's hands.

use std::process::Command;

fn silas(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_silas"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("the silas command runs");
    let text = String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap();
    (out.status.success(), text)
}

#[test]
fn eval_prints_the_fired_rule_its_witnesses_and_the_allowed_set() {
    let policy = "examples/book/gates/c01a-top-trump-for-the-donation.silas";
    let (ok, out) = silas(&["eval", "--hand", "hand-32", "--trick", "2", "--seat", "bidder", "--policy", policy]);
    assert!(ok, "{out}");
    assert!(out.contains("hand-32: trick 2, the bidder (S0) to play"), "{out}");
    assert!(out.contains("fired: rule lead-the-top-trump"), "{out}");
    assert!(out.contains("6-0  <=  b=S0 p=S2 top=6-0"), "{out}");
    assert!(out.contains("allowed: 6-0\n  plays: 6-0"), "{out}");
    let (ok, out) = silas(&["eval", "--hand", "hand-30", "--trick", "3", "--seat", "left", "--policy", policy]);
    assert!(ok && out.contains("fired: no rule; the fallback"), "{out}");
}

#[test]
fn bid_prints_the_call_its_rule_and_the_declaration() {
    let (ok, out) = silas(&["bid", "examples/book/bidding/risk-budget.silas", "--hand", "hand-1"]);
    assert!(ok, "{out}");
    assert!(out.contains("hand-1: the bidder (S0) to call; S3 shook: no calls; marks to 7"), "{out}");
    // The computed call, 42 less the six at risk under sixes, and its witness.
    assert!(out.contains("calls 36, by rule priced\n    q6  <=  t=q6"), "{out}");
    assert!(out.contains("if the rest pass, declares straight42/P6, by rule least-at-risk\n    q6  <=  t=q6"), "{out}");
    // Over a 39 the 36 is no legal bid: the rule passes, and so does the hand.
    let (ok, out) = silas(&["bid", "examples/book/bidding/risk-budget.silas", "--hand", "hand-1", "--calls", "39"]);
    assert!(ok && out.contains("legal: pass 40 41 42 84") && out.contains("calls pass, by the fallback"), "{out}");
    // Over another seat's 35 the partner of Hand 32 passes, by the fallback.
    let args = ["--hand", "hand-32", "--seat", "partner", "--calls", "35", "--scoring", "points"];
    let (ok, out) = silas(&[&["bid", "examples/book/bidding/bid-only-enough.silas"][..], &args].concat());
    assert!(ok && out.contains("S0 shook: S1 35; points to 250"), "{out}");
    assert!(out.contains("legal: pass 36 37") && out.contains("calls pass, by the fallback"), "{out}");
    let (ok, out) = silas(&["bid", "examples/book/bidding/risk-budget.silas", "--hand", "hand-1", "--seat", "left"]);
    assert!(!ok && out.contains("gives only the bidder's hand"), "{out}");
}

#[test]
fn query_prints_the_exact_answer_with_its_authority() {
    let (ok, out) = silas(&["query", "examples/six-five-guarded.silas", "--hand", "hand-34"]);
    assert!(ok, "{out}");
    assert!(out.contains("399072960 worlds, as 27 points resolving 5-1 5-3 6-5"), "{out}");
    assert!(out.contains("P(answer) = 33/95 (exact)"), "{out}");
    assert!(out.contains("bids 84: 42 points for 2 mark(s)"), "{out}");
}

#[test]
fn query_reads_the_auction_as_evidence_exactly_given_the_policies() {
    // Hand 29, the partner at trick one: the bidder holds two doubles or
    // more in 2949/4522 of the worlds, and in 1197/1517 of those where
    // bid-only-enough opens 30 and declares fours from his hand.
    let file = "examples/book/bidding/bidder-holds-two-doubles.silas";
    let (ok, out) = silas(&["query", file, "--hand", "hand-29", "--seat", "partner"]);
    assert!(ok && out.contains("P(answer) = 2949/4522 (exact)"), "{out}");
    let read = [
        "--auction",
        "30,pass,pass,pass",
        "--read",
        "bidder=examples/book/bidding/bid-only-enough.silas",
        "--offered",
        "P6,P5,P4,P3,P2,P1,P0",
    ];
    let (ok, out) = silas(&[&["query", file, "--hand", "hand-29", "--seat", "partner"][..], &read].concat());
    assert!(ok, "{out}");
    assert!(out.contains("auction: S3 shook: S0 30, S1 pass, S2 pass, S3 pass"), "{out}");
    // His lead is read too, and says nothing: the policy has no play rules,
    // and its fallback is silence.
    assert!(
        out.contains(
            "read S0: bid-only-enough calls 30 and declares straight42/P4, and bid-only-enough allows its plays 4-0, \
             from 3034 of the 27132"
        ),
        "{out}"
    );
    assert!(out.contains("P(answer) = 1197/1517 (exact_given(S0 bids by bid-only-enough#"), "{out}");
    // A book hand's own auction is a convention: a reading names the table's,
    // and it must be won as the hand's contract is. Before any play there is
    // nothing else to read.
    let (ok, out) = silas(&["query", file, "--hand", "hand-29", "--read", read[3]]);
    assert!(!ok && out.contains("nothing to read"), "{out}");
    let (ok, out) = silas(&["query", file, "--hand", "hand-29", "--auction", "30,pass,pass,pass"]);
    assert!(!ok && out.contains("go with --read"), "{out}");
    let (ok, out) = silas(&["query", file, "--hand", "hand-29", "--auction", "pass,30,pass,pass", "--read", read[3]]);
    assert!(!ok && out.contains("is not won by the bidder (S0) at 30"), "{out}");
}

#[test]
fn query_reads_a_losing_31_and_a_35_bidders_hand_law() {
    // W42-p054-b, the deal of Hand 33 under our auction, the left setter at
    // trick one (the bidder has led the 4-4): his partner's 31 read as
    // bid-only-enough's lifts "a double" from 4739/5168 to 29351/31263.
    let pips = ["--offered", "P6,P5,P4,P3,P2,P1,P0"];
    let at = ["--hand", "hand-33", "--seat", "left"];
    let file = "examples/book/bidding/losing-31-holds-a-double.silas";
    let (ok, out) = silas(&[&["query", file][..], &at].concat());
    assert!(ok && out.contains("P(answer) = 4739/5168 (exact)"), "{out}");
    let read = [
        "--auction",
        "30,pass,31,35",
        "--shaker",
        "bidder",
        "--read",
        "right=examples/book/bidding/bid-only-enough.silas",
    ];
    let (ok, out) = silas(&[&["query", file][..], &at, &read, &pips].concat());
    assert!(ok && out.contains("auction: S0 shook: S1 30, S2 pass, S3 31, S0 35"), "{out}");
    assert!(out.contains("P(answer) = 29351/31263 (exact_given(S3 bids by bid-only-enough#"), "{out}");
    // W42-p054-a: "two offs" reads the bidder's whole hand, above the cap
    // by placement; his hand law answers it. Uniformly 231/1292; his 35 and
    // fours read as risk-budget's, with the 4-4 he led, make it certain.
    let file = "examples/book/bidding/bidder-holds-two-offs.silas";
    let law = ["--law", "bidder"];
    let (ok, out) = silas(&[&["query", file][..], &at, &law].concat());
    assert!(ok && out.contains("as 38760 points, the hand law of S0"), "{out}");
    assert!(out.contains("P(answer) = 231/1292 (exact)"), "{out}");
    let read = ["--auction", "35,pass,pass,pass", "--read", "bidder=examples/book/bidding/risk-budget.silas"];
    let (ok, out) = silas(&[&["query", file][..], &at, &read, &pips].concat());
    assert!(!ok && out.contains("cap of 100000 points"), "{out}");
    let (ok, out) = silas(&[&["query", file][..], &at, &read, &pips, &law].concat());
    assert!(ok && out.contains("from 1587 of the 38760 hands it could hold"), "{out}");
    assert!(out.contains("as 1587 points, the hand law of S0"), "{out}");
    assert!(out.contains("P(answer) = 1 (exact_given(S0 bids by risk-budget#"), "{out}");
    // A law is of a hidden seat, and reads that seat's hand alone.
    let (ok, out) = silas(&[&["query", file][..], &at, &["--law", "left"]].concat());
    assert!(!ok && out.contains("S1 is the viewer"), "{out}");
    let (ok, out) = silas(&[&["query", file][..], &at, &["--law", "right"]].concat());
    assert!(!ok && out.contains("the hand law of S3 resolves his hand alone"), "{out}");
}

#[test]
fn query_reads_the_plays_as_evidence_exactly_given_the_policies() {
    // S-0140-e: Hand 31 trick 6, the left setter on lead. Uniformly the
    // bidder holds both trumps out in 2 of the 15 worlds; with the right
    // setter's plays read as protect-the-count's, in both that remain.
    let file = "examples/book/reading/bidder-holds-the-trumps-out.silas";
    let at = ["--hand", "hand-31", "--trick", "6", "--seat", "left"];
    let (ok, out) = silas(&[&["query", file][..], &at].concat());
    assert!(
        ok && out.contains("15 worlds, as 4 points resolving 2-0 6-2") && out.contains("P(answer) = 2/15 (exact)"),
        "{out}"
    );
    let read = ["--read", "right=examples/book/protect-the-count.silas"];
    let (ok, out) = silas(&[&["query", file][..], &at, &read].concat());
    assert!(ok, "{out}");
    assert!(out.contains("read S3: protect-the-count allows its plays 3-2 4-0 5-1 3-3 4-1, from 2 of the 9"), "{out}");
    assert!(out.contains("15 worlds (2 kept)"), "{out}");
    assert!(out.contains("P(answer) = 1 (exact_given(S3 plays within protect-the-count#"), "{out}");
    let (ok, out) = silas(&[&["query", file][..], &at, &read, &["--likelihood", "uniform"]].concat());
    assert!(ok && out.contains("15 worlds (weighing 1/60)"), "{out}");
    assert!(out.contains("P(answer) = 1 (exact_given(S3 plays uniformly within protect-the-count#"), "{out}");
    let (ok, out) = silas(&[&["query", file][..], &at, &read, &["--likelihood", "random"]].concat());
    assert!(!ok && out.contains("--likelihood is consistent or uniform"), "{out}");
}

#[test]
fn query_states_the_lay_down_and_the_claim_exactly() {
    let (ok, out) = silas(&["query", "examples/book/lay-down.silas", "--hand", "hand-21"]);
    assert!(ok && out.contains("399072960 worlds, as 1 points resolving nothing"), "{out}");
    assert!(out.contains("P(answer) = 1 (exact)"), "{out}");
    let (ok, out) = silas(&["query", "examples/book/lay-down.silas", "--hand", "hand-34"]);
    assert!(ok && out.contains("P(answer) = 0 (exact)"), "{out}");
    // Hand 32's claim is in the narrated line's tail: the 5-4 led, the bidder to play.
    let args = ["--hand", "hand-32", "--trick", "4", "--seat", "bidder"];
    let (ok, out) = silas(&[&["query", "examples/book/claim-the-rest.silas"][..], &args].concat());
    assert!(ok && out.contains("S3:5-4\n") && out.contains("P(answer) = 1 (exact)"), "{out}");
    // The double-dummy bound reads every hidden tile: refused above the cap.
    std::fs::write(
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("dd.silas"),
        "(query (roles)\n  (out)\n  (pattern (clairvoyant-dd-make)))\n",
    )
    .unwrap();
    let dd = concat!(env!("CARGO_TARGET_TMPDIR"), "/dd.silas");
    let (ok, out) = silas(&["query", dd, "--hand", "hand-21"]);
    assert!(!ok && out.contains("exceeds its cap of 100000 points"), "{out}");
}

#[test]
fn query_decides_a_dominance_exactly_without_a_hand() {
    let (ok, out) = silas(&["query", "examples/book/cross-game/last-mark-points.silas"]);
    assert!(ok && out.contains("10500 states, 43 outcomes"), "{out}");
    assert!(out.contains("bid alone (S-0082-a)") && out.contains("  holds (exact)"), "{out}");
    let (ok, out) = silas(&["query", "examples/book/cross-game/two-marks-out.silas"]);
    assert!(ok, "{out}");
    assert!(
        out.contains(
            "fails (exact): from 5-0, the hand ending 42 to 0: the first leaves 6-0 and the second 7-0 (won by T0)"
        ),
        "{out}"
    );
}

#[test]
fn check_compiles_every_example_and_fmt_checks_and_rewrites() {
    let (ok, out) = silas(&["check"]);
    assert!(ok && out.contains(" 0 failed"), "{out}");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("messy.silas");
    std::fs::write(&path, "(query (roles)   (out))").unwrap();
    let file = path.to_str().unwrap();
    let (ok, out) = silas(&["fmt", "--check", file]);
    assert!(!ok && out.contains("not formatted"), "{out}");
    let (ok, _) = silas(&["fmt", file]);
    assert!(ok);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "(query (roles)\n  (out))\n");
    let (ok, out) = silas(&["fmt", "--check", file]);
    assert!(ok, "{out}");
    // An error in a file names its line and column.
    std::fs::write(&path, "(query (roles)\n  (out) (pattern (mystery)))").unwrap();
    let (ok, out) = silas(&["check", path.parent().unwrap().to_str().unwrap()]);
    assert!(!ok && out.contains("messy.silas:2:18: unregistered predicate mystery"), "{out}");
}

#[test]
fn eval_says_why_each_earlier_rule_passed_and_takes_the_policy_as_its_file() {
    let args = ["--hand", "hand-28", "--trick", "3", "--seat", "left"];
    let (ok, out) = silas(&[&["eval", "examples/book/pounce.silas"][..], &args].concat());
    assert!(ok, "{out}");
    assert!(
        out.contains("passed: rule no-count-on-a-lost-trick: stops at (some (roles his) (trick-play pard his))"),
        "{out}"
    );
    assert!(out.contains("passed: rule play-a-ten-now: stops at (count give 10)"), "{out}");
    assert!(out.contains("fired: rule play-a-five-now\n    3-2  <=  me=S1 l=S0 give=3-2"), "{out}");
    // --policy still names it; a query handed to eval says where it goes.
    let (ok, same) = silas(&[&["eval", "--policy", "examples/book/pounce.silas"][..], &args].concat());
    assert!(ok && same == out, "{same}");
    let (ok, out) = silas(&["eval", "examples/book/lay-down.silas", "--hand", "hand-21"]);
    assert!(!ok && out.contains("is not a policy: silas query examples/book/lay-down.silas"), "{out}");
}

#[test]
fn coverage_counts_each_rule_and_each_step_over_the_books_hands() {
    let (ok, out) = silas(&["coverage", "examples/book/protect-the-count.silas", "--hand", "hand-33"]);
    assert!(ok, "{out}");
    assert!(out.contains("over 24 frames of hand-33, and 0 random deals"), "{out}");
    assert!(out.contains("rule follow-the-master-without-count: decided 1, allowed 1, answered 1 of 24"), "{out}");
    assert!(out.contains("  12/24  (setter me)\n"), "{out}");
    assert!(out.contains("   1/24  (count-tile counted)\n  the fallback decided 23 of 24"), "{out}");
    // A step that never holds is flagged; so is a rule that never decides.
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("never.silas");
    let never =
        "(include book)\n(policy never\n  (rule r (play a)\n    (own-legal a)\n    (mine b)\n    (tile a b)))\n";
    std::fs::write(&path, never).unwrap();
    let (ok, out) = silas(&["coverage", path.to_str().unwrap(), "--hand", "hand-28"]);
    assert!(ok && out.contains("! rule r: decided 0") && out.contains("!      0/"), "{out}");
    assert!(out.lines().any(|l| l.starts_with("    !") && l.ends_with("(tile a b)")), "{out}");
    // A query is covered too, where it reads only the viewer's frame.
    let (ok, out) = silas(&["coverage", "examples/book/lay-down.silas", "--hand", "hand-21"]);
    assert!(ok && out.contains("held at 1 of 1") && out.contains("1/1  (certain-make)"), "{out}");
}

#[test]
fn the_trump_set_rules_are_rare_not_broken() {
    // The book narrates three trump sets and no position where its rules for
    // them apply: over its 205 frames no rule decides, and the frames that
    // reach the setter's ruff (one, two and one, by rule) have no trump to
    // ruff with.
    let (ok, out) = silas(&["coverage", "examples/book/trump-set.silas"]);
    assert!(ok, "{out}");
    for rule in
        ["trump-a-big-double", "trump-a-double", "trump-in-on-count", "feed-the-trump-holder", "lead-a-high-trump"]
    {
        assert!(out.contains(&format!("rule {rule}: decided 0, allowed 0, answered 0 of 205")), "{out}");
    }
    assert!(out.contains("   1/205  (own-legal ruff)\n    !      0/205  (trump-tile ruff)"), "{out}");
    assert!(out.contains("   2/205  (own-legal ruff)\n    !      0/205  (trump-tile ruff)"), "{out}");
    // Over 1,000 seeded random deals (28,205 frames with the book's) the ruff
    // rules stop at the setter's ruff, where no frame holds a trump (so the
    // clause for a second trump is not what silences them); the feed reaches
    // a holder who may yet trump and finds no count; the lead fires.
    let (ok, out) = silas(&["coverage", "examples/book/trump-set.silas", "--random", "1000"]);
    assert!(ok, "{out}");
    assert!(out.contains("rule trump-a-double: decided 0, allowed 0, answered 0 of 28205"), "{out}");
    assert!(out.contains("  14/28205  (own-legal ruff)\n    !      0/28205  (trump-tile ruff)"), "{out}");
    assert!(out.contains("   3/28205  (own-legal give)\n    !      0/28205  (count-tile give)"), "{out}");
    assert!(out.contains("rule lead-a-high-trump: decided 7, allowed 7, answered 7 of 28205"), "{out}");
}

#[test]
fn coverage_over_a_bidding_policys_contracts_and_a_play_model() {
    // Issue 141 from Silas files alone: the contracts an optimist's auctions
    // make, played with the bidder drawing trump and the setters keeping
    // theirs. The book's hands are not the policy's and are left out.
    let args = [
        "coverage",
        "examples/book/trump-set.silas",
        "--random",
        "300",
        "--bidders",
        "examples/populations/optimist-2.silas",
        "--offered",
        "P6,P5,P4,P3,P2,P1,P0",
        "--play",
        "examples/populations/draw-trump.silas",
    ];
    let (ok, out) = silas(&args);
    assert!(ok, "{out}");
    assert!(out.starts_with("coverage of policy trump-set over 300 random deals\n"), "{out}");
    assert!(
        out.contains("contracts: optimist-2 makes every call (the shaker drawn, marks to 7) and declares from P6 P5"),
        "{out}"
    );
    assert!(out.contains("300 contracts from 1918 deals (1618 passed out); bids 30 x300"), "{out}");
    assert!(out.contains("play: every seat uniformly within what draw-trump allows"), "{out}");
    assert!(
        out.contains("rule trump-a-double: decided 9, allowed 12, answered 12 of 8400, in 11 of the 300 random deals"),
        "{out}"
    );
    // Without --play, uniformly random legal tiles; without --random, nothing
    // to bid on; and the book's hands are not the policy's.
    let (ok, out) = silas(&args[..8]);
    assert!(ok && out.contains("play: every seat a uniformly random legal tile"), "{out}");
    let (ok, out) =
        silas(&["coverage", "examples/book/trump-set.silas", "--play", "examples/populations/draw-trump.silas"]);
    assert!(!ok && out.contains("--bidders and --play make the random deals: give --random N"), "{out}");
    let (ok, out) = silas(&[&args[..6], &["--hand", "hand-1"]].concat());
    assert!(!ok && out.contains("--hand does not apply"), "{out}");
}

#[test]
fn expand_prints_the_core_and_check_prints_warnings() {
    let (ok, out) = silas(&["expand", "examples/book/lay-down.silas"]);
    assert!(ok && out.contains("(roles (chair b))\n  (out)\n  (pattern\n    (viewer b)\n    (declarer b)"), "{out}");
    // check takes a file as well as a directory, and warns without failing.
    let (ok, out) = silas(&["check", "examples/book/crisis.silas"]);
    assert!(ok, "{out}");
    assert!(out.contains("crisis.silas:83:7: warning: always true: his and l"), "{out}");
    assert!(out.contains("1 compiled, 0 failed, 1 warnings"), "{out}");
}

#[test]
fn a_misspelt_option_an_unknown_hand_or_command_is_refused_with_the_choices() {
    let (ok, out) = silas(&["query", "examples/book/lay-down.silas", "--hand", "hand-21", "--trik", "2"]);
    assert!(
        !ok && out.contains("no option --trik here; the options are --hand, --trick, --seat, --cap, --book"),
        "{out}"
    );
    let (ok, out) = silas(&["query", "examples/book/lay-down.silas", "--hand", "hand-99"]);
    assert!(!ok && out.contains("no hand hand-99 in the book; the hands are hand-1,"), "{out}");
    let (ok, out) = silas(&["frobnicate"]);
    assert!(!ok && out.contains("no command frobnicate") && out.contains("silas coverage"), "{out}");
    let (ok, out) = silas(&["help"]);
    assert!(ok && out.starts_with("usage:"), "{out}");
}

#[test]
fn construction_emits_replayable_records_and_keeps_counts_distinct_from_draws() {
    use silas::*;
    fn check_records(json: &serde_json::Value) {
        for rec in json["records"].as_array().unwrap() {
            let seat =
                |v: &serde_json::Value| Seat::ALL.into_iter().find(|s| s.to_string() == v.as_str().unwrap()).unwrap();
            let hand = |v: &serde_json::Value| {
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s.as_str().unwrap().parse::<Domino>().unwrap())
                    .collect::<DominoSet>()
            };
            let auction = Auction::new(
                AuctionConfig::STRAIGHT,
                seat(&rec["auction"]["shaker"]),
                rec["auction"]["calls"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s.as_str().unwrap().parse().unwrap())
                    .collect(),
            )
            .unwrap();
            let physics = rec["declaration"]
                .as_str()
                .unwrap()
                .rsplit('/')
                .next()
                .unwrap()
                .parse::<reference::Straight42>()
                .unwrap()
                .physics();
            assert_eq!(physics.identity(), rec["physics"].as_str().unwrap());
            let plays = rec["plays"].as_array().unwrap().iter().map(|d| d.as_str().unwrap().parse().unwrap()).collect();
            let f = Frame::new(auction, physics, seat(&rec["viewer"]), hand(&rec["dealt"]), plays).unwrap();
            let remaining = &rec["remaining"];
            let w = f.kernel().world(f.kernel().hidden().map(|h| hand(&remaining[h.seat.index()])));
            assert_eq!(w.hand(f.viewer()), hand(&remaining[f.viewer().index()]));
            assert!(f.contains(&w));
        }
    }
    let args = ["construct", "examples/six-five-guarded.silas", "--hand", "hand-34", "--draws", "3", "--seed", "42"];
    let (ok, out) = silas(&args);
    assert!(ok, "{out}");
    assert_eq!(silas(&args).1, out, "a seed reproduces the entire receipt");
    let json: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(json["count"], "138625344");
    assert_eq!(json["probability"], "33/95");
    assert_eq!(json["records"].as_array().unwrap().len(), 3);
    check_records(&json);
    let (ok, out) = silas(&[
        "construct",
        "examples/construction/four-fives.silas",
        "--opening",
        "--declaration",
        "P5",
        "--bid",
        "84",
        "--rank",
        "1843717075199",
    ]);
    assert!(ok, "{out}");
    let json: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(json["count"], "1843717075200");
    assert_eq!(json["sampling"], "rank");
    check_records(&json);
    // A later record: own dealt tiles, past plays and remaining hands all round trip.
    let (ok, out) = silas(&[
        "construct",
        "examples/book/reading/bidder-holds-the-trumps-out.silas",
        "--hand",
        "hand-31",
        "--trick",
        "6",
        "--seat",
        "left",
        "--rank",
        "0",
    ]);
    assert!(ok, "{out}");
    check_records(&serde_json::from_str(&out).unwrap());
}

#[test]
fn construction_refuses_scope_mixes_bad_ranks_and_budget_exhaustion() {
    let fixed = ["construct", "examples/six-five-guarded.silas", "--hand", "hand-34"];
    for extra in [
        vec!["--rank", "138625344"],
        vec!["--rank", "0", "--seed", "1"],
        vec!["--opening", "--declaration", "P5"],
        vec!["--budget", "1"],
        vec!["--cap", "1"],
        vec!["--read", "left=whatever.silas"],
    ] {
        let (ok, out) = silas(&[&fixed[..], &extra].concat());
        assert!(!ok, "{out}");
        assert!(!out.contains("silas-construction-v1"), "no partial receipt on refusal");
    }
    // Count-only is useful for a proved empty event; sampling it is refused.
    let base = ["construct", "examples/book/lay-down.silas", "--hand", "hand-34"];
    let (ok, out) = silas(&[&base[..], &["--draws", "0"]].concat());
    assert!(ok, "{out}");
    assert_eq!(serde_json::from_str::<serde_json::Value>(&out).unwrap()["count"], "0");
    let (ok, out) = silas(&base);
    assert!(!ok && out.contains("exactly empty"), "{out}");
}
