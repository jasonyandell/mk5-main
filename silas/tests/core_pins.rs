// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The core every file of the crate reads to, pinned. A Silas text is read
//! to its core: definitions expanded, sugar rewritten, roles and outputs
//! spelled out. The core prints as itself (`Display`), so equal prints are
//! equal programs. The pins were taken from the files as they stood before the
//! surface sugar (2026-10-13), and a file or prelude added since is pinned as
//! first written (the auction's: `examples/book/bidding/`, `lib/bidding.silas`);
//! any rewrite of a file, or of a prelude, into the sugar must read to the same
//! core, and these pins prove it. The auction's files were re-pinned once, when
//! the aggregate (`card`, `points`) replaced their literal bounds: a new core by
//! design, whose meaning `tests/bidding.rs` holds to the old on every hand.
//! `crisis.silas` was re-pinned then too, its meaning changed on purpose: the
//! aggregate states the "most tiles out" its encoding had left as a gap.
//! Twelve pins moved on purpose with the encoding's repairs of 2026-10-14
//! (#146), each a rule brought back inside its own header's scope and pinned
//! by a `repair_` test of `tests/book_rules.rs`: the files `crisis`,
//! `dead-double`, `first-lead`, `follow-with-the-off`, `low-from-a-pair`,
//! `partner-plays-the-top-trump` and `protect-the-count`; the prelude's
//! `winner-cannot-be-beaten` and `crisis`; and, reading those, `safe-trick`,
//! `donate-when-safe` and `bidders-plan` (its text unchanged).
//! Thirteen pins moved with functions as numbers (#144), a new core form
//! read where a family of literals was, each held to the old meaning
//! (`tests/functions.rs`, `tests/bidding.rs`): the files `bid-only-enough`
//! and `never-32-or-33` (the least raise as a number) and `setter-leads`
//! (`lead-sets` and the bid of 35); the prelude's `every-trick` (`(<= 42
//! (bid))`), `lead-sets` (one sum) and, reading `every-trick`, `wins-nothing`
//! and the files `bidders-plan`, `defend-the-84`, `low-from-a-pair`,
//! `protect-the-count`, `shed-for-a-void`, `repaired/one-off-lead-trump` and
//! `repaired/one-off-partner-ruffs` (their texts unchanged). Eleven prelude
//! definitions were removed (`bid-35-or-more`, `to-set-within-*`,
//! `*-sets-with-*`).
//! One pin moved with the computed call (#148): `risk-budget`, its thirteen
//! levels one rule, held to them on every hand (`tests/bidding.rs`). The
//! prelude's `risk` (a number) is pinned new; `risk-at-most`, now `(<= (risk
//! t) n)`, reads to its old core; `less-at-risk` was removed.
//! Two pins moved with the header audit (#153, 2026-10-14), each a meaning
//! changed on purpose and pinned by a test of `tests/book_rules.rs`:
//! `setter-leads` (the low tile the book avoids is one that calls for a five
//! and no ten, and it goes last; `s0126a_`) and `low-from-a-pair` (the spare
//! of a pair whose other suit is already held goes, the pair stays;
//! `s0133j_`).
//!
//! One pin was added with the reading written in a policy file (#162,
//! 2026-10-14): `crisis-read`, pinned as first written; its core prints its
//! `(reading ...)` form, and no other file's core changed.
//!
//! Two pins were added with the book's overbidders (#163, 2026-10-14):
//! `populations/set-bid` and `populations/ten-count-35`, pinned as first
//! written.
//!
//! The book's Ch. 9 menu (#155, 2026-10-16) added `bidding/menu` and the
//! prelude's `four-doubles` and `high-off`, pinned as first written, and
//! moved one pin on purpose: `risk-budget` declares doubles or no trump where
//! the table offers them (`tests/bidding.rs`; offered only the pip trumps,
//! every call and declaration is the pinned digest's, on every hand).
//!
//! The bidder's guard for an off (#245, 2026-10-22) added the prelude's
//! `stands-for-the-double` (the double, or the top tile left in the off's
//! suit, p. 77) and moved four pins on purpose, each pinned by a test of
//! `tests/book_rules.rs` (Hand 23's 6-5 saved ahead of the 6-1): the prelude's
//! `bare-off`, the file `bidders-plan`, and, reading `bare-off`, `first-lead`
//! and `follow-with-the-off` (their texts unchanged).
//!
//! The trick the bidder cannot spare (#245, 2026-12-25) added the prelude's
//! `trick-sets` and moved one pin on purpose, `helper-stretch`, whose new rule
//! `win-the-trick-that-sets` is pinned by `tests/book_rules.rs` (Hand 23's 6-6
//! on a trump lead a setter is taking).
//!
//! The two-trump line (Hands 26 and 27, 2026-12-27) added the prelude's
//! `more-trumps-out-than-he-draws` and `out-of-trumps`, and moved these pins on
//! purpose, each pinned by a test of `tests/book_rules.rs` or `tests/bidding.rs`:
//! the prelude's `crisis` (a bidder out of trumps is in one) and the files
//! that read it, `crisis`, `crisis-read`, `dead-double` and `bidders-plan`;
//! `first-lead` (the straight off first only with a second off); and
//! `bidding/menu` (the two-trump call). It moved again that day, when five
//! doubles worth just 30 went to two trumps (`tests/bidding.rs`).
//!
//! The 84 defender's choice between two doubles or two pairs (S-0097-a,
//! 2026-12-27) added the prelude's `pair-needs`, `watched-for` and
//! `fewer-watched-for`, and moved one file on purpose, `defend-the-84`, pinned
//! by `tests/book_rules.rs`.
//!
//! The off refused where nothing left beats it in the suit led (#146) was our
//! clause, not the book's (roster 0218, 2026-12-27): dropped from
//! `follow-with-the-off`, whose pin moved, pinned by `tests/book_rules.rs`
//! (`an_off_no_live_tile_beats_in_the_suit_followed_is_still_an_off`).
//!
//! Lone trump in the trump-set rules (2026-12-27; job 0214) moved one pin on
//! purpose: `examples/book/trump-set.silas` dropped the C22 gate's
//! second-trump clause (`(own-legal other) (trump-tile other)`) from its three
//! ruff rules, pinned by `lone_trump_ruffs_in_a_trump_set` in
//! `tests/book_rules.rs` and `wiki/experiments/lone-trump-set-2026-12-27.md`.
//!
//! Count kept off the setters' trick (roster 0237, 2026-12-27) moved one pin on
//! purpose, `follow-with-the-off`, whose off is count only while his partner is
//! taking the trick (pp. 37 and 111), pinned by `tests/book_rules.rs`
//! (`s0144i_the_bidder_` and `s0057a_the_bidder_`).
//!
//! Each prelude definition is pinned by the core of a query that calls it on
//! roles of its parameters' sorts, so a definition no file calls is pinned too;
//! a number definition by a comparison that reads it, `(<= (name ...) 5)`.
//!
//! On a mismatch the test prints the whole table, to compare by eye. A pin
//! changes only when a file's meaning is meant to change.

use std::fmt::Write;
use std::path::PathBuf;

use silas::*;

/// FNV-1a over a core's text: a pin, not a security property.
fn digest(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

fn silas_files() -> Vec<PathBuf> {
    fn walk(dir: PathBuf, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(path, out);
            } else if path.extension().is_some_and(|x| x == "silas") {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples"), &mut files);
    files.sort();
    files
}

/// The preludes' definitions, each as a query calling it: `(define name
/// (roles (sort p) ...)` heads every one, on one line. Each is named by its
/// library's file.
fn prelude_calls() -> Vec<(String, String)> {
    [("book", include_str!("../lib/book.silas")), ("bidding", include_str!("../lib/bidding.silas"))]
        .into_iter()
        .flat_map(|(library, text)| library_calls(library, text))
        .collect()
}

fn library_calls(library: &str, text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| line.strip_prefix("(define "))
        .map(|rest| {
            let (name, params) = rest.split_once(" (roles").unwrap();
            let params: Vec<(&str, &str)> = params
                .split('(')
                .filter_map(|p| p.split(')').next())
                .filter_map(|p| p.trim().split_once(' '))
                .collect();
            let args: Vec<String> = params
                .iter()
                .map(|(sort, p)| match *sort {
                    "number" => "5".to_owned(),
                    "team" => "T0".to_owned(),
                    _ => format!("arg-{p}"),
                })
                .collect();
            let roles: Vec<String> = params
                .iter()
                .filter(|(sort, _)| !matches!(*sort, "number" | "team"))
                .map(|(sort, p)| format!("({sort} arg-{p})"))
                .collect();
            let query = format!(
                "(include {library}) (query (roles {}) (out) (pattern ({name} {})))",
                roles.join(" "),
                args.join(" ")
            );
            (format!("lib/{library}.silas:{name}"), query)
        })
        .collect()
}

fn table() -> String {
    let mut out = String::new();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for path in silas_files() {
        let name = path.strip_prefix(&root).unwrap().display().to_string();
        let text = std::fs::read_to_string(&path).unwrap();
        // A file of comments alone (an odds claim with no query) reads to nothing.
        let core = match Program::parse(&text, &name) {
            Ok(Program::Query(q)) => q.to_string(),
            Ok(Program::Policy(p)) => p.to_string(),
            Ok(Program::Dominance(d)) => d.to_string(),
            Err(e) if e.0.ends_with("found nothing") => String::new(),
            Err(e) => panic!("{e}"),
        };
        writeln!(out, "{name} {:016x}", digest(&core)).unwrap();
    }
    for (name, query) in prelude_calls() {
        // A number definition is pinned by a comparison that reads it.
        let core = query
            .parse::<Query>()
            .or_else(|e| match query.split_once("(pattern ") {
                Some((head, call)) if e.0.contains("is a number, not a clause") => {
                    format!("{head}(pattern (<= {} 5)))", &call[..call.len() - 2]).parse::<Query>()
                }
                _ => Err(e),
            })
            .unwrap()
            .to_string();
        writeln!(out, "{name} {:016x}", digest(&core)).unwrap();
    }
    out
}

#[test]
fn every_file_and_every_prelude_definition_reads_to_its_pinned_core() {
    let now = table();
    let pinned = include_str!("data/core-pins.txt");
    assert!(now.lines().count() > 140, "{now}");
    assert_eq!(now, pinned, "the cores changed; the table now:\n{now}");
}
