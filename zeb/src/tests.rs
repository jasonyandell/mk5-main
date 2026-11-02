// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! The player natively: the embedded net, the plans, determinism, and
//! parity with the Python referee on `tests/fixtures/parity.json`, down to
//! every scenario's outcome.

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::*;

/// Seat 0's hand in the tests: 6-6 6-5 6-4 5-5 5-4 4-4 3-3.
const HAND: [u8; 7] = [27, 26, 25, 20, 19, 14, 9];

#[test]
fn the_embedded_net_parses_and_its_id_is_its_digest() {
    let net = FieldNet::from_bytes(NET).unwrap();
    assert!((0..=6).all(|d| net.plays(d)) && !net.plays(7) && !net.plays(9));
    let digest: String = Sha256::digest(NET).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(net_id(), digest);
}

#[test]
fn worlds_are_bounded() {
    assert!(Player::new(0, 0, true).is_err());
    assert!(Player::new(MAX_WORLDS + 1, 0, true).is_err());
    assert!(Player::new(MAX_WORLDS, 0, true).is_ok());
}

#[test]
fn a_forecast_is_a_tail_and_is_deterministic() {
    let zeb = Player::new(24, 7, true).unwrap();
    let f = zeb.forecast(&HAND, &[6, 7, 9]).unwrap();
    assert_eq!(f.iter().map(|f| f.decl).collect::<Vec<_>>(), vec![6, 7, 9]);
    for x in &f {
        assert!(x.pmake.windows(2).all(|w| w[0] >= w[1]), "a tail never rises");
        assert!((-42.0..=42.0).contains(&x.mean));
    }
    assert_eq!(f, zeb.forecast(&HAND, &[6, 7, 9]).unwrap());
    assert_ne!(f, Player::new(24, 8, true).unwrap().forecast(&HAND, &[6, 7, 9]).unwrap());
}

#[test]
fn a_forecast_refuses_what_it_cannot_plan() {
    let zeb = Player::new(8, 0, true).unwrap();
    assert!(zeb.forecast(&HAND, &[6, 6]).unwrap_err().0.contains("twice"));
    assert!(zeb.forecast(&HAND, &[11]).unwrap_err().0.contains("not a declaration"));
    assert!(zeb.forecast(&HAND[..6], &[]).unwrap_err().0.contains("7 tiles"));
    assert_eq!(zeb.forecast(&HAND, &[]).unwrap(), vec![]);
}

#[test]
fn follow_me_with_the_doubles_a_suit_is_planned_like_no_trump() {
    // Declaration 8 is forecast and played as 9 is: a one-rung modeled Walt, never read.
    let (on, off) = (Player::new(24, 5, true).unwrap(), Player::new(24, 5, false).unwrap());
    // 6-6 6-1 5-3 4-3 4-0 2-2 1-0: a middling hand, not a laydown under either rule.
    let hand = [27, 22, 18, 13, 10, 5, 1];
    let f = on.forecast(&hand, &[8, 9, 10]).unwrap();
    assert_eq!(f.iter().map(|f| f.decl).collect::<Vec<_>>(), vec![8, 9, 10]);
    assert!(f.iter().all(|f| f.pmake.windows(2).all(|w| w[0] >= w[1])));
    assert_ne!(f[0].pmake, f[1].pmake, "the doubles' suit changes the hand's prospects");
    assert_ne!(f[2].pmake, f[1].pmake, "the doubles low change the hand's prospects");
    let p = Position::new(8, 1, 34, 0, &HAND, &[(1, 0), (2, 1), (3, 2)]).unwrap();
    assert_eq!(on.analyze(&p), off.analyze(&p), "declaration 8 is not read");
    let (m, h) = (on.play(&p), on.analyze(&p));
    assert_eq!((m.tile, m.forced, &m.q), (h.tile, h.forced, &h.q));
    // Seat 1 led 0-0, a double: seat 0 must follow with one of its four doubles (under 9 it would
    // be void in blanks and free to play any of its seven).
    assert!(!m.forced && m.q.len() == 4);
}

#[test]
fn a_forced_move_is_not_planned() {
    // Seat 3 leads 6-0; seat 0 holds 6-6 6-5 6-4 and must follow with one of them.
    let p = Position::new(6, 3, 30, 0, &HAND, &[(3, 21)]).unwrap();
    assert_eq!(p.legal().count_ones(), 3);
    // Seat 1 leads 3-0 into seat 0, whose only three is 3-3.
    let p = Position::new(6, 1, 30, 0, &HAND, &[(1, 6), (2, 7), (3, 8)]).unwrap();
    let zeb = Player::new(16, 0, true).unwrap();
    assert_eq!(zeb.play(&p), Move { tile: 9, forced: true, q: vec![] });
    assert_eq!(zeb.analyze(&p), Hint { tile: 9, forced: true, q: vec![], pmake: vec![] });
}

#[test]
fn play_and_analyze_agree() {
    let zeb = Player::new(32, 3, true).unwrap();
    for decl in [0, 7] {
        let p = Position::new(decl, 1, 34, 0, &HAND, &[(1, 0), (2, 1), (3, 2)]).unwrap();
        let (m, h) = (zeb.play(&p), zeb.analyze(&p));
        assert_eq!((m.tile, m.forced, &m.q), (h.tile, h.forced, &h.q));
        // q is the tail at the contract.
        for ((t, q), (u, tails)) in h.q.iter().zip(&h.pmake) {
            assert_eq!(t, u);
            assert_eq!(*q, tails[34 - 30]);
        }
    }
}

#[test]
fn reading_reads_only_plays_under_a_pip_trump() {
    let (on, off) = (Player::new(48, 2, true).unwrap(), Player::new(48, 2, false).unwrap());
    // Before the opening lead there is no play to read: the forecast is the same.
    assert_eq!(on.forecast(&HAND, &[0, 6, 7, 9]).unwrap(), off.forecast(&HAND, &[0, 6, 7, 9]).unwrap());
    // Doubles and no-trump are never read.
    for decl in [7, 9] {
        let p = Position::new(decl, 1, 34, 0, &HAND, &[(1, 0), (2, 1), (3, 2)]).unwrap();
        assert_eq!(on.analyze(&p), off.analyze(&p));
    }
    // Under a pip trump the plays move the plan.
    let p = Position::new(6, 1, 34, 0, &HAND, &[(1, 0), (2, 1), (3, 2)]).unwrap();
    assert_ne!(on.analyze(&p), off.analyze(&p));
}

// -- parity with the referee ------------------------------------------------

#[derive(Deserialize)]
struct Fixtures {
    net: String,
    positions: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    request: Request,
    referee: Referee,
}

#[derive(Deserialize)]
struct Request {
    decl: u8,
    bidder: u8,
    bid: u8,
    seat: u8,
    hand: Vec<u8>,
    plays: Vec<(u8, u8)>,
    worlds: usize,
    seed: String,
    #[serde(default = "on")]
    reading: bool,
}

fn on() -> bool {
    true
}

#[derive(Deserialize)]
struct Referee {
    tile: u8,
    forced: bool,
    #[serde(default)]
    q: Vec<(u8, f64)>,
    #[serde(default)]
    weights: Vec<f64>,
    #[serde(default)]
    outcomes: Vec<(u8, Vec<f64>)>,
    #[serde(default)]
    pmake: Vec<(u8, [f64; 13])>,
    forecast: Option<ForecastWant>,
}

#[derive(Deserialize)]
struct ForecastWant {
    decl: u8,
    mean: f64,
    pmake: [f64; 13],
}

#[test]
fn every_scenario_ends_where_the_referee_says() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/parity.json");
    let text = std::fs::read_to_string(path).expect("the fixtures: python -u -m zeb.scripts.make_fixtures");
    let fixtures: Fixtures = serde_json::from_str(&text).unwrap();
    assert_eq!(fixtures.net, net_id(), "the fixtures were made with another net");
    assert!(fixtures.positions.len() >= 39);
    for (i, Case { request: r, referee: want }) in fixtures.positions.iter().enumerate() {
        let p = Position::new(r.decl, r.bidder, r.bid, r.seat, &r.hand, &r.plays).unwrap();
        let zeb = Player::new(r.worlds, r.seed.parse().unwrap(), r.reading).unwrap();
        let hint = zeb.analyze(&p);
        assert_eq!(hint, Hint { tile: want.tile, forced: want.forced, q: want.q.clone(), pmake: want.pmake.clone() });
        assert_eq!(zeb.play(&p), Move { tile: want.tile, forced: want.forced, q: want.q.clone() }, "case {i}");
        if want.forced {
            continue;
        }
        let a = zeb.analysis(&p);
        assert_eq!((&a.weights, &a.outcomes), (&want.weights, &want.outcomes), "case {i}");
        if let Some(f) = &want.forecast {
            let got = zeb.forecast(&r.hand, &[f.decl]).unwrap();
            assert_eq!(got, vec![Forecast { decl: f.decl, mean: f.mean, pmake: f.pmake }], "case {i}");
        }
    }
}
