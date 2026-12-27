// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! Unit tests for the count-flow zone classifier, replay invariants, and
//! early-cutoff parity with `scenario_core::planner::decide`.

#[allow(dead_code)]
#[path = "../examples/count_flow_drop.rs"]
mod count_flow_drop;

use count_flow_drop::{
    classify_exact, classify_zone, fmt_tile, hand_mask, measure_arm_zones, parse_tile,
    tile_count_pts, zeb_config, CountState, CutoffMode, CutoffPlanner, ExactStatus, Zone,
    COUNT_TILES, NET, TOTAL_COUNT,
};
use scenario_core::field::FieldNet;
use scenario_core::planner::{analyze_line, decide, Decision, Rec};
use scenario_core::rules::Rules;

/// Deal 1 from Count Terrain: 2-2 3-3 4-0 5-5 6-3 6-5 6-6.
const DEAL1_HAND: [&str; 7] = ["2-2", "3-3", "4-0", "5-5", "6-3", "6-5", "6-6"];

#[test]
fn count_tiles_sum_to_35_and_round_trip() {
    let sum: u8 = COUNT_TILES.iter().map(|&(_, pts)| pts).sum();
    assert_eq!(sum, TOTAL_COUNT);
    for &(id, pts) in &COUNT_TILES {
        assert_eq!(tile_count_pts(id), pts);
        assert_eq!(parse_tile(&fmt_tile(id)), id);
    }
    let all_pts: u8 = (0..28u8).map(tile_count_pts).sum();
    assert_eq!(all_pts, TOTAL_COUNT);
}

#[test]
fn zone_classification_matches_zones_py_and_exact_subset_property() {
    // Exhaustive check over all reachable (theirs_count, out_count) multiples of 5 with sum <= 35.
    for theirs in (0..=35u8).step_by(5) {
        for out in (0..=(35 - theirs)).step_by(5) {
            let ours = 35 - theirs - out;
            let z = classify_zone(theirs, out);
            match z {
                Zone::Locked => {
                    assert!(theirs + out <= 5);
                    assert!(ours >= 30, "locked implies ours_count >= 30, so exact make at bid 30");
                    assert_eq!(classify_exact(ours, theirs, 30), ExactStatus::Make);
                }
                Zone::Dead => {
                    assert!(theirs >= 15);
                    assert_eq!(classify_exact(ours, theirs, 30), ExactStatus::Set);
                }
                Zone::Contested => {
                    assert_eq!(theirs, 10);
                }
                Zone::Open => {
                    assert!(theirs <= 5 && theirs + out > 5);
                }
            }
        }
    }
}

#[test]
fn zeb_replay_invariants_and_cutoff_parity_on_deal1() {
    let field = FieldNet::from_bytes(NET).expect("embedded net parses");
    let hand_tiles: Vec<u8> = DEAL1_HAND.iter().map(|s| parse_tile(s)).collect();
    let own = hand_mask(&hand_tiles);
    let worlds = 64;
    let seed = 0;

    for decl in [6u8, 3u8] {
        let rules = Rules::new(decl).unwrap();
        let cfg = zeb_config(field.clone(), worlds, seed, true);
        let rec = Rec::opening(0);
        let d = Decision {
            rules: &rules,
            viewer: 0,
            own,
            rec,
            bid: 30,
            bidder: 0,
            plays: &[],
            auction: None,
        };
        let analysis = analyze_line(&cfg, &d, None);
        let (core_tile, core_q, core_nodes, _) = decide(&cfg, &d, None);

        // 1. CutoffPlanner::ExactPoints must match scenario_core::planner::decide bit-for-bit.
        let root_cs = CountState { theirs_count: 0, out_count: TOTAL_COUNT };
        let run_exact = CutoffPlanner::run(
            &rules, &field, 0, 0, 30, rec, root_cs, seed, false,
            CutoffMode::ExactPoints, &analysis.worlds, &analysis.weights,
        );
        assert_eq!(run_exact.tile, core_tile, "ExactPoints tile matches scenario_core");
        assert_eq!(run_exact.q, core_q, "ExactPoints q matches scenario_core bit-for-bit");
        assert_eq!(run_exact.nodes, core_nodes, "ExactPoints node count matches scenario_core");

        // 2. CutoffMode::None and CutoffMode::CountFlow must give identical q (pmake) to ExactPoints.
        let run_none = CutoffPlanner::run(
            &rules, &field, 0, 0, 30, rec, root_cs, seed, false,
            CutoffMode::None, &analysis.worlds, &analysis.weights,
        );
        let run_cf = CutoffPlanner::run(
            &rules, &field, 0, 0, 30, rec, root_cs, seed, false,
            CutoffMode::CountFlow, &analysis.worlds, &analysis.weights,
        );
        assert_eq!(run_cf.q, run_none.q, "CountFlow cutoff leaves every tile's pmake unchanged");
        assert_eq!(run_exact.q, run_none.q, "ExactPoints cutoff leaves every tile's pmake unchanged");
        assert!(run_exact.nodes <= run_cf.nodes && run_cf.nodes <= run_none.nodes);

        // 3. Replay invariants: zone shares sum to 1, monotonic droppable, locked=>make, dead=>set.
        let line = analysis.line.as_ref().unwrap();
        let (_, steps) = line.iter().find(|(t, _)| *t == analysis.tile).unwrap();
        let az = measure_arm_zones(
            &rules, &field, 0, 30, analysis.tile, &analysis.worlds, &analysis.weights, steps,
        );
        for k in 0..=7 {
            let sum: f64 = az.bands[k].iter().sum();
            assert!((sum - 1.0).abs() < 1e-12, "k={k}: zone shares must sum to 1, got {sum}");
            assert!(
                az.droppable_cf[k] <= az.exact[k][2] + 1e-12,
                "k={k}: count-flow droppable must be <= exact decided"
            );
            if k > 0 {
                assert!(az.droppable_cf[k] + 1e-12 >= az.droppable_cf[k - 1]);
                assert!(az.exact[k][2] + 1e-12 >= az.exact[k - 1][2]);
            }
        }
        // At trick 7, open == 0 and pmake == locked + contested_made.
        assert!(az.bands[7][1].abs() < 1e-12, "at k=7 open share must be 0");
        assert!((az.pmake - (az.bands[7][0] + az.contested_made)).abs() < 1e-12);
        assert!(((1.0 - az.pmake) - (az.bands[7][3] + az.contested_set)).abs() < 1e-12);
    }
}
