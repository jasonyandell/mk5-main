// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! Shaker Sevens. Each seat plays its distances in ascending order. The
//! bidder leads and keeps ties, so every other seat (even partner) must
//! have at most the bidder's count at every distance prefix.

use scenario_core::rules::pips;

const FACT: [u64; 8] = [1, 1, 2, 6, 24, 120, 720, 5040];
const DEALS: u64 = 399_072_960; // choose(21, 7) * choose(14, 7)

/// Probability of taking all seven tricks personally under a uniform deal.
pub fn sevens(hand: &[u8]) -> Result<f64, crate::Error> {
    crate::hand_mask(hand)?;
    let mut held = [0usize; 8];
    for &tile in hand {
        let (high, low) = pips(tile);
        held[(high + low).abs_diff(7) as usize] += 1;
    }

    // Only two counts are free: the prefix size determines the third.
    let mut ways = [[0u64; 8]; 8];
    ways[0][0] = 1;
    let mut limit = 0;
    let mut dealt = 0;
    for (size, own) in [3, 7, 5, 5, 3, 3, 1, 1].into_iter().zip(held) {
        limit += own;
        let n = size - own;
        let mut next = [[0; 8]; 8];
        for (a, row) in ways.iter().enumerate() {
            for (b, &count) in row.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let c = dealt - a - b;
                for i in 0..=n.min(limit - a) {
                    for j in 0..=(n - i).min(limit - b) {
                        let k = n - i - j;
                        if c + k <= limit {
                            // Distinct tiles, labeled seats. Each partial allocation
                            // extends to a full deal, so even partial sums fit u64.
                            let weight = FACT[n] / (FACT[i] * FACT[j] * FACT[k]);
                            next[a + i][b + j] += count * weight;
                        }
                    }
                }
            }
        }
        ways = next;
        dealt += n;
    }
    Ok(ways[7][7] as f64 / DEALS as f64)
}

#[test]
fn extremes() {
    assert_eq!(sevens(&[0, 1, 2, 3, 4, 5, 6]).unwrap(), 0.0);
    assert_eq!(sevens(&[13, 17, 22, 9, 12, 16, 21]).unwrap(), 1.0);
}
