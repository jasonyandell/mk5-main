// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: CC0-1.0

//! The rules of 42 as tables, one set per declaration — `scenario/rules.py`.
//!
//! The Python side tabulates `forge.oracle.tables`, the rules authority;
//! this module derives the same tables from the same definitions, so the
//! core needs nothing from Python to play. `scenario/tests/test_compiled.py`
//! holds the two equal, entry for entry, for every declaration.
//!
//! Tiles are the double-six set in triangular order: (high, low) with
//! high ≥ low has id high·(high+1)/2 + low, so 0-0 is 0 and 6-6 is 27.
//! A tile set is a bitmask, bit t for tile t.

/// Doubles are trump (declarations 0..=6 make that pip suit trump).
pub const DOUBLES_TRUMP: u8 = 7;
/// The doubles form their own suit with no trump power: nello's algebra.
pub const DOUBLES_SUIT: u8 = 8;
/// No trump: a tile leads its high pip.
pub const NO_TRUMP: u8 = 9;
/// No trump with the doubles low (the family game's "follow me, doubles
/// low"): no trump, except that a pip suit's double ranks below the rest of
/// its suit (forge's `NOTRUMP_DOUBLES_LOW`).
pub const NO_TRUMP_DOUBLES_LOW: u8 = 10;
/// Declarations are the ids 0..N_DECLS (forge's `N_RULE_DECLS`).
pub const N_DECLS: u8 = 11;

/// The led suit of a called-suit lead (pip suits are 0..=6).
const CALLED: u8 = 7;

/// The tile id of (high, low), high ≥ low.
pub const fn tile(high: u8, low: u8) -> u8 {
    high * (high + 1) / 2 + low
}

/// (high, low) of a tile id in 0..28.
pub const fn pips(t: u8) -> (u8, u8) {
    let mut high = 0;
    while tile(high + 1, 0) <= t {
        high += 1;
    }
    (high, t - tile(high, 0))
}

/// One declaration's rules as lookup tables.
pub struct Rules {
    /// The declaration these tables are for.
    pub decl: u8,
    /// The led suit when the tile leads: its high pip, or 7 for the called suit.
    pub led_suit: [u8; 28],
    /// The tiles that follow each led suit.
    pub follow_bits: [u32; 8],
    /// Trick rank under each led suit; the highest rank takes the trick.
    pub rank: [[u8; 28]; 8],
    /// Count points on the tile.
    pub count: [u8; 28],
}

impl Rules {
    /// The tables for declaration `decl`, or None outside 0..N_DECLS.
    pub fn new(decl: u8) -> Option<Rules> {
        if decl >= N_DECLS {
            return None;
        }
        let called = |t: u8| {
            let (high, low) = pips(t);
            match decl {
                DOUBLES_TRUMP | DOUBLES_SUIT => high == low,
                NO_TRUMP | NO_TRUMP_DOUBLES_LOW => false,
                pip => high == pip || low == pip,
            }
        };
        let follows = |t: u8, led: u8| {
            let (high, low) = pips(t);
            if led == CALLED {
                called(t)
            } else {
                (high == led || low == led) && !called(t)
            }
        };
        // Within a pip suit the double is highest (lowest when the doubles
        // are low), the others by pip sum; within the doubles (as a led suit,
        // or as trumps under doubles-trump) the high pip. Trumps outrank
        // followers, which outrank everything else.
        let in_pips = |t: u8| {
            let (high, low) = pips(t);
            if high != low {
                high + low
            } else if decl == NO_TRUMP_DOUBLES_LOW {
                0
            } else {
                14
            }
        };
        let rank = |t: u8, led: u8| {
            if decl <= DOUBLES_TRUMP && called(t) {
                32 + if decl == DOUBLES_TRUMP { pips(t).0 } else { in_pips(t) }
            } else if follows(t, led) {
                16 + if led == CALLED { pips(t).0 } else { in_pips(t) }
            } else {
                0
            }
        };
        let count = |t: u8| match pips(t) {
            (5, 5) | (6, 4) => 10,
            (5, 0) | (4, 1) | (3, 2) => 5,
            _ => 0,
        };
        Some(Rules {
            decl,
            led_suit: std::array::from_fn(|t| if called(t as u8) { CALLED } else { pips(t as u8).0 }),
            follow_bits: std::array::from_fn(|led| {
                (0..28u8).filter(|&t| follows(t, led as u8)).fold(0, |m, t| m | 1 << t)
            }),
            rank: std::array::from_fn(|led| std::array::from_fn(|t| rank(t as u8, led as u8))),
            count: std::array::from_fn(|t| count(t as u8)),
        })
    }

    /// The tiles that follow the suit the tile `lead` leads.
    #[inline]
    pub fn followers(&self, lead: u8) -> u32 {
        self.follow_bits[self.led_suit[lead as usize] as usize]
    }

    /// The follow-suit-legal subset of `hand` when the trick was led by
    /// `led`: all of it when leading (None) or when it holds none of the suit.
    #[inline]
    pub fn legal(&self, hand: u32, led: Option<u8>) -> u32 {
        match led {
            None => hand,
            Some(l) => {
                let f = hand & self.followers(l);
                if f != 0 {
                    f
                } else {
                    hand
                }
            }
        }
    }

    /// The position (0..4, play order) of the tile that takes the trick; the first of equals.
    #[inline]
    pub fn winner_offset(&self, trick: &[u8; 4]) -> u8 {
        let ranks = &self.rank[self.led_suit[trick[0] as usize] as usize];
        let mut best = 0u8;
        let mut best_rank = ranks[trick[0] as usize];
        for i in 1..4 {
            let r = ranks[trick[i] as usize];
            if r > best_rank {
                best = i as u8;
                best_rank = r;
            }
        }
        best
    }

    /// A trick is worth one point plus the count it holds.
    #[inline]
    pub fn trick_points(&self, trick: &[u8; 4]) -> u8 {
        1 + trick.iter().map(|&t| self.count[t as usize]).sum::<u8>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_ids_are_triangular() {
        assert_eq!((tile(0, 0), tile(1, 0), tile(1, 1), tile(6, 6)), (0, 1, 2, 27));
        for t in 0..28 {
            let (high, low) = pips(t);
            assert!(low <= high && high <= 6 && tile(high, low) == t);
        }
    }

    #[test]
    fn eleven_declarations_and_no_more() {
        assert!((0..N_DECLS).all(|d| Rules::new(d).is_some_and(|r| r.decl == d)));
        assert!(Rules::new(N_DECLS).is_none());
    }

    #[test]
    fn the_count_is_35_points_on_five_tiles() {
        let r = Rules::new(0).unwrap();
        assert_eq!(r.count.iter().map(|&c| c as u32).sum::<u32>(), 35);
        assert_eq!(r.count.iter().filter(|&&c| c > 0).count(), 5);
    }

    #[test]
    fn every_tile_follows_its_own_lead() {
        for d in 0..N_DECLS {
            let r = Rules::new(d).unwrap();
            for t in 0..28u8 {
                assert_eq!(r.followers(t) >> t & 1, 1, "decl {d} tile {t}");
            }
        }
    }

    #[test]
    fn a_trump_takes_a_led_double() {
        let trick = [tile(5, 5), tile(5, 1), tile(6, 0), tile(5, 2)];
        assert_eq!(Rules::new(6).unwrap().winner_offset(&trick), 2);
        assert_eq!(Rules::new(NO_TRUMP).unwrap().winner_offset(&trick), 0);
    }

    #[test]
    fn doubles_low_tricks() {
        let (nl, nt) = (Rules::new(NO_TRUMP_DOUBLES_LOW).unwrap(), Rules::new(NO_TRUMP).unwrap());
        // 6-6 leads the sixes, and 6-5 takes it; under no trump 6-6 holds.
        let trick = [tile(6, 6), tile(6, 5), tile(4, 4), tile(3, 0)];
        assert_eq!((nl.winner_offset(&trick), nt.winner_offset(&trick)), (1, 0));
        // 5-0 leads the fives and holds against 5-5 following, which takes it under no trump.
        let trick = [tile(5, 0), tile(5, 5), tile(2, 1), tile(6, 6)];
        assert_eq!((nl.winner_offset(&trick), nt.winner_offset(&trick)), (0, 1));
        // A double led alone in its suit holds: the sloughs cannot beat it.
        let trick = [tile(4, 4), tile(6, 5), tile(3, 3), tile(2, 0)];
        assert_eq!(nl.winner_offset(&trick), 0);
        assert_eq!(nl.trick_points(&[tile(5, 5), tile(5, 0), tile(6, 4), tile(0, 0)]), 26);
    }

    #[test]
    fn doubles_low_is_no_trump_with_each_double_under_its_suit() {
        let (nl, nt) = (Rules::new(NO_TRUMP_DOUBLES_LOW).unwrap(), Rules::new(NO_TRUMP).unwrap());
        // Leads, follows and the count are no trump's, so every legal set is.
        assert_eq!((nl.led_suit, nl.follow_bits, nl.count), (nt.led_suit, nt.follow_bits, nt.count));
        for lead in 0..28u8 {
            assert_eq!(nl.followers(lead), nt.followers(lead), "lead {lead}");
            let led = nl.led_suit[lead as usize] as usize;
            for t in 0..28u8 {
                let (rl, rt) = (nl.rank[led][t as usize], nt.rank[led][t as usize]);
                if nl.followers(lead) >> t & 1 == 0 {
                    // A tile off the led suit sloughs: it never takes the trick.
                    assert!(rl == 0 && rl < nl.rank[led][lead as usize], "lead {lead} slough {t}");
                } else if t == tile(led as u8, led as u8) {
                    // The suit's double is its lowest follower...
                    assert_eq!((rl, rt), (16, 30), "lead {lead} double {t}");
                    let others = nl.followers(lead) & !(1 << t);
                    assert!((0..28u8).filter(|&u| others >> u & 1 == 1).all(|u| nl.rank[led][u as usize] > rl));
                } else {
                    // ...and every other follower ranks as under no trump.
                    assert_eq!(rl, rt, "lead {lead} tile {t}");
                }
            }
        }
        // No tile leads the called suit, so nothing follows it or ranks under it.
        assert!(nl.led_suit.iter().all(|&s| s < CALLED));
        assert_eq!((nl.follow_bits[CALLED as usize], nl.rank[CALLED as usize]), (0, [0; 28]));
    }
}
