// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! The field net as a seat of Silas's exact player (the `silas` feature): what
//! [`FieldNet::decide`] plays, asked for a whole list of hands at one table ([`NetReader`]); or
//! the same net wavering between the tiles it scores almost alike ([`NetMixer`]).

use silas::player::hands::{Public, Reader};
use silas::player::mixed::{Mixer, EVEN};
use silas::Contract;

use crate::field::{FieldAt, FieldNet};
use crate::planner::Rec;
use crate::rules::Rules;

/// The net in every other seat, under one contract.
pub struct NetReader {
    net: FieldAt,
}

impl NetReader {
    /// None when the net does not play the declaration `decl`, or is too big for [`FieldAt`].
    pub fn new(net: FieldNet, decl: u8, contract: &Contract) -> Option<NetReader> {
        let bidders = contract.declarer().team().index();
        Some(NetReader { net: FieldAt::new(net, Rules::new(decl)?, contract.threshold() as i32, bidders)? })
    }
}

impl Reader for NetReader {
    /// The net sees the tiles gone, the open trick, the suits shown out and the points, never
    /// the order they came in.
    fn reads_record(&self) -> bool {
        false
    }

    fn act(&self, table: &Public, _: &[(u8, u8)], hands: &[u32], tiles: &mut Vec<u8>) -> silas::Result<()> {
        self.net.decide_each(table.actor() as u8, hands, &rec(table), tiles);
        Ok(())
    }
}

/// The table as the planner's record.
fn rec(table: &Public) -> Rec {
    let [a, b, c, _] = table.trick;
    Rec {
        played: table.played,
        leader: table.leader,
        n: table.n,
        trick: [a, b, c],
        banked: table.banked,
        forbid: table.lacks,
    }
}

/// The net in every other seat, under one contract, each seat playing any of the tiles the net allows
/// ([`FieldNet::allowed`]) as readily as another.
pub struct NetMixer {
    net: FieldAt,
    margin: i64,
}

impl NetMixer {
    /// The net's near ties are the tiles scoring within `margin` of its best. None as for [`NetReader::new`].
    pub fn new(net: FieldNet, decl: u8, contract: &Contract, margin: i64) -> Option<NetMixer> {
        Some(NetMixer { net: NetReader::new(net, decl, contract)?.net, margin })
    }
}

impl Mixer for NetMixer {
    fn reads_record(&self) -> bool {
        false
    }

    fn reads_table(&self) -> bool {
        true
    }

    fn parts(&self, held: usize) -> u64 {
        EVEN[held]
    }

    fn act(&self, table: &Public, _: &[(u8, u8)], hands: &[u32]) -> silas::Result<Vec<Vec<(u8, u64)>>> {
        let mut sets = Vec::with_capacity(hands.len());
        self.net.allowed_each(table.actor() as u8, hands, &rec(table), self.margin, &mut sets);
        let share = |(set, hand): (u32, &u32)| {
            let each = self.parts(hand.count_ones() as usize) / u64::from(set.count_ones());
            (0..28).filter(|t| set >> t & 1 == 1).map(|t| (t, each)).collect()
        };
        Ok(sets.into_iter().zip(hands).map(share).collect())
    }
}
