// SPDX-FileCopyrightText: Jason Yandell
// SPDX-License-Identifier: MIT

//! The field net as a seat of Silas's exact player (the `silas` feature): what
//! [`FieldNet::decide`] plays, asked for a whole list of hands at one table.

use silas::player::hands::{Public, Reader};
use silas::{Contract, Seat};

use crate::field::FieldNet;
use crate::planner::Rec;
use crate::rules::Rules;

/// The net in every other seat, under one contract.
pub struct NetReader {
    net: FieldNet,
    rules: Rules,
    bid: i32,
    bidders: usize,
}

impl NetReader {
    /// None when the net does not play the declaration `decl`.
    pub fn new(net: FieldNet, decl: u8, contract: &Contract) -> Option<NetReader> {
        let rules = Rules::new(decl).filter(|_| net.plays(decl))?;
        let bidders = contract.declarer().team().index();
        Some(NetReader { net, rules, bid: contract.threshold() as i32, bidders })
    }
}

impl Reader for NetReader {
    /// The net sees the tiles gone, the open trick, the suits shown out and the points, never
    /// the order they came in.
    fn reads_record(&self) -> bool {
        false
    }

    fn act(&self, table: &Public, _: &[(u8, u8)], hands: &[u32], tiles: &mut Vec<u8>) -> silas::Result<()> {
        let [a, b, c, _] = table.trick;
        let rec = Rec {
            played: table.played,
            leader: table.leader,
            n: table.n,
            trick: [a, b, c],
            banked: table.banked,
            forbid: table.lacks,
        };
        debug_assert!(table.actor() < Seat::COUNT);
        self.net.decide_each(&self.rules, table.actor() as u8, hands, &rec, self.bid, self.bidders, tiles);
        Ok(())
    }
}
