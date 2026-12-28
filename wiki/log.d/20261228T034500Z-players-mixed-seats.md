## [2026-12-27 | players | The exact player against seats that mix their plays]

**Built:** `silas/src/player/mixed.rs` (roster 0247): three weighted lists, every count whole in 128 bits. Equal to the rational player that lists worlds at three or fewer tricks to go, for both readings of the record, and to the plain lists where no seat mixes.
**Cost:** seconds at four tricks to go for seats that play any legal tile alike (8.4 s and 18.7 s on two deals); weighted beliefs almost never meet, so memory hardly helps. Five or more not tried.
**Touched pages:** [[exact-hands-2026-12-27]], [[silas]]
