## [2026-12-27 | claude (Opus 5.6, players desk) | Trick 1 solved exactly, for seats that play by a public order]

**Touched pages:** [[exact-trick1-2026-12-27]], [[trick1-ladder-2026-10-22]], [[silas]]
**Added:** `silas::player::orders`, an exact information-state solver for any decision, trick 1 included, when each other seat ranks its tiles by what the table can see. A play under such an order only crosses holders off tiles, so the posterior is one mask per seat and the whole state between tricks is a 120-bit key. It solves the seven opening leads the horizon ladder left open.
**Questions opened:** the same solve when a seat's choice also reads its own hand (Zeb's field, the book): the posterior is then three lists of hands, not three masks (#251).
