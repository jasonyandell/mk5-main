---
title: The lead at an overbidder's tens (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Summary

*Winning 42* reads a low four, five or six two ways when the bid is 35 or more. Think twice, for it may run into the bidder's doubles (p. 47). But against people
known to bid 35 with ten-count offs, go for the tens first, doubles or not (p. 48). Which page applies depends on knowing the bidder. So we built a
regular who learns it over the hands of a game and leads by it: `arena/tens.py`.

- **Our table cannot yet see p. 48.** The low tile that calls for a ten is worth no more against the overbidder than against the sound bidder:
  +0.004 [−0.008, +0.016] of a set (the registered test, a null). Against both it sets less often than Zeb's best other lead.
- **It does see p. 47's other advice: lead the double that calls for a ten.** On lead with one, a setter who plays it sets the bid 0.022 [+0.015, +0.029]
  more often than Zeb's own tile does. Not registered; it came out the same on the calibration deals, +0.021 [+0.014, +0.028]. It is gone
  against the deployed Zeb: [[book-double-for-a-ten-2026-12-28]].
- **The games were not played.** The registration had 4,000 game pairs an arm. Calibration showed that knowing the style is worth 18 marks in 200,000 deals, about 0.001
  a game, so they were dropped before the test deals were read.

## The table

| who | when he bids |
|---|---|
| sound | 35 when his hand is worth it, so none of his offs calls a ten (p. 46 expects this of a bidder who bids as the book teaches); else the least legal bid it is worth |
| loose | the same, and also 35 on four trumps with an off that calls a ten he lacks |
| the regulars | the least legal bid the hand is worth |

Random deals, kept when a styled bidder won at 35 to 42. Every seat plays Zeb's plan on 16 worlds, which does not read the auction. At each lead by a setter
with the contract open, if he held both a tile that calls for a ten and one that does not, the hand was played out with Zeb's best of each kind.

## Results

Test deals: 200,000, giving 73,755 contracts at 35 or more. The setters beat 0.540 of the loose bids and 0.516 of the sound ones. Differences are in the share of contracts set;
95% bootstrap over contracts.

| the ten-calling lead less the best other | against loose | against sound | loose − sound |
|---|---|---|---|
| **low tile (registered)** | −0.024 [−0.032, −0.017] | −0.028 [−0.038, −0.019] | **+0.004 [−0.008, +0.016]** |
| low tile, his side's first lead | −0.015 [−0.024, −0.007] | −0.024 [−0.036, −0.013] | +0.009 [−0.005, +0.024] |
| double | +0.079 [+0.065, +0.093] | +0.099 [+0.078, +0.119] | −0.020 [−0.044, +0.005] |

"Think twice" (p. 47) shows against both. "Go for the tens first" (p. 48) was predicted to be above zero against the loose bidder, and is below it.

**Not registered: did he overbid this hand?** About half of the loose bidder's 35s are worth 35. Split instead by the hand he really held, the low tile gains
0.011 [−0.003, +0.024] on the test deals and 0.016 [+0.003, +0.030] on the calibration deals when he had overbid. That is the book's direction, but not enough to
make it the better lead.

**Not registered: against Zeb's own tile.** Zeb leads the ten-calling double 0.57 of the time. Always leading it gains 0.022 over 7,281 leads. Always leading the low
tile loses 0.028. The cheap Zeb is not the deployed one. Tried the same day, registered, with more worlds ([[book-double-for-a-ten-2026-12-28]]): the gain is 0.004 on 160 worlds
and −0.002 [−0.007, +0.003] against the deployed Zeb, so most of it was the cheap Zeb thinking too little.

## Which assumptions this breaks

- **The partner does not read the lead (A2).** The book's setters lead a suit together. Ours plan alone.
- **The bidder is not careless (A3).** The book's man bids 36 on a hand worth 30 at most, and plays it. Ours overbids on four trumps and then plays as well as Zeb.
- **The comparison is hard on the book.** The other lead was Zeb's best of any kind, doubles too. Page 48 may mean first among low tiles.
- A lead that calls for a five counts as not calling for a ten. The one-point exception on p. 48 was not treated apart.

What would restore p. 48: a wilder overbidder, and setters who lead and follow by the book's rules.

## What stays

`TensPlay` can sit in any arena seat with a belief of `flat`, `learned`, `known` or `chance`. `arena.responding.Memory` now serves bidder and player alike, and a player who
remembers is given the same game key as a bidder.

Data: `~/code/shared/e6ce08231a47359015d834a8/book-lead-at-the-tens-2026-12-28.tar.gz`; Hugging Face waits on a login.
Registered at 3fdd14a2, amended at 487a3cb8 (`scenario/tens.py`).

## Links

[[book-double-for-a-ten-2026-12-28]] · [[book-authority]] · [[book-assumptions]] · [[book-responding-regular-2026-12-28]] · [[overbidders-2026-10-14]] · [[strategy-fusion-fence]]
