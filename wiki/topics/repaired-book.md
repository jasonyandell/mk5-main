---
title: The repaired book — each rule, when it speaks, why, and a deal where it fails
kind: topic
first_seen: 2026-12-27
last_updated: 2026-12-27
status: active
---

Roberson's *Winning 42* ([[w42]]) as eighteen rules a program can play, on one page: what each rule says,
when it speaks, the book's reason, how our player Zeb ([[scenario-player]]) prices it, and one deal you can check by hand where another tile
wins. The book is the authority here and our measurements are the suspect ([[book-authority]]).

**An exception is not a case against a rule.** The mover cannot see the other hands. At every
position below except the two first leads, the rule's tile wins in more of the deals he cannot rule out than the
tile set beside it, and the deal shown is one of the rarer ones where it is the other way round. What an exception teaches is the
condition: which hidden tile decides it. One deal taught us something else, that our own encoding
had missed a line of the book ([below](#what-the-deals-taught-us)).

The rules are in our words, with the book's page numbers. None of its text is here.

## The rules

"Setters" are the two players against the bid. An *off* is a tile that can lose; a *walker* cannot.

| rule | says | when it speaks | why | pages |
|---|---|---|---|---|
| `first-lead` | lead trumps, the top ones if you hold them; with two trumps and two offs, a harmless off first; with the top but not the second, a low trump that is not count | the bidder's first lead | draw trumps while you hold the lead; the trick you may lose should not carry count | 9-10, 23-24, 91-94, 183-184 |
| `bidders-plan` | draw the trumps out; one more for the partner's count; then the offs, or the double ahead of the off; then the rest | the bidder leading later, not in a crisis | the partner gives count only on a trick he knows is safe; an off goes while a trump can win the lead back | 23-29, 75-81, 91-95 |
| `crisis` | stop drawing; lead doubles that are count or call for it, from the suit with the most tiles out | a setter has trump the bidder cannot draw, or the bidder is out of trumps | collect count while the trump holder must still follow | 50, 92-96, 106-108 |
| `dead-double` | throw a double no tile outside your hand can lead to | you cannot follow or win; or the bidder, about to lose the lead, cashes it | it wins only a trick you lead yourself | 65, 95 |
| `defend-the-84` | throw what can win nothing, then what protects a pair or a lone winner, then a pair; keep a live double, or the top tile once its double is gone, longest; of two doubles or two pairs, keep the one with more tiles out to catch | a setter discarding against a bid of every trick, or at no trump | only the tile that takes the last trick matters | 69-73, 82 |
| `donate-when-safe` | give count, the biggest first; none on a trick that can be lost | your partner is winning and nothing can change it | count is worth giving only where your side keeps it | 25, 37-38 |
| `follow-low` | play the lowest | following trump, or the bidder's lead as his partner, with no win and no count to weigh | higher tiles can still beat something | the played hands, from 98 |
| `follow-with-the-off` | play the off no double of yours covers; one that is count only on your partner's trick | the bidder following a suit he cannot win | lose it the first time the suit is led, while the others still hold tiles of it; do not feed the setters | 11, 24, 32, 37, 102-103, 111 |
| `helper-stretch` | win with the lowest tile sure to win; win the trick that would set you | the bidder's side, on a trick a setter is taking | keep the double for a lead of your own | 37, 40, 77 |
| `low-from-a-pair` | play the lower of two | a setter following with exactly two of the suit | the higher one catches the off when the suit comes back | 49, 70 |
| `partner-leads` | a double or the top of a suit; else what calls for no count, then a five, then a ten; never trump | the bidder's partner leading | the bidder can throw an off on a sure winner; if you cannot help, do not hurt | 5, 37-40 |
| `partner-plays-the-top-trump` | play it | the partner following the bidder's trump lead with the highest trump out, when it wins the trick | take the lead and run his own doubles | 25, 102-103 |
| `pounce` | put count on now, a ten before a five, or win with the double; no count on a trick already lost | a setter, on a lead his partner may still beat | the bidder's off comes once: play the count or lose it | 43-46, 55 |
| `protect-the-count` | follow without count | a setter following a bidder's lead that nothing beats | save the count for the off | 49, 54 |
| `setter-leads` | what brings in enough count to set; else a double that calls for count, else a tile that does | a setter leading | count wins sets, and a count-calling lead makes the bidder spend a trump | 40, 46-49, 95 |
| `shed-for-a-void` | throw your only tile of a suit; never count, a winner or a count tile's guard | a setter who cannot follow a trump or a double, with one trump or none | be void when the off comes | 43-49 |
| `take-the-trick` | take it, as cheaply as you can | you play last, or are void and can trump | win any trick you can | 37, 43 |
| `trump-set` | the setter with the trumps ruffs the big doubles; his partner feeds him count | the bidder led trump and only one setter followed | the bidder has lost control | 49-52, 54 |

## Where Zeb's plan stands on each

Zeb's best tiles against each rule's set, over every position of the 4.3 million where the rule spoke and the bid was
still open (a bid of 30, [[book-study-2026-10-12]]). *Chance-corrected* is 0 for a player picking legal tiles at random and 1 for
one always inside the rule's set. *For, indifferent, against*: Zeb's best tiles all inside the
set, on both sides of it (a tie, which is not agreement), or all outside. The price is the change in Zeb's own estimate of making or setting the
bid when it must play the rule's best tile. They were taken on 2026-12-27 with the encodings as they now stand (`scenario/book_prices.py`,
[below](#how-the-prices-were-taken)), in an arena where no seat models another across hands ([[book-assumptions]] A1).

| rule | positions | chance-corrected | for / indifferent / against, % | price |
|---|---|---|---|---|
| `protect-the-count` | 75,865 | +0.57 [+0.57, +0.58] | 76 / 8 / 16 | −0.009 [−0.009, −0.009]† |
| `helper-stretch` | 5,282 | +0.48 [+0.46, +0.50] | 63 / 20 / 18 | −0.019 [−0.021, −0.017] |
| `partner-leads` | 241,408 | +0.48 [+0.47, +0.48] | 65 / 11 / 25 | −0.016 [−0.016, −0.015] |
| `follow-with-the-off` | 63,288 | +0.41 [+0.40, +0.42] | 70 / 21 / 9 | −0.003 [−0.003, −0.003]† |
| `take-the-trick` | 421,130 | +0.40 [+0.39, +0.40] | 45 / 29 / 26 | −0.025 [−0.025, −0.025] |
| `crisis` | 31,813 | +0.38 [+0.37, +0.39] | 49 / 11 / 40 | −0.025 [−0.026, −0.024] |
| `bidders-plan` | 187,080 | +0.38 [+0.38, +0.38] | 45 / 30 / 25 | −0.014 [−0.014, −0.014]† |
| `partner-plays-the-top-trump` | 34,611 | +0.35 [+0.34, +0.35] | 59 / 8 / 33 | −0.016 [−0.016, −0.016] |
| `pounce` | 321,282 | +0.33 [+0.33, +0.33] | 59 / 15 / 26 | −0.016 [−0.016, −0.016] |
| `donate-when-safe` | 213,493 | +0.27 [+0.27, +0.27] | 53 / 19 / 28 | −0.022 [−0.022, −0.021] |
| `first-lead` | 243,897 | +0.21 [+0.21, +0.21] | 43 / 2 / 55 | −0.023 [−0.023, −0.023] |
| `setter-leads` | 290,098 | +0.17 [+0.17, +0.18] | 46 / 19 / 36 | −0.028 [−0.029, −0.028] |
| `follow-low` | 151,096 | +0.14 [+0.14, +0.15] | 47 / 18 / 36 | −0.007 [−0.007, −0.007]† |
| `trump-set` | 6,754 | +0.11 [+0.10, +0.13] | 21 / 54 / 25 | −0.031 [−0.033, −0.029] |
| `shed-for-a-void` | 473,186 | +0.11 [+0.11, +0.11] | 33 / 27 / 40 | −0.035 [−0.035, −0.034] |
| `dead-double` | 369,387 | +0.10 [+0.10, +0.10] | 23 / 26 / 51 | −0.020 [−0.020, −0.020] |
| `low-from-a-pair` | 170,315 | +0.09 [+0.09, +0.10] | 45 / 19 / 36 | −0.009 [−0.010, −0.009]† |
| `defend-the-84` | none | | | the pour has no bid of marks |

† Below the noise floor the study set for a price.

### What the repairs moved

The table before this one was taken on 2026-10-13, before the repairs of #146, #153, #245 and the later ones. Twelve rules moved. Five did not
(`partner-leads`, `take-the-trick`, `pounce`, `follow-low`, `shed-for-a-void`): they allow the same tiles at every position.

| rule | positions, October → now | chance-corrected | price | what changed |
|---|---|---|---|---|
| `partner-plays-the-top-trump` | 49,393 → 34,611 | +0.11 → +0.35 | −0.040 → −0.016 | silent where the trump cannot win the trick; those plays cost 0.096 each |
| `low-from-a-pair` | 209,369 → 170,315 | +0.00 → +0.09 | −0.020 → −0.009† | silent where the higher tile takes the trick; those cost 0.066 |
| `protect-the-count` | 95,394 → 75,865 | +0.45 → +0.57 | −0.012 → −0.009† | silent where the setter can beat the lead himself |
| `dead-double` | 403,530 → 369,387 | +0.08 → +0.10 | −0.024 → −0.020 | not cashed while the bidder can still draw; those cost 0.068 |
| `bidders-plan` | 139,137 → 187,080 | +0.33 → +0.38 | −0.016 → −0.014† | speaks at 47,943 more leads, at −0.008 |
| `first-lead` | 243,897, the same | +0.18 → +0.21 | −0.024 → −0.023 | other tiles on 32,986 hands: −0.015 → −0.006 there |
| `donate-when-safe` | 213,454 → 213,493 | +0.25 → +0.27 | −0.022, the same | other tiles at 4,444: −0.061 → −0.037 there |
| `crisis` | 206,401 → 31,813 | +0.29 → +0.38 | −0.021 → −0.025 | waits until the partner has shown out of trump; what is left is the dear part, and cost the same in October |
| `setter-leads` | 286,093 → 290,098 | +0.18 → +0.17 | −0.028, the same | the order of the low count-calling leads |
| `helper-stretch` | 4,869 → 5,282 | +0.48, the same | −0.017 → −0.019 | 413 new plays, the bidder winning the trick that would set him, at −0.047 |
| `follow-with-the-off` | 71,292 → 63,288 | +0.21 → +0.41 | −0.006 → −0.003† | an off is spared where the top tile left stands for its double; count stays off the setters' trick; a clause of ours came and went (below) |
| `trump-set` | 5,718 → 6,754 | +0.06 → +0.11 | −0.030 → −0.031 | a setter's lone trump ruffs too ([[lone-trump-set-2026-12-27]]) |

All twelve moved toward Zeb, or away by 0.01 or less. That is not why they were made, and does not show that they are right: each was made because the
encoding had left its own statement of the book.

**A clause of ours was taken out of `follow-with-the-off`.** From 2026-10-14 (#146) the rule refused an off that nothing left could beat in the suit led. With
the 0-0 on the table and the 5-0 and 2-0 in hand it kept the 5-0, though the 0-0 already beat it. No page states that refusal. Page 24
says to play the off the first time its suit is led. Page 11 says to weigh both suits of an off, and page 79 calls a tile safe when it is high in both: high in
one is not enough, and the 5-0 led later is a five that can lose. The book's two hands of the case (Hand 16, p. 32; Hand 30, pp. 102-103) play the 1-0, which the rule allows
with or without the clause, so they do not decide it.

The 43 plays the clause was made for hold a different fault. In 35 the bidder puts count on a trick a setter is taking. The
clause stopped 17 of those by accident, left 18, and refused 8 plain offs. Without it the rule speaks at 21,708 more positions and allows other tiles at
16,564, and goes from +0.11 to +0.20; no other rule moved. (Part of that is arithmetic: at the 16,564 it now allows nearly every legal tile.)

**Count stays off the setters' trick (roster 0237).** Those 35 plays are answered now. No page says which off the bidder plays when one of them is count, but
p. 111 (Hand 33) shows his partner in the same spot: he keeps a five from a trick the setters will take and plays the plain tile. We carry that to the bidder. While a
setter is taking the trick he plays a plain bare off; if the count is his only bare off the rule is silent, because no page weighs a five lost (pp. 30, 32) against an
off his double protects (p. 11). On his partner's trick any off still goes, as before. Against the walk before:
- *Silent now, 3,652 positions.* Playing the count there cost 0.061.
- *Only the plain off now, 15,203 positions.* The rule had allowed nearly every legal tile there, the count among them. Playing the plain one costs 0.005; Zeb's best tiles all lie outside the rule in 13%.

**Open: the partner's trick that a setter may still beat.** The pages pull two ways. P. 37 has the partner lead his doubles so that the bidder can safely throw an off on them;
the same page and the next have the *helper* give count only where the trick is sure. A first version carried the second to the bidder too. Zeb priced it at −0.044 at the
4,835 positions where it left only a plain off. We kept to the question asked, the setters' trick, and left the partner's as it was. That choice was made after seeing the
price, so it is not a blind test, and the book does not settle it.

What is left is the count itself. Where the rule was silent and now allows nothing but count, 3,203 positions with the bid open, Zeb prices it at −0.058. Where it was
silent and now has a plain off to play, 13,071 positions, −0.005. The book does not say on p. 24 whether such an off goes, and that is the next thing to settle.

Agreeing on a tile is not agreeing on a reason. The reason report ([[scenario-player]]) looked at 44 positions where Zeb's
price went against five of the older, cruder encodings, and found a nameable reason in 32. Two became repairs, both of the first lead.

## The exceptions

Each deal is a late position with every hand open. A line gives the rest of the play, trick by trick, with
every seat then playing its best open-handed tile; the number after it is the bidder's side's final points. You can check a deal
by trying the other plays. The counts weigh every deal that fits the plays equally; a real player reads the auction and the plays and would not.

### first-lead

These two are opening leads, both at a bid of 30, and the full hands are in [[book-study-2026-10-12]] § The repaired book.

- *Four trumps with the top but not the second or third: lead low.* Sixes trump, the bidder holding 6-6 6-2 6-1 6-0. With the
  6-5 and 6-3 alone in the setters' hands and the 6-4 in the partner's, the 6-6 drops all three and makes, and the 6-0 is set. The low lead can win where the partner holds the
  6-5, or a setter holds it with another trump. Before the lead that is 194 chances in 285, the same for every such hand, so the bidder cannot use it.
- *One off and four trumps: the off may go first.* Deuces trump, the off the 5-1. It fails when the partner must follow with a five. It wins
  when the partner has no five and can trump it. That is never more likely than not, and the bidder leads trump, as the book's own
  three hands of the shape do. `repaired/one-off-lead-trump.silas` plays it so.

### bidders-plan

Sixes trump, 30 bid, points 8 to 11. The bidder leads.

- *Hands:* bidder 2-1 2-2 6-3; left setter 1-0 2-0 3-2; partner 4-3 5-2 5-3; right setter 1-1 5-0 5-5.
- *The rule's 2-2:* 2-2 2-0 5-2 5-0, 6-3 1-0 5-3 1-1, 2-1 3-2 4-3 5-5 (15, set).
- *The 2-1 instead:* 2-1 3-2 5-2 5-5, 5-3 5-0 6-3 2-0, 2-2 1-0 4-3 1-1 (31, made).
- *Why:* The double pulls the partner's 5-2, the one tile that could catch the 3-2 for the bidder's side. The bare 2-1 is covered by the 3-2, the partner's 5-2 covers that, and the setters' 5-5 falls on the trick: 16 points.
- *How often:* of the 400 deals the bidder cannot tell apart, only the 2-2 wins in 162 and only the 2-1 in 12. In all 12 the partner holds the 5-2, and in none of the 162.

### crisis

Deuces trump, 30 bid, points 12 to 7. The bidder leads.

- *Hands:* bidder 1-1 2-0 3-2; left setter 1-0 4-4 5-4; partner 3-1 4-1 6-4; right setter 4-2 6-5 6-6.
- *The rule's 1-1:* 1-1 1-0 4-1 4-2, 6-6 3-2 5-4 6-4, 2-0 4-4 3-1 6-5 (29, set).
- *The 2-0 instead:* 2-0 5-4 3-1 4-2, 6-6 3-2 4-4 6-4, 1-1 1-0 4-1 6-5 (34, made).
- *Why:* The setter with the last trump has no ace, so he ruffs the 1-1 at once, and that trick sets the bid. Losing the 2-0 to his 4-2 costs one point and spends his trump; the 1-1 then stands.
- *How often:* of the 270 deals the bidder cannot tell apart, only the 1-1 wins in 18 and only the 2-0 in 6. In all 6 the right setter is out of aces, and in none of the 18.

### dead-double

Fours trump, 30 bid, points 17 to 12. The bidder led, and the trick so far is 6-4 0-0; the partner plays.

- *Hands:* bidder 3-0 3-1; left setter 6-0 6-5; partner 1-0 2-2 5-3; right setter 1-1 5-1 5-4.
- *The rule's 2-2:* 2-2 5-4, 3-1 6-5 5-3 5-1, 1-0 1-1 3-0 6-0 (29, set).
- *The 5-3 instead:* 5-3 5-4, 3-1 6-5 2-2 5-1, 3-0 6-0 1-0 1-1 (30, made).
- *Why:* The 2-2 is dead, and the live 5-3 is worse to keep: it overtakes the bidder's own 3-1, and the partner's 1-0 cannot hold the lead. With the 5-3 thrown under the trump, the bidder's treys run.
- *How often:* of the 48 deals the partner cannot tell apart, only the 2-2 wins in 12 and only the 5-3 in 6. In all 6 the bidder holds the 3-1, and in none of the 12.

### defend-the-84

Deuces trump, 84 bid, points 14 to 0. The partner led, and the trick so far is 5-5 4-4 2-0; the left setter plays.

- *Hands:* bidder 3-1 6-3; left setter 3-3 4-3 6-4; partner 2-1 4-1; right setter 1-1 3-0.
- *The rule's 4-3:* 4-3, 6-3 6-4 2-1 3-0, 4-1 1-1 3-1 3-3 (42, made).
- *The 3-3 instead:* 3-3, 6-3 6-4 2-1 3-0, 4-1 1-1 3-1 4-3 (36, set).
- *Why:* The 4-4 is on this trick, so the 6-4 is now the top four and the 4-3 looks spare. But the 6-4 is also a six: the bidder's 6-3 pulls it, the partner trumps that trick and leads the 4-1, and only the 4-3 would take it.
- *How often:* of the 42 deals the left setter cannot tell apart, only the 4-3 wins in 2 and only the 3-3 in 1. In that one the partner is out of treys, and in none of the 2.

### donate-when-safe

Treys trump, 30 bid, points 3 to 6. The right setter led, and the trick so far is 5-0 5-5 5-1; the partner plays.

- *Hands:* bidder 0-0 4-2; left setter 2-1 5-2; partner 4-1 6-0 6-4; right setter 3-0 5-4.
- *The rule's 6-4:* 6-4, 4-2 5-2 4-1 5-4, 3-0 0-0 2-1 6-0 (29, set).
- *The 4-1 instead:* 4-1, 4-2 5-2 6-4 5-4, 6-0 3-0 0-0 2-1 (35, made).
- *Why:* The ten is safe on this trick, and it is also the partner's only tile that beats the 5-4 when the bidder leads his 4-2. Given now, it leaves the side one point short; kept, it wins the next trick with 11 on it.
- *How often:* of the 42 deals the partner cannot tell apart, only the 6-4 wins in 5 and only the 4-1 in 2. In both the right setter is out of deuces, and in none of the 5.

### follow-low

Aces trump, 30 bid, points 18 to 11. The right setter led, and the trick so far is 3-2 1-0 3-0; the partner plays.

- *Hands:* bidder 4-0 4-2; left setter 4-4 5-0; partner 3-3 5-3 6-3; right setter 2-0 6-0.
- *The rule's 5-3:* 5-3, 4-2 4-4 6-3 6-0, 5-0 3-3 2-0 4-0 (24, set).
- *The 6-3 instead:* 6-3, 4-2 4-4 3-3 6-0, 5-0 5-3 2-0 4-0 (30, made).
- *Why:* The lowest trey is not idle: the 5-3 is the partner's guard over the 5-0. Kept, it takes the 5-0 when the setters lead it, for the six points the bid needs.
- *How often:* of the 60 deals the partner cannot tell apart, only the 5-3 wins in 13 and only the 6-3 in 2. In both the right setter holds the 6-0, and in 1 of the 13.

### follow-with-the-off

Treys trump, 30 bid, points 8 to 1. The right setter led, and the trick so far is 5-4; the bidder plays.

- *Hands:* bidder 3-3 5-0 5-2; left setter 0-0 4-0 6-4; partner 4-1 6-1 6-5; right setter 5-5 6-6.
- *The rule's 5-2:* 5-2 4-0 6-5, 6-1 6-6 5-0 6-4, 5-5 3-3 0-0 4-1 (25, set).
- *The 5-0 instead:* 5-0 4-0 6-5, 6-1 6-6 5-2 6-4, 5-5 3-3 0-0 4-1 (30, made).
- *Why:* The rule keeps the five off the right setter's 5-4, but the partner holds the 6-5 and takes the trick. The 5-0 was safe there. Kept, it falls with the 6-4 on the right setter's 6-6, sixteen points where twelve more set the bid.
- *How often:* of the 560 deals the bidder cannot tell apart, only the 5-2 wins in 82 and only the 5-0 in 15. In all 15 the right setter holds the 5-5, and in none of the 82.

### helper-stretch

Treys trump, 30 bid, points 17 to 12. The right setter led, and the trick so far is 4-1; the bidder plays.

- *Hands:* bidder 4-2 4-3 4-4; left setter 1-0 1-1 2-2; partner 5-0 6-0 6-1; right setter 5-4 6-5.
- *The rule's 4-4:* 4-4 2-2 6-1, 4-3 1-1 5-0 6-5, 4-2 1-0 6-0 5-4 (29, set).
- *The 4-2 instead:* 4-2 2-2 6-1, 4-4 1-1 6-0 5-4, 4-3 1-0 5-0 6-5 (30, made).
- *Why:* The right setter has led the 4-1 from the 5-4 and has already played, so the 4-2 wins as surely as the 4-4. The 4-4 is then there to pull the 5-4. Spent now, it leaves the 4-2 to lose to that tile, and one lost trick sets the bid.
- *How often:* of the 100 deals the bidder cannot tell apart, only the 4-4 wins in 60 and only the 4-2 in 16. In all 16 the right setter holds the 5-4, and in none of the 60.

### low-from-a-pair

Fours trump, 30 bid, points 18 to 12. The right setter led, and the trick so far is 6-6 4-0; the left setter plays.

- *Hands:* bidder 2-0; left setter 6-2 6-5; partner 3-0 3-2; right setter 5-0.
- *The rule's 6-2:* 6-2 3-2, 2-0 6-5 3-0 5-0 (30, made).
- *The 6-5 instead:* 6-5 3-2, 2-0 6-2 3-0 5-0 (24, set).
- *Why:* The lower six is also a deuce, and the bidder's last tile is the 2-0. The 6-2, kept, would have taken it; the 6-5 cannot.
- *How often:* of the 6 deals the left setter cannot tell apart, only the 6-2 wins in 3 and only the 6-5 in 1. In that one the right setter holds the 5-0, and in none of the 3.

### partner-leads

Deuces trump, 35 bid, points 24 to 1. The partner leads.

- *Hands:* bidder 2-0 5-5; left setter 5-0 5-2; partner 3-3 5-1; right setter 1-0 5-4.
- *The rule's 3-3:* 3-3 5-4 5-5 5-2, 5-0 5-1 1-0 2-0 (30, set).
- *The 5-1 instead:* 5-1 5-4 5-5 5-0, 2-0 5-2 3-3 1-0 (40, made).
- *Why:* The left setter has no trey and a trump over the bidder's: he ruffs the 3-3. He does hold the 5-0, so on the 5-1 he must follow, and the bidder's 5-5 takes 16.
- *How often:* of the 18 deals the partner cannot tell apart, only the 3-3 wins in 3 and only the 5-1 in 2. In both the left setter holds the 5-0, and in none of the 3.

### partner-plays-the-top-trump

Fives trump, 30 bid, points 12 to 12. The bidder led, and the trick so far is 5-3 5-1; the partner plays.

- *Hands:* bidder 5-0 6-6; left setter 4-4 6-5; partner 4-3 5-2 5-5; right setter 0-0 1-1 6-2.
- *The rule's 5-5:* 5-5 6-2, 4-3 1-1 5-0 4-4, 6-6 6-5 5-2 0-0 (29, set).
- *The 5-2 instead:* 5-2 6-2, 6-6 6-5 5-5 1-1, 4-3 0-0 5-0 4-4 (30, made).
- *Why:* The bidder's 5-3 is already winning. The left setter still has the 6-5, a trump; the 5-5 kept behind him overtrumps it when he ruffs the 6-6. Played now, it leaves nothing over the 6-5, and one lost trick sets the bid.
- *How often:* of the 50 deals the partner cannot tell apart, only the 5-5 wins in 9 and only the 5-2 in 3. In all 3 the right setter is out of trump, and in none of the 9.

### pounce

Blanks trump, 30 bid, points 19 to 11. The bidder led, and the trick so far is 6-1; the left setter plays.

- *Hands:* bidder 1-1; left setter 6-4 6-6; partner 4-4 6-5; right setter 4-0 6-3.
- *The rule's 6-4:* 6-4 6-5 6-3, 4-4 4-0 1-1 6-6 (30, made).
- *The 6-6 instead:* 6-6 6-5 6-3, 6-4 4-4 4-0 1-1 (19, set).
- *Why:* The partner's 6-5 is still to come, over the right setter's 6-3. The ten goes to the bidder's side and makes the bid. The 6-6 wins the trick, and the 6-4 is then led for the set.
- *How often:* of the 15 deals the left setter cannot tell apart, only the 6-4 wins in 3 and only the 6-6 in 1. In that one the right setter is out of fives, and in none of the 3.

### protect-the-count

Aces trump, 30 bid, points 20 to 0. The bidder led, and the trick so far is 2-2; the left setter plays.

- *Hands:* bidder 4-0; left setter 3-2 4-2; partner 5-0 5-2; right setter 0-0 5-5.
- *The rule's 4-2:* 4-2 5-2 5-5, 4-0 3-2 5-0 0-0 (42, made).
- *The 3-2 instead:* 3-2 5-2 0-0, 4-0 4-2 5-0 5-5 (26, set).
- *Why:* The bidder's last tile is the 4-0, and the 4-2 is what takes it. Giving up the five on the 2-2 leaves the bid four short, and the last trick is the setters'.
- *How often:* of the 30 deals the left setter cannot tell apart, only the 4-2 wins in 3 and only the 3-2 in 2. In both the partner holds the 5-2, and in none of the 3.

### setter-leads

Treys trump, 30 bid, points 18 to 12. The left setter leads.

- *Hands:* bidder 5-2 6-3; left setter 2-1 6-6; partner 5-5 6-0; right setter 2-2 5-1.
- *The rule's 6-6:* 6-6 6-0 5-1 6-3, 5-2 2-1 5-5 2-2 (30, made).
- *The 2-1 instead:* 2-1 6-0 2-2 5-2, 5-1 6-3 6-6 5-5 (29, set).
- *Why:* A double is no safer than a ruff allows: the bidder has no six and one trump. He does hold a deuce, so on the 2-1 he must follow with the 5-2, and the right setter's 2-2 takes the point that sets.
- *How often:* of the 18 deals the left setter cannot tell apart, only the 6-6 wins in 5 and only the 2-1 in 1. In that one the right setter holds the 2-2, and in none of the 5.

### shed-for-a-void

Deuces trump, 30 bid, points 24 to 11. The bidder led, and the trick so far is 4-2; the left setter plays.

- *Hands:* bidder 3-0; left setter 3-1 4-4; partner 0-0 6-1; right setter 4-3 5-0.
- *The rule's 3-1:* 3-1 6-1 5-0, 3-0 4-4 0-0 4-3 (30, made).
- *The 4-4 instead:* 4-4 6-1 4-3, 3-0 3-1 0-0 5-0 (25, set).
- *Why:* The bidder's last tile is the 3-0. With the 3-1 thrown nobody can take it, so the right setter's 5-0 goes to the bidder on this trick or the next. With the 3-1 kept, he holds the 5-0 back for it.
- *How often:* of the 30 deals the left setter cannot tell apart, only the 3-1 wins in 3 and only the 4-4 in 1. In that one the right setter holds the 4-3, and in none of the 3.

### take-the-trick

Deuces trump, 35 bid, points 25 to 0. The partner led, and the trick so far is 4-1 4-3; the bidder plays.

- *Hands:* bidder 2-0 6-3; left setter 6-5 6-6; partner 4-0; right setter 6-4.
- *The rule's 2-0:* 2-0 6-6, 6-3 6-5 4-0 6-4 (31, set).
- *The 6-3 instead:* 6-3 6-6, 6-4 2-0 6-5 4-0 (36, made).
- *Why:* Trumping in takes six points and leaves the 6-3 to lose. The 6-3 thrown here costs the same six, which does not set the bid, and the 2-0 then trumps the right setter's 6-4 for eleven.
- *How often:* of the 3 deals the bidder cannot tell apart, only the 2-0 wins in 2 and only the 6-3 in 1. In that one the right setter holds the 6-4, and in none of the 2.

### trump-set

Sixes trump, 30 bid, points 18 to 6. The bidder led, and the trick so far is 4-4; the left setter plays.

- *Hands:* bidder 4-0 4-3; left setter 2-1 3-2 5-3; partner 1-1 3-0 5-5; right setter 5-2 5-4 6-2.
- *The rule's 3-2:* 3-2 5-5 5-4, 4-3 5-3 3-0 6-2, 5-2 4-0 2-1 1-1 (34, made).
- *The 5-3 instead:* 5-3 5-5 5-4, 4-3 3-2 3-0 6-2, 5-2 4-0 2-1 1-1 (29, set).
- *Why:* The trump holder also has the 5-4, so he must follow the 4-4 and cannot trump it. The five fed to him is the bidder's.
- *How often:* of the 120 deals the left setter cannot tell apart, only the 3-2 wins in 3 and only the 5-3 in 1. In that one the right setter holds the 6-2, and in none of the 3.

## What the deals taught us

- **The defence of the 84 dropped a winner; it is repaired (#271).** Our rule counted a tile as worthless unless it was a live double or
  half of a pair. A pair is needed only while the suit's double is still to come. Once that double has been played, one tile can take the off alone,
  and p. 69 asks for whichever tile could win the last trick, double or not. The rule now keeps such a tile, and the top tile left in the suit as long
  as a live double. That last rank is ours: the list on p. 72 does not name the case. With one of each, the rule is silent.
- **Several exceptions turn on a tile doing two jobs.** The partner's ten that is also the top four, the lower six that is also a
  deuce, the trey that guards against the 5-0. The rules look at the trick in hand; the exceptions are about the next one.
- **A double can hurt its own side.** Under `bidders-plan` it pulls the partner's winner, and under `helper-stretch` it goes on a trick the 4-2 would have won.
- `follow-with-the-off` first showed a silence: no page says whether the bidder's off that is itself count goes on the setters' trick. The rule now keeps it off
  (p. 111, the partner's play), and its exception is the other way round: his partner could have caught the five.

## How the deals were found

`silas/examples/book/exceptions.rs` plays random deals by these rules and keeps late decisions where the rule allows exactly one tile, that
tile wins in more of the mover's possible deals than a rival, and the rival wins in some. We then picked one a rule, by hand, for being short and clear. **They are chosen, not a sample**,
and say nothing about how often a rule fails. `partner-plays-the-top-trump` was searched after random legal play instead: following the rules, late positions never reached it.
Each rule was asked by itself, and `crisis` by its first form, not the reading form the book player now uses ([[crisis-read-reprice-2026-10-14]]).

The count of deals uses a solver that sees all four hands ([[strategy-fusion-fence]]). It sorts deals and never stands for a seat's value.
`silas/tests/book_exceptions.rs` rebuilds every position, asks the rule for its tile, recounts the deals, replays both lines and
compares this page with the data (`silas/examples/book/exceptions.json`).

## How the prices were taken

`scenario/book_prices.py` asks each rule for its tiles at all 4,343,426 planned positions of the 250,000-deal pour (`jasonyandell/texas-42-zeb-pour-250k`),
with `scenario_core` built from the same checkout; its header has the commands. The 30 parts took about 50 seconds of processor time each. The pour's planner is
`k0,n512`, utility `make`; intervals are 95%, 1,000 bootstrap draws over deals. `crisis` is priced in its first form, as in the exceptions.

As a control, `read` run on October's own per-position output gives October's table again (one interval end differs by a rounding), and the two walks hold the
same positions and the same values. The output, the rules as run and the position-by-position comparison are in `~/code/shared/a685db21200e9819820037bd/book-prices-2026-12-27.tar`, not yet on Hugging Face.
The same walk after the clause came out of `follow-with-the-off` gave the other seventeen rules the same tiles at every position; that walk is
`~/code/shared/ad058b3a21e0fb7d6e7bf673/book-prices-0218-2026-12-27.tar`, not yet on Hugging Face either.
The table is from a third walk, with count kept off the setters' trick and `trump-set` as it now stands; the other sixteen rules allow the same tiles as in the second at every position.
It is `~/code/shared/24dd5f1fce80c29efaea184a/book-prices-0237-2026-12-27.tar`, not on Hugging Face either.

## What our model leaves out

Every deal here takes the hidden hands as equally likely and the other seats as perfect. The book's table has neither: partners who read each
other's plays (A2), opponents who lose track (A3) and an auction that says something (A4). A rule that sends a message to a partner earns nothing on this page. See [[book-assumptions]].

## Links

[[book-authority]] · [[book-assumptions]] · [[book-study-2026-10-12]] · [[book-investigation-2026-10-14]] · [[silas]] · [[w42]] · [[strategy-fusion-fence]] · #121 · #123
