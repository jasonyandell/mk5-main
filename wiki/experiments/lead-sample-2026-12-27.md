---
title: "How often does the best opening lead depend on who you think you are playing? A drawn sample, exact"
kind: experiment
first_seen: 2026-12-27
last_updated: 2026-12-28
status: complete
---
<!-- SPDX-FileCopyrightText: Jason Yandell -->
<!-- SPDX-License-Identifier: CC0-1.0 -->

## The question

[[exact-trick1-2026-12-27]] solved seven opening leads exactly under two public models of the other three seats. The best lead moved on
some of them, and Walt's own lead was often a best one. Those seven were the first deal of each trump suit, not a sample, so
they give no rate. This page draws a sample.

## Result

All sixteen deals are solved under all three orders: 336 leads, each with worlds adding up to exactly 399,072,960. No deal was skipped.

| | deals | rate | 95% interval | a random lead |
|---|---|---|---|---|
| **Primary 1.** The best lead changes, `Lowest` to `Table` | 10 of 16 | 0.625 | [0.354, 0.848] | |
| **Primary 2.** Walt's lead is a best one, `Lowest` | 7 of 16 | 0.438 | [0.198, 0.701] | 0.179 |
| **Primary 2.** Walt's lead is a best one, `Table` | 8 of 16 | 0.500 | [0.247, 0.753] | 0.188 |

Second reads, with `Highest` solved on all sixteen too:

| | deals | rate | 95% interval | a random lead |
|---|---|---|---|---|
| The best lead changes, `Lowest` to `Highest` | 10 of 16 | 0.625 | [0.354, 0.848] | |
| The best lead changes, `Highest` to `Table` | 9 of 16 | 0.562 | [0.299, 0.802] | |
| No lead is best under all three | 13 of 16 | 0.812 | [0.544, 0.960] | |
| Walt's lead is a best one, `Highest` | 8 of 16 | 0.500 | [0.247, 0.753] | 0.188 |

- **One lead is best against all three on only three deals** (1216, 4308, 4662), and there it is Walt's. On three deals (578, 829, 3428) his lead is best under none.

- **Which model you play against matters on many deals, probably more than a third.** The best lead changes on 578, 4445, 1603, 4504, 3140, 3428, 4862, 460, 894 and
  723. It does not on 829, 3658, 1216, 4308, 241 and 4662.
- **It usually costs little to be wrong, and sometimes a lot.** Lead the best tile against `Lowest` and meet `Table`: 2.1 points in a hundred given up on average,
  11.0 at worst (723). The other way round: 1.9 on average, 7.2 at worst (894).
  The dearest mistake of all is on deal 241: the 6-2 is best against `Highest` and gives up 26.3 against `Lowest`.
- **Walt's lead does better than a random one under every model**, with the lower end of each interval just above chance. Of `Lowest` and `Table`, it is best under both on four deals
  (1216, 4308, 241, 4662), under one on seven, under neither on five (578, 829, 3658, 1603, 3428).
- **What Walt's lead gives up:** 1.9 points in a hundred on average against `Lowest`, 1.0 against `Table`, 3.3 against `Highest`. On deal 3658 his 4-4 gives up 15.5 against `Lowest` and 5.5 against `Table`,
  the worst for each, and is the best lead against `Highest`.
- **One certain hand.** On deal 723 the 2-2 wins all 399,072,960 deals against `Highest`.
- The contract is harder against `Table` than against `Lowest` on 15 of the 16 deals, each at its best lead. On deal 4504 it is easier (0.265 against 0.229).

The seven ladder deals of [[exact-trick1-2026-12-27]] had put Walt's lead best on six of seven against `Table`. They were picked, not drawn, and
the drawn rate is lower.

**What this does not show.** Sixteen deals leave the rates wide. Walt does not claim to play against any of these orders, so a lead that is not
best here is not thereby his mistake. A best lead moving says the *model* matters, not which model is right.

## Every deal

Counts are deals won out of 399,072,960, best first. The suit in brackets is trumps (P5 = fives).

### `Lowest`

| deal | every legal lead, exact | Walt's lead | it gives up |
|---|---|---|---|
| 578 (P5) | 4-4 245,464,785 · 3-3 244,260,075 · 5-4 240,997,488 · 6-5 240,997,488 · 6-4 240,315,783 · 1-0 198,618,226 · 6-1 190,533,565 | 5-4 | 4,467,297 |
| 4445 (P4) | 3-3 374,183,139 · 6-5 372,896,104 · 1-0 365,122,886 · 3-1 342,089,281 · 5-4 327,111,610 · 4-2 314,620,150 · 4-4 302,274,175 | 6-5 | 1,287,035 |
| 829 (P2) | 3-3 345,905,580 · 1-1 342,556,088 · 3-0 341,731,765 · 3-1 341,538,611 · 0-0 340,077,217 · 5-2 314,361,416 · 2-2 272,934,098 | 1-1 | 3,349,492 |
| 3658 (P4) | 1-1 340,322,103 · 6-6 339,628,030 · 3-2 330,532,244 · 6-1 322,388,014 · 4-2 310,431,984 · 4-3 310,431,984 · 4-4 278,617,721 | 4-4 | 61,704,382 |
| 1603 (P4) | 6-1 88,474,727 · 6-2 87,424,606 · 6-0 87,127,954 · 5-4 83,753,286 · 6-3 83,594,948 · 5-0 72,251,659 · 3-0 72,138,047 | 5-4 | 4,721,441 |
| 4504 (P5) | 4-3 91,297,920 · 3-2 90,386,105 · 4-2 89,165,277 · 1-1 86,860,877 · 5-1 86,621,441 · 5-2 86,621,441 · 4-1 69,877,376 | 5-2 | 4,676,479 |
| 3140 (P0) | 1-0 327,671,241 · 3-0 322,533,022 · 5-2 316,510,534 · 5-3 310,500,718 · 4-4 307,459,563 · 1-1 298,812,007 · 6-0 232,214,695 | 1-0 | 0 |
| 3428 (P4) | 5-5 182,901,516 · 6-5 175,859,490 · 5-4 169,782,588 · 6-1 156,465,330 · 6-2 151,817,096 · 3-2 141,613,393 · 5-1 114,606,612 | 5-4 | 13,118,928 |
| 4862 (P6) | 3-2 211,599,411 · 4-3 198,657,350 · 6-5 195,053,921 · 6-6 195,053,921 · 4-1 165,904,327 · 5-0 163,679,939 · 1-0 147,224,113 | 3-2 | 0 |
| 460 (P5) | 2-2 113,002,820 · 6-1 111,120,310 · 6-0 97,291,526 · 6-3 97,127,817 · 5-3 96,531,311 · 5-1 91,464,776 · 3-0 83,206,255 | 5-1 | 21,538,044 |
| 894 (P5) | 1-1 115,401,361 · 5-4 104,070,777 · 3-0 102,382,370 · 3-1 95,289,802 · 4-2 95,249,260 · 2-1 87,710,494 · 5-2 86,766,353 | 1-1 | 0 |
| 723 (P2) | 4-2 394,823,459 · 5-2 394,823,459 · 2-1 394,523,430 · 6-6 394,219,655 · 2-2 388,718,604 · 3-3 385,565,200 · 4-3 365,628,443 | 2-2 | 6,104,855 |
| 1216 (P6) | 6-2 398,197,841 · 6-3 398,197,841 · 5-5 398,078,015 · 6-0 397,992,312 · 0-0 395,716,556 · 5-2 382,222,382 · 6-4 343,573,776 | 6-3 | 0 |
| 4308 (P5) | 4-4 173,914,650 · 5-4 170,680,068 · 6-5 170,680,068 · 6-0 155,177,959 · 2-1 145,988,720 · 3-1 144,228,088 · 5-2 136,949,976 | 4-4 | 0 |
| 241 (P1) | 1-0 226,642,871 · 2-1 226,642,871 · 5-1 195,611,228 · 6-0 161,425,176 · 3-2 151,567,198 · 6-3 130,950,235 · 6-2 121,601,447 | 2-1 | 0 |
| 4662 (P6) | 6-5 304,725,176 · 6-6 304,725,176 · 1-1 299,329,730 · 3-2 296,892,719 · 5-3 275,150,932 · 5-0 254,257,399 · 6-0 231,533,824 | 6-5 | 0 |

### `Highest`

| deal | every legal lead, exact | Walt's lead | it gives up |
|---|---|---|---|
| 578 (P5) | 3-3 260,052,130 · 4-4 254,780,247 · 6-1 205,359,042 · 5-4 202,664,895 · 6-5 202,664,895 · 1-0 165,859,289 · 6-4 151,834,232 | 5-4 | 57,387,235 |
| 4445 (P4) | 4-4 398,507,399 · 6-5 385,342,226 · 3-3 377,971,584 · 1-0 374,011,928 · 3-1 333,327,111 · 5-4 208,386,499 · 4-2 208,379,353 | 6-5 | 13,165,173 |
| 829 (P2) | 0-0 370,471,738 · 1-1 370,390,927 · 2-2 369,708,063 · 3-3 367,160,397 · 3-0 351,791,346 · 3-1 351,789,119 · 5-2 304,623,214 | 1-1 | 80,811 |
| 3658 (P4) | 4-4 396,056,882 · 1-1 393,156,857 · 6-6 386,047,155 · 6-1 350,927,877 · 3-2 338,971,259 · 4-2 248,787,017 · 4-3 248,787,017 | 4-4 | 0 |
| 1603 (P4) | 5-4 65,441,587 · 3-0 56,357,731 · 6-0 55,664,877 · 6-1 55,505,749 · 6-2 54,260,593 · 6-3 51,910,921 · 5-0 50,026,471 | 5-4 | 0 |
| 4504 (P5) | 5-1 140,658,383 · 5-2 140,658,383 · 1-1 136,920,095 · 4-2 103,403,655 · 3-2 102,354,777 · 4-3 101,975,921 · 4-1 62,160,748 | 5-2 | 0 |
| 3140 (P0) | 4-4 336,741,527 · 6-0 332,230,727 · 1-1 325,262,280 · 1-0 287,561,470 · 3-0 287,282,925 · 5-3 270,988,653 · 5-2 269,174,437 | 1-0 | 49,180,057 |
| 3428 (P4) | 5-5 133,662,734 · 6-1 121,467,690 · 6-2 118,878,054 · 6-5 118,357,120 · 5-4 114,669,852 · 5-1 96,062,769 · 3-2 88,880,848 | 5-4 | 18,992,882 |
| 4862 (P6) | 6-5 211,860,679 · 6-6 211,860,679 · 4-3 197,830,116 · 1-0 194,489,108 · 4-1 183,438,591 · 3-2 163,597,722 · 5-0 119,780,787 | 3-2 | 48,262,957 |
| 460 (P5) | 2-2 135,581,475 · 6-0 125,878,378 · 5-1 125,797,366 · 6-1 125,782,667 · 6-3 120,674,455 · 5-3 108,358,404 · 3-0 106,810,973 | 5-1 | 9,784,109 |
| 894 (P5) | 1-1 139,306,840 · 5-2 134,729,851 · 3-0 130,987,969 · 3-1 130,928,463 · 5-4 127,464,689 · 2-1 115,889,665 · 4-2 90,504,508 | 1-1 | 0 |
| 723 (P2) | 2-2 399,072,960 · 3-3 399,015,298 · 6-6 398,556,779 · 2-1 364,884,894 · 4-2 364,884,894 · 5-2 364,884,894 · 4-3 311,959,197 | 2-2 | 0 |
| 1216 (P6) | 6-0 398,007,716 · 6-2 398,007,716 · 6-3 398,007,716 · 0-0 396,705,936 · 5-5 361,877,146 · 5-2 361,742,794 · 6-4 342,646,826 | 6-3 | 0 |
| 4308 (P5) | 4-4 253,670,915 · 6-0 176,039,967 · 5-4 173,703,076 · 6-5 173,703,076 · 5-2 173,527,003 · 3-1 158,310,227 · 2-1 148,596,094 | 4-4 | 0 |
| 241 (P1) | 6-2 213,306,496 · 6-3 212,866,640 · 6-0 212,731,751 · 1-0 197,826,398 · 2-1 197,826,398 · 3-2 171,040,345 · 5-1 169,821,933 | 2-1 | 15,480,098 |
| 4662 (P6) | 6-5 382,947,233 · 6-6 382,947,233 · 1-1 352,984,178 · 5-3 299,647,053 · 3-2 284,019,498 · 6-0 268,543,957 · 5-0 132,015,246 | 6-5 | 0 |

### `Table`

| deal | every legal lead, exact | Walt's lead | it gives up |
|---|---|---|---|
| 578 (P5) | 3-3 145,394,818 · 4-4 144,032,527 · 6-1 136,593,816 · 1-0 133,622,870 · 5-4 133,617,884 · 6-5 133,617,884 · 6-4 92,393,808 | 5-4 | 11,776,934 |
| 4445 (P4) | 6-5 303,303,021 · 3-3 276,560,234 · 1-0 268,881,287 · 4-4 268,835,409 · 3-1 229,039,793 · 4-2 183,565,263 · 5-4 150,127,713 | 6-5 | 0 |
| 829 (P2) | 3-3 297,864,858 · 1-1 295,645,472 · 0-0 294,505,689 · 3-0 281,090,954 · 3-1 280,931,566 · 2-2 265,935,695 · 5-2 212,024,768 | 1-1 | 2,219,386 |
| 3658 (P4) | 1-1 272,542,914 · 3-2 270,855,323 · 6-6 265,699,493 · 6-1 264,511,325 · 4-4 250,769,771 · 4-2 198,452,501 · 4-3 198,452,501 | 4-4 | 21,773,143 |
| 1603 (P4) | 3-0 47,864,626 · 6-2 47,852,999 · 6-1 46,647,368 · 5-0 46,629,068 · 5-4 45,844,218 · 6-0 42,781,276 · 6-3 41,644,962 | 5-4 | 2,020,408 |
| 4504 (P5) | 5-1 105,934,218 · 5-2 105,934,218 · 1-1 97,524,922 · 3-2 82,893,674 · 4-2 82,208,240 · 4-3 81,140,121 · 4-1 66,929,038 | 5-2 | 0 |
| 3140 (P0) | 5-3 215,077,242 · 1-0 214,608,050 · 3-0 212,904,371 · 5-2 211,418,855 · 1-1 209,641,212 · 4-4 207,933,091 · 6-0 176,244,736 | 1-0 | 469,192 |
| 3428 (P4) | 6-5 79,187,938 · 6-1 79,032,819 · 5-4 77,606,058 · 6-2 75,796,872 · 3-2 73,151,075 · 5-5 67,796,942 · 5-1 66,358,502 | 5-4 | 1,581,880 |
| 4862 (P6) | 6-5 127,040,550 · 6-6 127,040,550 · 5-0 120,928,898 · 3-2 113,460,275 · 1-0 107,453,352 · 4-3 104,402,969 · 4-1 92,743,333 | 3-2 | 13,580,275 |
| 460 (P5) | 5-1 96,369,716 · 5-3 96,158,435 · 2-2 93,953,663 · 6-1 82,878,717 · 3-0 80,763,987 · 6-0 79,353,847 · 6-3 74,896,494 | 5-1 | 0 |
| 894 (P5) | 5-2 93,586,459 · 3-0 92,737,282 · 5-4 90,538,196 · 3-1 88,563,925 · 1-1 85,237,113 · 2-1 83,642,524 · 4-2 70,059,866 | 1-1 | 8,349,346 |
| 723 (P2) | 2-2 374,324,573 · 3-3 364,765,148 · 6-6 356,881,291 · 4-2 330,261,728 · 5-2 330,261,728 · 4-3 316,093,602 · 2-1 308,997,388 | 2-2 | 0 |
| 1216 (P6) | 6-2 385,887,729 · 6-3 385,887,729 · 0-0 380,710,545 · 6-0 379,757,641 · 5-2 366,722,896 · 5-5 308,940,080 · 6-4 267,850,874 | 6-3 | 0 |
| 4308 (P5) | 4-4 137,728,675 · 3-1 133,150,793 · 2-1 132,533,333 · 6-0 126,748,600 · 5-2 126,063,644 · 5-4 124,322,192 · 6-5 124,322,192 | 4-4 | 0 |
| 241 (P1) | 1-0 181,547,085 · 2-1 181,547,085 · 6-0 162,946,038 · 5-1 158,848,930 · 6-2 150,608,061 · 6-3 149,708,110 · 3-2 139,721,629 | 2-1 | 0 |
| 4662 (P6) | 6-5 217,568,604 · 6-6 217,568,604 · 1-1 209,113,141 · 5-3 193,344,506 · 3-2 185,865,852 · 5-0 167,809,610 · 6-0 164,454,521 | 6-5 | 0 |

## Run it again

`silas/examples/exact_root.rs` solves one lead in shares (`--deals 578 --order table --root 5-4 --share 0/36 --threads 1 --table 21`); every lead here is 36 shares.
`silas/examples/lead_sample.rs` adds the shares up, refuses a lead counted twice, and prints the tables and rates above.

## Registration (committed before any of these deals was solved)

- **Deals.** `pour_make_s1001_n512_d5000`, 5,000 deals in which S0 bids 30 and Walt (`walt:k1,n512,m8`, `make`) plays all four seats. Eligible:
  the 4,993 left when the seven deals already solved are taken out (every deal in the pour has a pip suit for trumps). Drawn by
  `random.Random(266).sample(eligible, 16)` in Python 3, eligible ascending. In draw order:
  **578, 4445, 829, 3658, 1603, 4504, 3140, 3428, 4862, 460, 894, 723, 1216, 4308, 241, 4662.**
- **Value.** For each of S0's seven leads, the deals its side makes 30 in under S0's best plan, out of the 399,072,960 that fit its hand, when
  all three other seats play one public order: `Lowest`, `Highest` or `Table` (`silas/src/player/orders.rs`). Exact, by `exact_root`, in shares.
  A lead counts as solved only when its shares' worlds add up to 399,072,960.
- **Best leads.** All leads tied for the greatest exact count. The best lead **changes** between two models when no lead is a best one under both.
- **Primary 1:** the share of deals where the best lead changes between `Lowest` and `Table`.
- **Primary 2:** under each model, the share of deals where Walt's recorded lead is a best one. Beside it the chance
  baseline: a lead picked at random from the seven, on the same deals.
- **Second reads:** the same change rate for the other two pairs, and for all three at once (no lead is best under every one); what the best
  lead under one model gives up under another (among tied leads, the one that gives up least); what Walt's lead gives up.
- **Intervals:** 95% Clopper-Pearson over deals for the rates. What a lead gives up is listed by deal, with the mean and the worst.
- **Stopping (amended, see below).** Deal by deal in draw order, `Lowest` and then `Table` on each; `Highest` on the deals, in the same order,
  only after all of those. If the job's shifts run out first, each rate uses the unbroken run of finished deals from the front of the draw,
  and the page says how many. No deal is skipped or replaced, and none is added after a result is seen.

**Amended 2026-12-27, before any lead was solved.** The first registration (`8bc957a6`) ran `Lowest` and `Highest` on all 16 deals before any `Table`, on
an estimate of one CPU-hour for a `Table` deal and minutes for a `Lowest` one. The first five shares (of 12) of deal 578's 1-0 under `Lowest` took about 40 CPU-seconds
each, several times the estimate, so the primary question might never have been reached. Only the order of work changed. Those five shares were
seen; they are solved again in the new split.

**Scope.** Sixteen deals give wide intervals: a rate of one half comes with about ±0.25. The orders are ours, not anybody's play. The deals come with
the pour's trump suit, a bid of 30 and no auction read. Walt does not assume any of these three models, so a lead of his that is not a best one here is not
thereby a mistake.
