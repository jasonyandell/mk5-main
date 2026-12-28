---
title: The double that calls for a ten (2026-12-28)
kind: experiment
first_seen: 2026-12-28
last_updated: 2026-12-28
status: complete
---

## Summary

*Winning 42* (p. 47) tells a setter on lead to play a double that calls for a ten, so that the bidder must trump in and come to his off. That is the 6-6 or the 4-4
while the 6-4 is out. [[book-lead-at-the-tens-2026-12-28]] saw it beat Zeb's own tile, unregistered, at 35 and up with Zeb on 16 worlds. This is the registered test.

- **The deployed Zeb has no gap here.** Always leading the double sets −0.002 [−0.007, +0.003] of a bid more than his own tile, over 9,936 leads. Players has nothing to fix.
- **More thought brings Zeb to the book's lead.** He leads the double 0.59 of the time on 16 worlds, 0.64 on 160 and 0.66 as deployed. What the book's rule gains over him falls as he
  does: +0.017, +0.004, −0.002.
- **On 160 worlds: a null at 30-34, and just above zero at 35 and up**, +0.006 [+0.0001, +0.012]. That passes the registered bar by a hair, as one of two tests, and would
  not pass if corrected for two.

So one line of the book, followed blindly, sets as often as the deployed Zeb's plan at this lead, to within about 0.007 of a bid.

## What was played

The table of [[book-lead-at-the-tens-2026-12-28]]: random deals, kept when a styled bidder won at 30 to 42. Three Zebs met the same deals, each in all four seats: 16 worlds, 160 worlds, and
the deployed plan (Zeb 0.3.0's, unchanged since for these trumps: 160 worlds drawn by reading the plays). At each lead by a setter, contract open, whose best ten-calling tile was a double and who
also held a lead that calls for none, the hand was played out both ways. *d* is the share set by always leading the double, less the share set by Zeb's own tile; it is 0 at a lead
where Zeb plays the double himself. Intervals are 95% bootstraps over contracts.

200,000 deals gave 109,151 contracts: 35,893 at 30-34 and 73,258 at 35 and up. Only the 45,257 where a setter was dealt such a double were played. The deployed Zeb met the first
160,000 deals: 87,353 contracts, 28,730 and 58,623, of which 36,203 were played.

## Results

| Zeb | bid | contracts with a lead | leads | he leads the double | set by the double | set by his tile | *d* |
|---|---|---|---|---|---|---|---|
| 16 worlds | 30-34 | 3,584 | 4,117 | 0.592 | 0.678 | 0.664 | +0.014 [+0.005, +0.023] |
| 16 worlds | 35+ | 6,538 | 7,240 | 0.594 | 0.700 | 0.681 | +0.019 [+0.012, +0.026] |
| **160 worlds (registered)** | 30-34 | 3,751 | 4,317 | 0.635 | 0.666 | 0.666 | **−0.001 [−0.009, +0.007]** |
| **160 worlds (registered)** | 35+ | 6,350 | 7,021 | 0.646 | 0.696 | 0.689 | **+0.006 [+0.0001, +0.012]** |
| deployed | 30-34 | 3,140 | 3,603 | 0.641 | 0.663 | 0.666 | −0.004 [−0.013, +0.005] |
| deployed | 35+ | 5,785 | 6,333 | 0.675 | 0.686 | 0.687 | −0.001 [−0.007, +0.005] |

By lead of his side, all bids:

| Zeb | first lead | later leads |
|---|---|---|
| 16 worlds | +0.017 [+0.011, +0.023], 9,145 leads | +0.017 [+0.006, +0.028], 2,212 |
| 160 worlds | +0.004 [−0.002, +0.009], 9,485 | +0.003 [−0.007, +0.012], 1,853 |
| deployed | +0.000 [−0.005, +0.006], 8,306 | −0.015 [−0.026, −0.004], 1,630 |

By lead, within each range:

| Zeb | 30-34, first | 30-34, later | 35+, first | 35+, later |
|---|---|---|---|---|
| 16 worlds | +0.014 [+0.004, +0.024] | +0.014 [−0.002, +0.030] | +0.019 [+0.012, +0.026] | +0.020 [+0.006, +0.035] |
| 160 worlds | −0.000 [−0.009, +0.008] | −0.004 [−0.016, +0.009] | +0.006 [−0.001, +0.012] | +0.008 [−0.005, +0.021] |
| deployed | −0.000 [−0.010, +0.009] | −0.017 [−0.034, +0.001] | +0.001 [−0.006, +0.007] | −0.013 [−0.028, +0.000] |

- **The worlds matter.** *d* at 160 less *d* at 16, on the same contracts: −0.015 [−0.026, −0.003] at 30-34, −0.013 [−0.021, −0.004] at 35 and up. Deployed less 16: −0.017 [−0.024, −0.009] on all.
- **The bid does not, as far as this can see.** *d* at 30-34 less *d* at 35 and up: −0.005 [−0.017, +0.006] on 16 worlds, −0.007 [−0.017, +0.003] on 160, −0.002 [−0.013, +0.009] deployed.
- **The 0328 figure repeats** on fresh deals: +0.019 here at 35 and up on 16 worlds, +0.022 there.
- **Later in the hand the deployed Zeb knows better than "always"**: he gains 0.015 by choosing. He reads the plays; the rule does not.
- **The lead itself matters** (not registered). The double sets 0.088 [0.078, 0.097] more often than the best lead that calls for no ten, deployed Zeb in all seats. The book and Zeb agree on something real.

## How far to trust it

- A tie is not agreement: the deployed Zeb still leads something else a third of the time, and where he does, neither choice is seen to win on the first lead.
- "Always" is ours. The book offers this lead as one way to set, beside a double that calls for a five.
- The partner does not read the lead (assumption A2), and the bidders are our two made-up styles.
- The 160-world Zeb is the 16-world one with more worlds and nothing else changed (`floor=4`); the deployed plan has a floor of 16 and the posterior draw. So the last step mixes two changes.
- Two departures from the registration. The Mac was crowded, so before any result was read the order was changed and a stop at 05:15 fixed; the deployed Zeb finished 32 of 40 files. And the results
  were then read once with 30 of those 32 in; the figures here are from all 32, and nothing was chosen on the first look.

## What it changes

Nothing in Zeb or in the book's rules. For anyone running a study on the 16-world Zeb (`scenario.responding.cheap`): he underrates this lead, so check a small edge over him with 160 worlds before calling it a gap in Zeb.

    python -u -m scenario.tens probe --doubles --least 30 --zeb 160 --seed S --out DIR/160/S.json
    python -u -m scenario.tens doubles --runs DIR --out FILE.json

Data: `~/code/shared/74eaa2d884dd941de7554bc9/book-double-for-a-ten-2026-12-28.tar.gz`; Hugging Face waits on a login. Registered at b29160d3, amended at 068c7f1d (`scenario/tens.py`).

## Links

[[book-lead-at-the-tens-2026-12-28]] · [[book-authority]] · [[book-assumptions]] · [[strategy-fusion-fence]]
