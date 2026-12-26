---
title: Commit-discipline collapse
kind: topic
first_seen: 2026-04-25
last_updated: 2026-12-26
status: complete
---

## What it is

A [[burl]] adapter trained by [[star]] on a strict pool (only the decisions base already got right) stops committing within its turns, and the harness has to play for it. With 8 turns, forced commits go from 12% for base to 34% for run-3c ([[burl-star-run3]]).

**It is a longer walk, not a lost ability to stop.** With 12 turns run-3c is forced as often as base is with 8. Of the 1,817 harvest decisions it finished itself, 662 took more than 8 turns.

| Run | Turns allowed | Forced |
|---|---:|---:|
| base, held-out 560 | 8 | 69 of 560 (12.3%) |
| base, harvest-1 | 8 | 219 of 2,000 (10.9%) |
| run-3b, first 130 | 8 | 42 of 130 (32.3%) |
| run-3c, the same 130 | 8 | 42 of 130 (32.3%) |
| run-3c, held-out 560 | 8 | 191 of 560 (34.1%) |
| run-3c, harvest-2 | 12 | 183 of 2,000 (9.2%) |
| run-4, first 180 | 12 | 17 of 180 (9.4%) |

Run-4 learned from run-3c's own games and was tested with 12 turns. Run-3c with the same 12 is at 9.2%, so the extra turns account for run-4's 9.4%, not its training.

Distinct from [[primer-tradeoff]] (where commit discipline depends on the rules-primer scaffold) and [[commit-discipline]] (the design decision to keep the primer for that reason). Those are *prompt-time* failure modes; this is a *training-time* one.

`--preserve-thoughts` is not the cause: of the 130 decisions both played, run-3b (thoughts stripped) and run-3c (kept) are each forced on 42. The adapter explores more: `belief_trajectory` 1.86 times a decision against base's 1.22, `probe_worst_case` 1.69 times as often. Of the 158 newly forced decisions 134 stop at exactly 8 turns; none bailed.

## What a forced commit scores

The harness plays the probed move with the highest E[Q], and [[regret-eval|regret]] is measured in E[Q]. So forced commits score well whoever was playing (1.60 for run-3c's, against 2.46 for its own moves), and a run with more of them looks better for it. On the 158 decisions where run-3c was forced and base was not, the harness's picks are not measurably better than base's own: 2.15 → 1.81, −0.34 [−1.19, +0.55].

What a forced commit does cost:

1. **Decision shape.** It is the harness's pick, not the model's. The reasoning stops mid-thought, which is bad for reading traces and for training on them.
2. **Corpus yield.** Forced decisions are filtered out of the strict pool, since there is no `commit_play` of the model's to learn from.

## What it means for the keep rule

[[k1-grading]] selects on *correctness* (Δ ≥ 0) and is silent on *timing*. A decision where Burl explored for 7 turns and then landed on a good play passes, and so does one that committed at turn 3. Both teach exploration; neither teaches when to stop. Allowing 12 turns was enough to bring the rate down. Teaching the timing (forced decisions as negatives, `CORPUS_ENRICHMENT_PLAN.md`, or the [[ls-mixture]] and [[eq-gate-star]] corpora) was staged and never run.

## Pointers

- Diagnosis: `scratch/belief_trajectory_rollout/star/FORCED_COMMIT_DIAGNOSIS_2026-04-26.md`
- Enrichment plan (Format B): `scratch/belief_trajectory_rollout/star/CORPUS_ENRICHMENT_PLAN.md`
- 100-row dry-run: `scratch/belief_trajectory_rollout/star/enriched_FC_100rows_dryrun.jsonl`
- Source experiment: [[burl-star-run3]]
- Companion eval framework: [[regret-eval]] §"Ported to Burl evaluation"

## Links

[[burl]] [[star]] [[burl-star-run3]] [[k1-grading]] [[ls-mixture]] [[eq-gate-star]] [[commit-discipline]] [[primer-tradeoff]] [[preserve-thoughts]] [[regret-eval]]
