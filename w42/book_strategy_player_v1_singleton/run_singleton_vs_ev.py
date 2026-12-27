"""Head-to-head: BSP([SingletonLeadToVoid], Lens(ev)) vs Lens(ev).

The first measurement of an encoded *multi-step* book strategy against the
one-step Lens(ev) champion. Team A plays the BookStrategyPlayer carrying the
single strategy `singleton_lead_to_void` with a `Lens("ev")` fallback; team B
plays the bare baseline, modelled here as `BSP([], Lens("ev"))` — which by law
L1 is observationally the fallback itself, so it produces a DecisionRecord per
decision *and* plays exactly Lens(ev).

Why route both teams through a BookStrategyPlayer
-------------------------------------------------
The DoD requires one `DecisionRecord` per decision for *both* teams, and an
L1 exactness gate proving `BSP([], Lens(ev))` is indistinguishable from the
raw Lens. Running team B through `BSP([], Lens(ev))` satisfies both at once:
records fall out for free, and the gate is the literal claim "team B == raw
Lens".

Exactness contract (the whole reason the gate can be 0 diffs)
------------------------------------------------------------
We do NOT fork the forge action math. For every decision group we compute the
*same* batched `e_q` the Lens path computes (sample worlds -> deal -> tokenize
-> query -> mean over samples), then feed each game's `e_q` row + legal mask
into that game's BookStrategyPlayer through the `Lens("ev")` fallback's oracle.
The fallback's argmax-with-lowest-index tie-break is byte-for-byte the same
selection rule as `lens.argmax_under_utility("ev", ...)`. The L1 gate asserts
this by computing the reference action via the real `argmax_under_utility` on
the identical tensors and requiring per-game equality.

Corpus settings (Lens v1 conventions): 1000 paired-seed hands, N=10 worlds,
fp32, MPS, bid forced to 30.

Outputs (in `results/`):
  round_robin.csv        aggregate matchup row (margin, bootstrap CI, win rate)
  per_hand_margins.csv   one row per hand (seeds, points, margin, plan outcome)
  decisions.parquet      every DecisionRecord, both teams, outcomes backfilled
  diagnostics.csv        per-hand strategy diagnostics + an AGGREGATE row
And `manifest.json` at the package root.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from forge.eq.generate.deals import build_hypothetical_deals
from forge.eq.generate.eq_compute import compute_eq_pdf
from forge.eq.generate.model import query_model
from forge.eq.generate.sampling import sample_worlds_batched
from forge.eq.generate.tokenization import tokenize_batched
from forge.eq.sampling_mrv_gpu import WorldSamplerMRV
from forge.eq.tokenize_gpu import GPUTokenizer
from forge.oracle.tables import resolve_trick
from forge.zeb.eq_player import zeb_states_to_game_state_tensor
from forge.zeb.evaluate import _get_current_player
from forge.zeb.eval.loading import DEFAULT_ORACLE, load_oracle
from forge.zeb.game import apply_action, game_seed, is_terminal, new_game

# Reused, untouched, from the Lens v1 simulator — we do NOT fork it.
from w42.lens_v1.lens import argmax_under_utility
from w42.lens_v1.parallel_match import HandRecord, _force_bid_30

from w42.book_strategy_player.core import BookStrategyPlayer, Lens
from w42.book_strategy_player.recording import backfill_outcomes, records_to_parquet
from w42.book_strategy_player.strategies.singleton_lead_to_void import (
    SingletonLeadToVoid,
    _LED_SINGLETON,
    _RECOGNIZED,
    _TRUMPED,
)

STRATEGY_NAME = SingletonLeadToVoid.name


# ---------------------------------------------------------------------------
# Per-decision oracle inputs (mutated in place before each `choose_action`)
# ---------------------------------------------------------------------------

class _Decision:
    """Mutable carrier for one game's batched `e_q` row + legal slots.

    The `Lens("ev")` fallback's `oracle`/`legal_actions` close over this object;
    we refresh it immediately before the owning game's `choose_action`. Within a
    single decision the fallback reads it exactly once (recording purity), so the
    mutate-then-read pattern stays pure with respect to play.
    """

    __slots__ = ("eq", "legal")

    def __init__(self) -> None:
        self.eq: list[float] = [float("-inf")] * 7
        self.legal: tuple[int, ...] = ()


def _make_player(strategies, decision: _Decision, player_id: str) -> BookStrategyPlayer:
    fallback = Lens(
        utility="ev",
        oracle=lambda gs, d=decision: d.eq,
        legal_actions=lambda gs, d=decision: d.legal,
    )
    return BookStrategyPlayer(
        strategies,
        fallback,
        legal_actions=lambda gs, d=decision: d.legal,
        strict=True,
        record=True,
        player_id=player_id,
        rules_version="zeb-v1",
    )


# ---------------------------------------------------------------------------
# Batched e_q — the exact Lens v1 computation (utility="ev")
# ---------------------------------------------------------------------------

def _compute_eq(model, game_states, n_samples, sampler, tokenizer, device):
    """Return (e_q [n,7], e_q_pdf [n,7,85], gst) for a decision group.

    Mirrors `parallel_match._apply_utility_actions` up to the utility step, so
    the resulting selection is identical to the Lens path.
    """
    gst = zeb_states_to_game_state_tensor(game_states, device)
    n_eq = len(game_states)
    with torch.no_grad():
        worlds = sample_worlds_batched(gst, sampler, n_samples)
        deals = build_hypothetical_deals(gst, worlds)
        batch_needed = n_eq * n_samples
        if batch_needed > tokenizer.max_batch:
            tokenizer = GPUTokenizer(max_batch=batch_needed, device=device)
        tokens, masks = tokenize_batched(gst, deals, tokenizer)
        q_values = query_model(model, tokens, masks, gst, n_samples, device)
        q_reshaped = q_values.view(n_eq, n_samples, 7)
        e_q = q_reshaped.mean(dim=1)
        e_q_pdf = compute_eq_pdf(q_reshaped)
    return e_q, e_q_pdf, gst


# ---------------------------------------------------------------------------
# Per-hand diagnostics + plan-completion classification
# ---------------------------------------------------------------------------

@dataclass
class _HandDiag:
    """Mutable per-hand strategy diagnostics (team A only carries a library)."""

    strategies_fired: int = 0
    plans_committed: int = 0
    plans_retired: int = 0
    fallback_invocation_count: int = 0
    bail_count: int = 0
    ever_committed: bool = False
    trumped: bool = False
    last_state: str = ""

    def observe(self, before: set[str], after: set[str], status: str, plan: dict | None) -> None:
        committed = after - before
        retired = before - after
        self.plans_committed += len(committed)
        self.plans_retired += len(retired)
        if committed:
            self.ever_committed = True
        if status == "strategy_action":
            self.strategies_fired += 1
        elif status == "bailed_to_fallback":
            self.bail_count += 1
        elif status == "fallback":
            self.fallback_invocation_count += 1
        if plan is not None:
            self.last_state = plan.get("state", self.last_state)
            if plan.get("state") == _TRUMPED:
                self.trumped = True

    def completion(self, final_plan: dict | None) -> str:
        if not self.ever_committed:
            return "not_recognized"
        if self.trumped:
            return "trumped"
        if final_plan is not None:
            state = final_plan.get("state")
            if state == _LED_SINGLETON:
                return "led_no_window"
            if state == _RECOGNIZED:
                return "recognized_not_led"
        return "window_missed"


# ---------------------------------------------------------------------------
# Per-trick outcomes (team-neutral) for record backfill
# ---------------------------------------------------------------------------

def _trick_outcomes(state) -> dict[int, dict]:
    """Map trick_idx -> {winner_seat, winning_team, points} from play_history."""
    history = state.play_history
    out: dict[int, dict] = {}
    for t in range(len(history) // 4):
        trick = history[4 * t:4 * t + 4]
        leader = trick[0][0]
        dominoes = tuple(d for _, d in trick)
        outcome = resolve_trick(dominoes[0], dominoes, state.decl_id)
        winner = (leader + outcome.winner_offset) % 4
        out[t] = {
            "winner_seat": int(winner),
            "winning_team": int(winner % 2),
            "points": int(outcome.points),
        }
    return out


# ---------------------------------------------------------------------------
# One half: team A as `a_team`, paired seeds with the other half
# ---------------------------------------------------------------------------

def _simulate_half(
    model,
    *,
    n_hands: int,
    n_samples: int,
    a_team: int,
    base_seed: int,
    device: str,
    bid_value: int = 30,
    gate: bool = False,
    label: str = "",
):
    """Run `n_hands` parallel hands; team A seats are those with seat%2==a_team.

    A `BookStrategyPlayer` models a *single seat* (its "me" is the seat to act,
    and plans are per-seat memory), so every game runs four independent players —
    one per seat. Team-A seats (seat%2==a_team) carry the strategy library; the
    other two carry the empty baseline. In the gate, all four seats are baseline.

    Returns (hand_records, decision_records, hand_diag_rows, gate_diffs).
    """
    states = [_force_bid_30(new_game(seed=game_seed(base_seed, i))) for i in range(n_hands)]
    seeds = [game_seed(base_seed, i) for i in range(n_hands)]
    active = [True] * n_hands

    def _seat_lib(seat: int):
        if not gate and seat % 2 == a_team:
            return [SingletonLeadToVoid()]
        return []

    def _seat_pid(seat: int) -> str:
        return "bsp_singleton" if (not gate and seat % 2 == a_team) else "bsp_baseline"

    # Per game: 4 seats, each with its own decision holder, player, plan state.
    seat_dec = [[_Decision() for _ in range(4)] for _ in range(n_hands)]
    seat_players = [
        [_make_player(_seat_lib(s), seat_dec[i][s], _seat_pid(s)) for s in range(4)]
        for i in range(n_hands)
    ]
    seat_ps = [[p.empty_plan_state() for p in seat_players[i]] for i in range(n_hands)]
    # Diagnostics tracked per team-A seat (the only seats carrying a library).
    seat_diag = [
        {s: _HandDiag() for s in range(4) if s % 2 == a_team and not gate}
        for _ in range(n_hands)
    ]
    n_dec_a = [0] * n_hands
    n_dec_b = [0] * n_hands
    dec_idx = [0] * n_hands  # per-hand running decision counter (all seats)

    sampler = WorldSamplerMRV(max_games=n_hands, max_samples=n_samples, device=device)
    tokenizer = GPUTokenizer(max_batch=n_hands * n_samples, device=device)
    model.eval()

    gate_diffs = 0
    last_print = time.time()
    t0 = time.time()

    def _route(indices, group_states) -> None:
        nonlocal gate_diffs
        e_q, e_q_pdf, gst = _compute_eq(model, group_states, n_samples, sampler, tokenizer, device)
        e_q_cpu = e_q.detach().cpu()
        legal_cpu = gst.legal_actions().detach().cpu()
        ref_cpu = None
        if gate:
            ref = argmax_under_utility(
                "ev", e_q, e_q_pdf, gst.bidder.long(), gst.current_player.long(),
                gst.legal_actions(), [bid_value] * len(group_states),
            )
            ref_cpu = ref.detach().cpu().tolist()

        for j, gi in enumerate(indices):
            gs = states[gi]
            seat = _get_current_player(gs)
            legal = tuple(k for k in range(7) if bool(legal_cpu[j, k]))
            decision = seat_dec[gi][seat]
            decision.eq = e_q_cpu[j].tolist()
            decision.legal = legal
            player = seat_players[gi][seat]
            ps = seat_ps[gi][seat]
            trick_idx = len(gs.play_history) // 4

            before = set(ps.active_plans)
            action, new_ps, rec = player.choose_action(
                gs, ps,
                hand_id=f"{a_team}:{seeds[gi]}",
                hand_seed=seeds[gi],
                seat_id=seat,
                trick_idx=trick_idx,
                decision_idx=dec_idx[gi],
            )
            after = set(new_ps.active_plans)
            seat_ps[gi][seat] = new_ps

            if gate and action != int(ref_cpu[j]):
                gate_diffs += 1

            if seat % 2 == a_team:
                n_dec_a[gi] += 1
                if seat in seat_diag[gi]:
                    seat_diag[gi][seat].observe(
                        before, after, rec.decision_status,
                        new_ps.active_plans.get(STRATEGY_NAME),
                    )
            else:
                n_dec_b[gi] += 1
            dec_idx[gi] += 1

            states[gi] = apply_action(gs, action)
            if is_terminal(states[gi]):
                active[gi] = False

    while any(active):
        a_idx, a_st, b_idx, b_st = [], [], [], []
        for i, (st, on) in enumerate(zip(states, active)):
            if not on:
                continue
            if _get_current_player(st) % 2 == a_team:
                a_idx.append(i)
                a_st.append(st)
            else:
                b_idx.append(i)
                b_st.append(st)
        if a_idx:
            _route(a_idx, a_st)
        if b_idx:
            _route(b_idx, b_st)

        now = time.time()
        if now - last_print >= 30.0:
            remaining = sum(active)
            print(f"    [{label}] {remaining}/{n_hands} hands still active "
                  f"({now - t0:.0f}s elapsed)", flush=True)
            last_print = now

    # Hand-end: build records + backfill outcomes
    hand_records: list[HandRecord] = []
    decision_records = []
    diag_rows: list[dict] = []
    for i in range(n_hands):
        state = states[i]
        team0, team1 = state.team_points
        a_pts = team0 if a_team == 0 else team1
        b_pts = team1 if a_team == 0 else team0
        trick_outcomes = _trick_outcomes(state)

        for seat in range(4):
            my_team = seat % 2
            margin_seat = float(int(state.team_points[my_team]) - int(state.team_points[1 - my_team]))
            diag = seat_diag[i].get(seat)
            if diag is not None:
                completion = diag.completion(seat_ps[i][seat].active_plans.get(STRATEGY_NAME))
                plan_status = {STRATEGY_NAME: completion}
            else:
                plan_status = {}
            backfill_outcomes(
                seat_players[i][seat].event_log,
                hand_point_margin=margin_seat,
                plan_completion_status=plan_status,
                immediate_trick_outcomes=trick_outcomes,
            )
            decision_records.extend(seat_players[i][seat].event_log)

        hand_records.append(HandRecord(
            seed=seeds[i], a_team=a_team, bidder=state.bidder, decl_id=state.decl_id,
            bid_value=bid_value, team_a_pts=int(a_pts), team_b_pts=int(b_pts),
            n_decisions_a=n_dec_a[i], n_decisions_b=n_dec_b[i],
        ))
        for seat, diag in seat_diag[i].items():
            completion = diag.completion(seat_ps[i][seat].active_plans.get(STRATEGY_NAME))
            diag_rows.append({
                "seed": seeds[i], "a_team": a_team, "seat": seat, "decl_id": state.decl_id,
                "strategies_fired": diag.strategies_fired,
                "plans_committed": diag.plans_committed,
                "plans_retired": diag.plans_retired,
                "fallback_invocation_count": diag.fallback_invocation_count,
                "bail_count": diag.bail_count,
                "plan_completion": completion,
            })

    return hand_records, decision_records, diag_rows, gate_diffs


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-hands", type=int, default=1000)
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--base-seed", type=int, default=10000)
    parser.add_argument("--gate-hands", type=int, default=100)
    parser.add_argument("--checkpoint", type=str, default=str(PROJECT_ROOT / DEFAULT_ORACLE))
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable; falling back to CPU.", flush=True)
        device = "cpu"

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"Error: checkpoint not found: {ckpt}", flush=True)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading oracle: {ckpt} on {device}", flush=True)
    model = load_oracle(str(ckpt), device)

    t_start = time.time()

    # ----- L1 exactness gate (FIRST; abort on any diff) -----
    print(f"\n=== L1 exactness gate: {args.gate_hands} paired hands "
          f"BSP([], Lens(ev)) vs Lens(ev) ===", flush=True)
    gate_half = args.gate_hands // 2
    total_diffs = 0
    for at in (0, 1):
        _, _, _, diffs = _simulate_half(
            model, n_hands=gate_half, n_samples=args.n_samples, a_team=at,
            base_seed=args.base_seed, device=device, gate=True,
            label=f"gate a_team={at}",
        )
        total_diffs += diffs
    print(f"  -> action diffs: {total_diffs} (over {2 * gate_half} hands)", flush=True)
    if total_diffs != 0:
        print("L1 EXACTNESS GATE FAILED — BSP([], Lens(ev)) diverges from "
              "raw Lens(ev). Aborting before the main run.", flush=True)
        return 2
    print("  L1 gate PASS: BSP([], Lens(ev)) is byte-for-byte Lens(ev).", flush=True)

    # ----- Main run: 1000 paired-seed hands -----
    half = args.n_hands // 2
    print(f"\n=== Main run: {2 * half} paired-seed hands  "
          f"BSP([singleton], Lens(ev)) vs Lens(ev)  N={args.n_samples} ===", flush=True)
    all_hands: list[HandRecord] = []
    all_decisions = []
    all_diags: list[dict] = []
    for at in (0, 1):
        print(f"  half a_team={at} ({half} hands)...", flush=True)
        hr, dr, dg, _ = _simulate_half(
            model, n_hands=half, n_samples=args.n_samples, a_team=at,
            base_seed=args.base_seed, device=device, gate=False,
            label=f"main a_team={at}",
        )
        all_hands.extend(hr)
        all_decisions.extend(dr)
        all_diags.extend(dg)

    # ----- Aggregate stats (team-A point margin) -----
    margins = np.array([h.margin for h in all_hands], dtype=np.float64)
    mean = float(margins.mean())
    ci_lo, ci_hi = _bootstrap_ci(margins)
    a_wr = float((margins > 0).mean())
    decisive = float((margins != 0).mean())
    excludes_zero = (ci_lo > 0) or (ci_hi < 0)

    # ----- Write result files -----
    round_robin_row = {
        "team_a": "BSP([singleton_lead_to_void], Lens(ev))",
        "team_b": "Lens(ev) == BSP([], Lens(ev))",
        "n_hands": len(all_hands),
        "n_samples": args.n_samples,
        "fp_dtype": "fp32",
        "mean_margin": round(mean, 4),
        "margin_ci_lo_95": round(ci_lo, 4),
        "margin_ci_hi_95": round(ci_hi, 4),
        "ci_excludes_zero": int(excludes_zero),
        "a_win_rate": round(a_wr, 4),
        "decisive_rate": round(decisive, 4),
        "a_pts_mean": round(float(np.mean([h.team_a_pts for h in all_hands])), 4),
        "b_pts_mean": round(float(np.mean([h.team_b_pts for h in all_hands])), 4),
    }
    _write_csv(out_dir / "round_robin.csv", [round_robin_row])

    per_hand_rows = []
    for h, dg in zip(all_hands, all_diags):
        per_hand_rows.append({
            "seed": h.seed, "a_team": h.a_team, "bidder": h.bidder,
            "decl_id": h.decl_id, "bid_value": h.bid_value,
            "team_a_pts": h.team_a_pts, "team_b_pts": h.team_b_pts,
            "margin": h.margin,
            "n_decisions_a": h.n_decisions_a, "n_decisions_b": h.n_decisions_b,
            "plan_completion": dg["plan_completion"],
        })
    _write_csv(out_dir / "per_hand_margins.csv", per_hand_rows)

    parquet_path = out_dir / "decisions.parquet"
    records_to_parquet(all_decisions, str(parquet_path))

    # Diagnostics: per-hand rows + an AGGREGATE row.
    agg = Counter()
    completion_tally = Counter()
    for dg in all_diags:
        agg["strategies_fired"] += dg["strategies_fired"]
        agg["plans_committed"] += dg["plans_committed"]
        agg["plans_retired"] += dg["plans_retired"]
        agg["fallback_invocation_count"] += dg["fallback_invocation_count"]
        agg["bail_count"] += dg["bail_count"]
        completion_tally[dg["plan_completion"]] += 1
    diag_rows = list(all_diags)
    diag_rows.append({
        "seed": "AGGREGATE", "a_team": -1, "seat": -1, "decl_id": -1,
        "strategies_fired": agg["strategies_fired"],
        "plans_committed": agg["plans_committed"],
        "plans_retired": agg["plans_retired"],
        "fallback_invocation_count": agg["fallback_invocation_count"],
        "bail_count": agg["bail_count"],
        "plan_completion": json.dumps(dict(completion_tally), sort_keys=True),
    })
    _write_csv(out_dir / "diagnostics.csv", diag_rows)

    elapsed = time.time() - t_start

    # ----- Verdict -----
    if excludes_zero and mean > 0:
        verdict = (f"WINNER: BSP([singleton_lead_to_void], Lens(ev)) beats Lens(ev) by "
                   f"{mean:+.3f} pts/hand (95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]).")
    elif excludes_zero and mean < 0:
        verdict = (f"LOSER: BSP([singleton_lead_to_void], Lens(ev)) LOSES to Lens(ev) by "
                   f"{mean:+.3f} pts/hand (95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]).")
    else:
        verdict = (f"NO DISTINGUISHABLE DIFFERENCE: BSP([singleton_lead_to_void], Lens(ev)) "
                   f"vs Lens(ev) margin {mean:+.3f} pts/hand, 95% CI "
                   f"[{ci_lo:+.3f}, {ci_hi:+.3f}] spans zero.")

    print("\n=== VERDICT ===", flush=True)
    print(verdict, flush=True)
    print(f"  a_win_rate={a_wr:.1%}  decisive={decisive:.1%}  "
          f"strategies_fired={agg['strategies_fired']}  "
          f"plans_committed={agg['plans_committed']}  bails={agg['bail_count']}", flush=True)
    print(f"  plan completions: {dict(completion_tally)}", flush=True)

    # ----- manifest.json -----
    manifest = {
        "experiment": "book-strategy-player-v1-singleton",
        "team_a": "BSP([singleton_lead_to_void], Lens(ev))",
        "team_b": "Lens(ev)",
        "checkpoint": str(ckpt),
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "device": device,
        "fp_dtype": "fp32",
        "n_samples_per_decision": args.n_samples,
        "n_hands": len(all_hands),
        "base_seed": args.base_seed,
        "bid_value": 30,
        "gate_hands": args.gate_hands,
        "gate_action_diffs": 0,
        "n_decision_records": len(all_decisions),
        "wall_seconds": round(elapsed, 1),
        "verdict_text": verdict,
        "verdict_kind": ("decisive" if excludes_zero else "no_distinguishable_winner"),
        "mean_margin": mean,
        "margin_ci_95": [ci_lo, ci_hi],
        "diagnostics_aggregate": dict(agg),
        "plan_completions": dict(completion_tally),
        "command": (f"python -u w42/book_strategy_player_v1_singleton/run_singleton_vs_ev.py "
                    f"--n-hands {args.n_hands} --n-samples {args.n_samples} "
                    f"--device {device} --base-seed {args.base_seed}"),
        "artifacts": {
            "round_robin_csv": str(out_dir / "round_robin.csv"),
            "per_hand_margins_csv": str(out_dir / "per_hand_margins.csv"),
            "decisions_parquet": str(parquet_path),
            "diagnostics_csv": str(out_dir / "diagnostics.csv"),
        },
    }
    manifest_path = Path(__file__).parent / "manifest.json"
    with manifest_path.open("w") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\nWrote:", flush=True)
    for p in ("round_robin.csv", "per_hand_margins.csv", "decisions.parquet", "diagnostics.csv"):
        print(f"  {out_dir / p}", flush=True)
    print(f"  {manifest_path}", flush=True)
    print(f"\nTotal wall time: {elapsed:.1f}s ({elapsed / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
