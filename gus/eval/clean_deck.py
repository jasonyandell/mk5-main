# STRATEGY-FUSION FENCE: scores Gus against the oracle era's clairvoyant E[Q]
# (per-world perfect-information values, averaged). A measuring stick only.
# The ruling: wiki/topics/strategy-fusion-fence.md.
"""Re-score April's Gus students, and the belief "ceiling", on any joint-world deck (#58).

For every decision in a deck this keeps, per student: the regret and match of the
direct policy, the number of hidden dominoes whose holder the belief head names, and
(for one student) the regret of the April second-opinion gate. Per deck it keeps the
same count for the argmax of the stored worlds, unweighted ("rules-only", the number
published as the belief ceiling) and weighted by the recorded play likelihoods, where a
file has them. `--reader` weights them by a student's own policy instead: for each play
a hidden seat made, how likely the student is to make it holding that world's hand and
seeing only what that seat saw. Intervals resample whole deals, because decisions in a
deal are not independent, and comparisons are paired on the same decisions.

    python -u -m gus.eval.clean_deck --deck april=PATH --deck 'fresh=DIR/fresh_*.pt' \\
        --student v3_10000=gus/adapters/v3_consistency_10000g.pt --out scratch/clean.npz

Registered in wiki/experiments/gus-clean-deck-2026-12-26.md.
"""

from __future__ import annotations

import argparse
import sys
from glob import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from forge.oracle.tables import can_follow, led_suit_for_lead_domino
from gus.eval.eval_qmean_router import _q_mean_values
from gus.model.dataset_seq_world import N_DOMINOES, N_SEATS, JointWorldFullDataset
from gus.model.features import reconstruct_prior_plays
from gus.model.load import load_student
from gus.model.tokenize import PAD_TOKEN, tokenize_decision
from gus.model.voids import voids_feature_vector

GATE_SEEDS = (0, 1, 2, 42, 99)  # the five of the 2026-04-23 page
GATE_WORLDS, GATE_PEAK = 200, 0.5
READER_WORLDS, READER_MIX = 200, 0.05  # worlds a decision; the share of each play read as a uniform choice
MINE = slice(2, 9)  # where tokenize_decision puts the seat's own hand


def seat_counts(world_hands: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """[28, 3]: how much of the world mass puts each domino in each hidden seat."""
    m = world_hands.shape[0]
    w = torch.full((m,), 1.0, dtype=torch.float64) if weights is None else weights.double()
    counts = torch.zeros(N_DOMINOES + 1, N_SEATS, dtype=torch.float64)
    for seat in range(N_SEATS):
        tiles = world_hands[:, seat, :].long()
        tiles = torch.where((tiles >= 0) & (tiles < N_DOMINOES), tiles, N_DOMINOES)
        counts[:, seat].scatter_add_(0, tiles.reshape(-1), w.repeat_interleave(tiles.shape[1]))
    return counts[:N_DOMINOES]


def score_worlds(ds: JointWorldFullDataset) -> dict[str, np.ndarray]:
    """Hidden dominoes named by the stored worlds of each decision, unweighted and weighted."""
    rows: dict[str, list[float]] = {k: [] for k in ("hidden", "rules", "plays", "ess", "teacher_regret", "teacher_match")}
    for i, (g, d) in enumerate(ds.index):
        item, dec = ds[i], ds.games[g].decisions[d]
        target, mask = item["belief_target"], item["belief_mask"].bool()
        rows["hidden"].append(int(mask.sum()))
        e_q = item["e_q"].masked_fill(~item["legal_mask"], float("-inf"))
        rows["teacher_regret"].append(float(e_q.max() - e_q[item["action_taken"]]))
        rows["teacher_match"].append(int(e_q.argmax() == item["action_taken"]))
        named = seat_counts(dec.world_hands).argmax(dim=-1)
        rows["rules"].append(int(((named == target) & mask).sum()))
        w = getattr(dec, "world_weights", None)
        if w is None:
            rows["plays"].append(np.nan)
            rows["ess"].append(np.nan)
        else:
            named = seat_counts(dec.world_hands, w).argmax(dim=-1)
            rows["plays"].append(int(((named == target) & mask).sum()))
            rows["ess"].append(float(1.0 / (w.double() ** 2).sum() / w.numel()))
    return {k: np.asarray(v, dtype=float) for k, v in rows.items()}


@torch.no_grad()
def score_student(adapter: str, ds: JointWorldFullDataset, device: str, gate: bool) -> dict[str, np.ndarray]:
    model, is_voids = load_student(adapter, device)
    out: dict[str, list[np.ndarray]] = {}

    def keep(name: str, x: torch.Tensor) -> None:
        out.setdefault(name, []).append(x.cpu().numpy().astype(float))

    rngs = [torch.Generator(device=device).manual_seed(s) for s in GATE_SEEDS]
    for batch in DataLoader(ds, batch_size=128, shuffle=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        args = [batch["tokens"], batch["attention_mask"], batch["world_assignment"]]
        o = model(*args, batch["voids"]) if is_voids else model(*args)
        legal, e_q = batch["legal_mask"], batch["e_q"]
        idx = torch.arange(len(legal), device=device)
        eq_legal = e_q.masked_fill(~legal, float("-inf"))
        best, best_action = eq_legal.max(dim=-1)
        pi = o["pi_me_logits"].masked_fill(~legal, float("-inf"))
        action = pi.argmax(dim=-1)
        regret = best - e_q[idx, action]
        keep("regret", regret)
        keep("match", action == best_action)
        named = o["belief_logits"].argmax(dim=-1)
        keep("belief", ((named == batch["belief_target"]) & batch["belief_mask"].bool()).sum(dim=-1))
        if gate:
            peak = torch.softmax(pi, dim=-1).max(dim=-1).values
            gated, routed = [], []
            for rng in rngs:
                q = _q_mean_values(model, o["state_emb"], o["belief_logits"], batch["belief_mask"],
                                   legal, GATE_WORLDS, rng).argmax(dim=-1)
                route = (q != action) & (peak < GATE_PEAK)
                gated.append(torch.where(route, best - e_q[idx, q], regret))
                routed.append(route.float())
            keep("gate_regret", torch.stack(gated).mean(dim=0))
            keep("gate_routed", torch.stack(routed).mean(dim=0))
    return {k: np.concatenate(v) for k, v in out.items()}


class Seat:
    """What the seat that made play `j` of a game saw, for any hand it might have held."""

    def __init__(self, game, j: int):
        plays = reconstruct_prior_plays(game.hands, game.decisions, j + 1)
        decl, (self.player, self.tile) = int(game.decl_id), plays[j]
        before = plays[:j]
        self.tokens, _ = tokenize_decision(game.hands, decl, game.decisions, j)
        self.voids = voids_feature_vector(before, decl, self.player)
        self.gone = np.zeros(N_DOMINOES + 1, dtype=bool)
        self.gone[[t for p, t in before if p == self.player]] = True
        self.follows = np.zeros(N_DOMINOES, dtype=bool)
        if j % 4:
            led = led_suit_for_lead_domino(plays[j - j % 4][1], decl)
            self.follows[:] = [can_follow(t, led, decl) for t in range(N_DOMINOES)]

    def rows(self, hands: np.ndarray) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """For [U, 7] sorted seven-tile hands: the net's tokens, the legal slots, the slot of the play made."""
        held = ~self.gone[hands]
        follow = held & self.follows[hands]
        legal = np.where(follow.any(axis=1, keepdims=True), follow, held)
        now = np.sort(np.where(held, hands, PAD_TOKEN), axis=1)
        tokens = self.tokens.repeat(len(hands), 1, 1)
        tokens[:, MINE, 0] = torch.from_numpy(now)
        return tokens, legal, (hands == self.tile).argmax(axis=1)


def hands_of(masks: np.ndarray) -> np.ndarray:
    """[U, 7]: the sorted tiles of seven-tile bitmasks."""
    return np.nonzero((masks[:, None] >> np.arange(N_DOMINOES)) & 1)[1].reshape(-1, 7)


@torch.no_grad()
def play_chances(model, is_voids: bool, seats: list[Seat], plays: np.ndarray, masks: np.ndarray, device: str) -> np.ndarray:
    """The student's chance of making play `plays[i]` holding `masks[i]`, mixed with a uniform choice."""
    hands, out = hands_of(masks), np.empty(len(masks))
    parts = [(np.flatnonzero(plays == j), seats[j]) for j in np.unique(plays)]
    order = np.concatenate([i for i, _ in parts])
    rows = [seat.rows(hands[i]) for i, seat in parts]
    tokens = torch.cat([r[0] for r in rows])
    voids = torch.cat([seat.voids.expand(len(i), -1) for i, seat in parts])
    legal, slot = np.concatenate([r[1] for r in rows]), np.concatenate([r[2] for r in rows])
    if not legal[np.arange(len(slot)), slot].all():
        raise ValueError("a stored world makes a play that was made illegal")
    for a in range(0, len(order), 8192):
        t, ok = tokens[a:a + 8192].to(device), torch.from_numpy(legal[a:a + 8192]).to(device)
        args = [t, t[:, :, 0] != PAD_TOKEN, torch.zeros(len(t), N_DOMINOES, N_SEATS, device=device)]
        logits = (model(*args, voids[a:a + 8192].to(device)) if is_voids else model(*args))["pi_me_logits"]
        p = torch.softmax(logits.masked_fill(~ok, -1e9), dim=-1).cpu().numpy().astype(float)
        n, s = legal[a:a + 8192].sum(axis=1), slot[a:a + 8192]
        out[order[a:a + 8192]] = (1 - READER_MIX) * p[np.arange(len(s)), s] + READER_MIX / n
    return out


def score_reader(adapter: str, ds: JointWorldFullDataset, device: str) -> dict[str, np.ndarray]:
    """Hidden dominoes named by worlds weighted by how the student would have played their hands."""
    model, is_voids = load_student(adapter, device)
    rng, bit = np.random.default_rng(42), 1 << np.arange(N_DOMINOES + 1, dtype=np.int64)
    bit[N_DOMINOES] = 0
    named, ess = np.empty(len(ds)), np.empty(len(ds))
    for g, game in enumerate(ds.games):
        seats = [Seat(game, j) for j in range(len(game.decisions))]
        at, keys, picks = {}, [], []
        for i in np.flatnonzero([gi == g for gi, _ in ds.index]):
            d = ds.index[i][1]
            wh = game.decisions[d].world_hands.numpy().astype(np.int64)
            wh = wh[rng.choice(len(wh), min(READER_WORLDS, len(wh)), replace=False)]
            wh = np.where((wh >= 0) & (wh < N_DOMINOES), wh, N_DOMINOES)
            viewer, left = int(game.decisions[d].player), bit[wh].sum(axis=2)
            for j in range(d):
                if seats[j].player == viewer:
                    continue  # a seat's own play tells it nothing new
                gone = sum(int(bit[seats[k].tile]) for k in range(d) if seats[k].player == seats[j].player)
                keys.append((np.int64(j) << N_DOMINOES) | left[:, (seats[j].player - viewer - 1) % 4] | gone)
                picks.append(i)
            at[i] = wh
        uniq, back = np.unique(np.concatenate(keys), return_inverse=True)
        logp = np.log(play_chances(model, is_voids, seats, uniq >> N_DOMINOES, uniq & ((1 << N_DOMINOES) - 1), device))[back]
        ends = np.cumsum([len(k) for k in keys])
        total = {i: np.zeros(len(wh)) for i, wh in at.items()}
        for i, a, b in zip(picks, ends - [len(k) for k in keys], ends):
            total[i] += logp[a:b]
        for i, wh in at.items():
            w = np.exp(total[i] - total[i].max())
            w /= w.sum()
            item = ds[i]
            guess = seat_counts(torch.from_numpy(wh), torch.from_numpy(w)).argmax(dim=-1)
            named[i] = int(((guess == item["belief_target"]) & item["belief_mask"].bool()).sum())
            ess[i] = 1 / (w**2).sum() / len(w)
    return {"plays": named, "ess": ess}


def interval(num: np.ndarray, den: np.ndarray, deal: np.ndarray, draws: int = 10_000) -> tuple[float, float, float]:
    """Ratio of sums, with a 95% interval from resampling whole deals."""
    _, c = np.unique(deal, return_inverse=True)
    n, d = np.bincount(c, num), np.bincount(c, den)
    pick = np.random.default_rng(42).integers(0, len(n), (draws, len(n)))
    boot = n[pick].sum(1) / d[pick].sum(1)
    return (n.sum() / d.sum(), *np.quantile(boot, [0.025, 0.975]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", action="append", required=True, metavar="NAME=GLOB")
    ap.add_argument("--student", action="append", default=[], metavar="NAME=ADAPTER")
    ap.add_argument("--gate", default="", help="the student to score with the second-opinion gate")
    ap.add_argument("--reader", default="", metavar="ADAPTER", help="the student whose policy reads the plays")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help=".npz of every per-decision score")
    args = ap.parse_args()

    save: dict[str, np.ndarray] = {}
    for spec in args.deck:
        deck, pattern = spec.split("=", 1)
        files = sorted(glob(str(Path(pattern).expanduser())))
        if not files:
            raise FileNotFoundError(pattern)
        ds = JointWorldFullDataset(files, seed=42)
        # A deal can appear under several declarations; the deal is what we resample.
        deals = {}
        deal = np.array([deals.setdefault(tuple(map(tuple, np.asarray(ds.games[g].hands).tolist())), len(deals))
                         for g, _ in ds.index])
        save |= {f"{deck}/deal": deal, f"{deck}/decision": np.array([d for _, d in ds.index]),
                 f"{deck}/game": np.array([g for g, _ in ds.index])}
        worlds = score_worlds(ds)
        save |= {f"{deck}/worlds/{k}": v for k, v in worlds.items()}
        print(f"\n=== {deck}: {len(files)} files, {len(ds.games)} games, {len(deals)} deals, {len(ds)} decisions, "
              f"{int(worlds['hidden'].sum()):,} hidden dominoes")

        def show(name: str, num: np.ndarray, den: np.ndarray, scale: float = 100.0, unit: str = "%") -> None:
            m, lo, hi = (scale * x for x in interval(num, den, deal))
            print(f"  {name:<44s} {m:8.3f}{unit} [{lo:.3f}, {hi:.3f}]")

        one, hidden = np.ones(len(ds)), worlds["hidden"]
        show("named by the rules only", worlds["rules"], hidden)
        if not np.isnan(worlds["plays"]).any():
            show("named by the last four plays too", worlds["plays"], hidden)
            show("  plays minus rules, points", worlds["plays"] - worlds["rules"], hidden, unit="")
            print(f"  {'effective share of worlds, median':<44s} {100 * np.median(worlds['ess']):8.1f}%")
        if args.reader:
            r = score_reader(args.reader, ds, args.device)
            save |= {f"{deck}/reader/{k}": v for k, v in r.items()}
            show("named by a reader of the plays", r["plays"], hidden)
            show("  reader minus rules, points", r["plays"] - worlds["rules"], hidden, unit="")
            print(f"  {'effective share of worlds, median':<44s} {100 * np.median(r['ess']):8.1f}%")
        print(" the teacher, scored on the move it made")
        show("match", worlds["teacher_match"], one)
        show("regret, points", worlds["teacher_regret"], one, scale=1.0, unit="")
        for s in args.student:
            name, adapter = s.split("=", 1)
            r = score_student(adapter, ds, args.device, gate=name == args.gate)
            save |= {f"{deck}/{name}/{k}": v for k, v in r.items()}
            print(f" {name}")
            show("match", r["match"], one)
            show("regret, points", r["regret"], one, scale=1.0, unit="")
            show("near-tie (under 0.5)", r["regret"] < 0.5, one)
            show("share of regret in misses of 8 or more", np.where(r["regret"] >= 8, r["regret"], 0), r["regret"])
            show("belief head names", r["belief"], hidden)
            show("  belief minus rules-only, points", r["belief"] - worlds["rules"], hidden, unit="")
            if "gate_regret" in r:
                show("regret with the gate, points", r["gate_regret"], one, scale=1.0, unit="")
                show("  what the gate saves, points", r["regret"] - r["gate_regret"], one, scale=1.0, unit="")
                show("  decisions it changes", r["gate_routed"], one)
        sys.stdout.flush()
    np.savez_compressed(args.out, **save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
