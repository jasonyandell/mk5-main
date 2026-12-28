# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""The neuron-count curve, first form: how many neurons does the play need?

Keep a set S of hidden neurons (the rest are zeroed after their ReLU, in
either layer) and measure *fidelity*: the share of rows on which the
reduced net picks the same tile as the whole net. Greedy forward selection
on a fit slice adds the neuron that raises fidelity most; the curve is
reported on a disjoint eval slice. The *knee* is the smallest k whose eval
fidelity reaches `KNEE` of the whole net's (which is 1 by definition).

This is the feature-count curve of stage 4 in its cheapest form, with
"feature" meaning "neuron"; the chance baseline is the fidelity of the
empty set (bias-only play) and of k random neurons.

`band` asks the same question inside the units: how much of each unit's *weak*
firing can go? Every unit j gets its own cut τ_j, and its activations below τ_j
are set to 0, in both layers at once; the second layer is recomputed from the
cut first layer. Cuts are integers taken from the fit deals (a percentage of the
unit's largest activation, or a quantile of its active values) and graded on
other deals: how often the pick is unchanged, and how much the teacher's regret
rises. The *effective band* starts at the highest cut that keeps `KNEE` of the picks
and raises regret by at most `RISE`. The baseline drops the same share of each
unit's firings at random instead of the weakest.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lem.probe.fidelity import regret_at
from lem.probe.net import Activations, picks
from lem.probe.sample import Sample
from scenario.field import FieldNet

FIT = 20_000
EVAL = 20_000
KNEE = 0.95
SEED = 20261015
RISE = 0.05
MAX_PCT = (1, 2, 3, 5, 10, 20, 30, 50)                 # cut at this percentage of the unit's largest activation
ACTIVE_PCT = (2, 5, 10, 25, 50, 75, 90)                # cut at this percentile of the unit's active values
BOOT = 1000


def _pick_slots(out: np.ndarray, legal: np.ndarray) -> np.ndarray:
    masked = np.where(legal, out, np.iinfo(np.int64).min)
    return masked.argmax(axis=1)


def _out_with(net: FieldNet, a1: np.ndarray, keep1: np.ndarray, keep2: np.ndarray) -> np.ndarray:
    a1m = a1 * keep1
    a2 = np.maximum((a1m @ net.w2.T + net.b2) >> net.s2, 0) * keep2
    return a2 @ net.w3.T + net.b3


def fidelity(net: FieldNet, a1: np.ndarray, legal: np.ndarray, ref: np.ndarray, keep: np.ndarray) -> float:
    h1 = net.b1.shape[0]
    out = _out_with(net, a1, keep[:h1], keep[h1:])
    return float((_pick_slots(out, legal) == ref).mean())


def _step_candidates(net: FieldNet, a1: np.ndarray, legal: np.ndarray, ref: np.ndarray, keep: np.ndarray):
    """Fidelity of keep ∪ {j} for every j not kept, computed incrementally and
    exactly: layer-1 candidates add one rank-one term to the second layer's
    pre-activation, layer-2 candidates unmask one unit of the output's sum."""
    h1 = net.b1.shape[0]
    keep1, keep2 = keep[:h1], keep[h1:]
    z2_base = (a1 * keep1) @ net.w2.T + net.b2
    a2_base = np.maximum(z2_base >> net.s2, 0) * keep2
    out_base = a2_base @ net.w3.T + net.b3
    out = {}
    for j in range(h1):
        if keep[j]:
            continue
        z2 = z2_base + np.outer(a1[:, j], net.w2[:, j])
        a2 = np.maximum(z2 >> net.s2, 0) * keep2
        out[j] = float((_pick_slots(a2 @ net.w3.T + net.b3, legal) == ref).mean())
    for j in range(h1, h1 + net.b2.shape[0]):
        if keep[j]:
            continue
        u = j - h1
        a2u = np.maximum(z2_base[:, u] >> net.s2, 0)
        o = out_base + np.outer(a2u, net.w3[:, u])
        out[j] = float((_pick_slots(o, legal) == ref).mean())
    return out


def run(sample: Sample, acts: Activations, net: FieldNet, fit: int = FIT, eval_n: int = EVAL,
        log=print) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(sample)
    order = rng.permutation(n)
    fit = min(fit, n // 2)
    fit_rows, eval_rows = order[:fit], order[fit:fit + eval_n]
    legal = sample.legal
    ref = _pick_slots(acts.out, legal)
    h = net.b1.shape[0] + net.b2.shape[0]
    keep = np.zeros(h, np.int64)
    chosen: list[int] = []
    curve = []
    a1f, lf, rf = acts.a1[fit_rows], legal[fit_rows], ref[fit_rows]
    a1e, le, re_ = acts.a1[eval_rows], legal[eval_rows], ref[eval_rows]
    base_fit = fidelity(net, a1f, lf, rf, keep)
    base_eval = fidelity(net, a1e, le, re_, keep)
    curve.append({"k": 0, "neuron": None, "fit": base_fit, "eval": base_eval})
    log(f"  k=0 fit {base_fit:.3f} eval {base_eval:.3f}")
    knee = None
    for step in range(h):
        cands = _step_candidates(net, a1f, lf, rf, keep)
        best = max(cands, key=lambda j: (cands[j], -j))     # ties to the lowest neuron index
        best_f = cands[best]
        keep[best] = 1
        chosen.append(int(best))
        fe = fidelity(net, a1e, le, re_, keep)
        curve.append({"k": step + 1, "neuron": int(best), "fit": best_f, "eval": fe})
        if knee is None and fe >= KNEE:
            knee = step + 1
        if step % 8 == 0 or fe >= 0.999:
            log(f"  k={step + 1} add {best} fit {best_f:.3f} eval {fe:.3f}")
        if fe >= 0.999 and step >= 32:
            break
    # random-k baseline on the eval slice, five draws per k
    random_curve = []
    for k in (1, 2, 4, 8, 16, 32, 64, 96, 128, 192):
        if k > h:
            break
        fs = []
        for _ in range(5):
            rk = np.zeros(h, np.int64)
            rk[rng.choice(h, k, replace=False)] = 1
            fs.append(fidelity(net, a1e, le, re_, rk))
        random_curve.append({"k": k, "eval_mean": float(np.mean(fs)), "eval_min": float(np.min(fs)), "eval_max": float(np.max(fs))})
    return {"curve": curve, "random": random_curve, "knee": knee, "KNEE": KNEE, "fit_rows": int(fit),
            "eval_rows": int(len(eval_rows)), "order": chosen}


def max_cut(a: np.ndarray, pct: int) -> np.ndarray:
    """Per unit, the least integer at or above pct% of its largest activation: a < cut exactly when 100·a < pct·max."""
    return -(-pct * a.max(axis=0) // 100)


def active_cut(a: np.ndarray, pct: int) -> np.ndarray:
    """Per unit, the least value it took with at least pct% of its firings at or below it; 0 if it never fires."""
    return np.array([np.percentile(v[v > 0], pct, method="inverted_cdf") if (v > 0).any() else 0 for v in a.T], np.int64)


def _dot(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """a @ w.T for integers, through float64 (several times faster), exact while every partial sum is
    below 2^53; no input can take a field net's past 2^39."""
    return (a.astype(np.float64) @ w.T.astype(np.float64)).astype(np.int64)


def cut_out(net: FieldNet, a1: np.ndarray, cut1: np.ndarray, cut2: np.ndarray) -> np.ndarray:
    """Tile scores with every activation below its unit's cut set to 0, layer 2 recomputed from the cut layer 1."""
    a2 = np.maximum((_dot(a1 * (a1 >= cut1), net.w2) + net.b2) >> net.s2, 0)
    return _dot(a2 * (a2 >= cut2), net.w3) + net.b3


def random_out(net: FieldNet, a1: np.ndarray, p1: np.ndarray, p2: np.ndarray, rng) -> np.ndarray:
    """The baseline: every firing of unit j is dropped with probability p_j, whatever its strength."""
    a2 = np.maximum((_dot(a1 * (rng.random(a1.shape) >= p1), net.w2) + net.b2) >> net.s2, 0)
    return _dot(a2 * (rng.random(a2.shape) >= p2), net.w3) + net.b3


def deal_split(deal: np.ndarray, fit: float = 0.7) -> np.ndarray:
    """True on the rows of the fit deals; a deal is never on both sides."""
    ids = np.random.default_rng(SEED).permutation(np.unique(deal))
    return np.isin(deal, ids[:round(fit * len(ids))])


def _dropped(a: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Per unit, the share of its firings below its cut."""
    return ((a > 0) & (a < cut)).sum(axis=0) / np.maximum((a > 0).sum(axis=0), 1)


def band(sample: Sample, acts: Activations, net: FieldNet, qm: np.ndarray, log=print) -> dict:
    """The effective activation band of the whole net; `qm` is `fidelity.mover_q`."""
    fit = deal_split(sample.deal)
    ev = ~fit
    a1f, a2f, a1, a2 = acts.a1[fit], acts.a2[fit], acts.a1[ev], acts.a2[ev]
    actions, canon, qe = sample.actions[ev], sample.canon()[ev], qm[ev]
    ref = picks(acts.out[ev], actions, canon)
    base = regret_at(qe, actions, ref)
    assert not np.isnan(base).any(), "every eval row needs the teacher's q"
    _, row_deal = np.unique(sample.deal[ev], return_inverse=True)
    n_deals = int(row_deal.max()) + 1
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(n_deals, np.full(n_deals, 1 / n_deals), BOOT)

    def ratio(num: np.ndarray, den: np.ndarray) -> dict:
        n, d = (np.bincount(row_deal, v, n_deals) for v in (num, den))
        lo, hi = np.percentile((w @ n) / (w @ d), [2.5, 97.5])
        return {"mean": float(n.sum() / d.sum()), "lo": float(lo), "hi": float(hi)}

    def grade(out: np.ndarray) -> dict:
        pick = picks(out, actions, canon)
        return {"fidelity": ratio(pick == ref, np.ones(len(ref))),
                "rise": ratio(regret_at(qe, actions, pick) - base, base)}

    h1, h2 = a1.shape[1], a2.shape[1]
    none1, none2 = np.zeros(h1, np.int64), np.zeros(h2, np.int64)
    rows = []
    for kind, cut_of, levels in (("max", max_cut, MAX_PCT), ("active", active_cut, ACTIVE_PCT)):
        for pct in levels:
            c1, c2 = cut_of(a1f, pct), cut_of(a2f, pct)
            p1, p2 = _dropped(a1, c1), _dropped(a2, c2)
            both = np.concatenate([a1, a2], axis=1)
            weak = (both > 0) & (both < np.concatenate([c1, c2]))
            r = {"kind": kind, "pct": pct, "dropped_firings": float(weak.sum() / (both > 0).sum()),
                 "cut": grade(cut_out(net, a1, c1, c2)),
                 "layer1": grade(cut_out(net, a1, c1, none2)), "layer2": grade(cut_out(net, a1, none1, c2)),
                 "random": grade(random_out(net, a1, p1, p2, rng))}
            r["passes"] = r["cut"]["fidelity"]["mean"] >= KNEE and r["cut"]["rise"]["mean"] <= RISE
            rows.append(r)
            log(f"  {kind} {pct}%: dropped {r['dropped_firings']:.3f} of firings; same pick {r['cut']['fidelity']['mean']:.3f} "
                f"(random {r['random']['fidelity']['mean']:.3f}), regret {r['cut']['rise']['mean']:+.3f}"
                f"{' passes' if r['passes'] else ''}")
    return {"KNEE": KNEE, "RISE": RISE, "fit_rows": int(fit.sum()), "eval_rows": int(ev.sum()), "eval_deals": n_deals,
            "base_regret": float(base.mean()),
            "live": [int((a1f > 0).any(axis=0).sum()), int((a2f > 0).any(axis=0).sum())],
            "on_per_row": [float((a1 > 0).sum(axis=1).mean()), float((a2 > 0).sum(axis=1).mean())],
            "all_zeroed": grade(np.broadcast_to(net.b3, (len(a1), len(net.b3)))),
            "band": {k: max((r["pct"] for r in rows if r["kind"] == k and r["passes"]), default=None) for k in ("max", "active")},
            "rows": rows}


def write(result: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(result, indent=1))
