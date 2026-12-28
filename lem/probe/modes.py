# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""How many jobs does a unit do? Count them by what drives it, and weigh them by what breaks
without it (wiki/topics/neurons-basis-for-lem.md, Steps 1 and 2).

A *firing* is a row on which the unit is on. Two exact profiles describe it:

- `u_in`: what each input adds to or takes from the unit's sum, |w · input|. Inputs are never
  negative, so an input's sign is its weight's sign: drivers and opposers already sit in
  separate columns. Weighted by TF-IDF over the unit's firings, then scaled to length 1.
- `u_out`: what changes downstream when the unit is set to 0. For layer 1, the shift of the
  layer-2 units that read it; for layer 2, the shift of the policy over the legal tiles.

Firings of the fit deals are clustered on `u_in` (cosine kNN graph, Leiden), and clusters
alike in *both* profiles are merged into *modes*. Each firing of the eval deals goes to the mode
nearest in `u_in`. A mode's weight is its share of the damage: the KL divergence between the
legal-move policy with and without the unit. `N_eff` = 1 / Σ share². *Reader separation* asks
whether `u_out` alone tells the modes apart (AUROC, one mode against the rest; 0.5 is chance).

`gate` runs it on units whose jobs we wrote ourselves (`lem.handnet.with_calibration`):

    python -u -m lem.probe modes SAMPLE.npz Q_DIR OUT.json
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from sknetwork.clustering import Leiden

from lem import handnet
from lem.probe.ablate import deal_split
from lem.probe.causal import MIN_ROWS
from lem.probe.fidelity import regret_at
from lem.probe.net import Activations, forward, picks

SEED = 20261227
K = 15
BANDS = (0, 50, 90, 99, 100)            # percentiles of the unit's active values
PER_BAND = 500
SEP_ROWS = 20_000                       # reader separation is scored on at most this many firings
SEP_MIN = 20                            # ... and on modes with at least this many of them
LIVE_SHARE = 0.02                       # a mode counts as found when it carries this much damage
GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
N_EFF_BAR, DOMINANT_BAR, DOMINANT_RATE, KEY_BAR, SEPARATION_BAR, NULL_BAR = 1.15, 0.90, 0.90, 0.10, 0.85, 0.05


# -- profiles

def input_profile(net, x: np.ndarray, a1: np.ndarray, layer: int, j: int) -> tuple[np.ndarray, np.ndarray]:
    """|contribution| of every input the unit reads, [n, f], and those inputs' indices. A last
    column, 1 only where no input is on, stands for the bias alone."""
    w, inputs = (net.w1[:, j], x) if layer == 1 else (net.w2[j], a1)
    read = np.flatnonzero(w)
    c = np.abs(inputs[:, read].astype(np.float32) * w[read].astype(np.float32))
    return np.column_stack([c, ~c.any(axis=1)]).astype(np.float32), read


def ablate(net, acts: Activations, rows: np.ndarray, layer: int, j: int) -> tuple[np.ndarray, np.ndarray | None]:
    """The tile scores at `rows` with unit j set to 0 (`causal.downstream`'s, from the stored activations),
    and for a layer-1 unit how far each layer-2 unit that reads it falls, [n, readers]."""
    if layer == 2:
        return acts.out[rows] - np.outer(acts.a2[rows, j], net.w3[:, j]), None
    read = np.flatnonzero(net.w2[:, j])
    z2 = acts.z2[rows][:, read] - np.outer(acts.a1[rows, j], net.w2[read, j])
    shift = acts.a2[rows][:, read] - np.maximum(z2 >> net.s2, 0)
    return acts.out[rows] - shift @ net.w3[:, read].T, shift.astype(np.float32)


def unit_length(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 0)


def idf(profile: np.ndarray, smooth: bool = True) -> np.ndarray:
    """Weight per input, higher for one seen in fewer firings. `smooth` leaves 1 on an input seen in
    every firing; plain idf gives it 0."""
    n, df = len(profile), (profile > 0).sum(axis=0)
    return (np.log((1 + n) / (1 + df)) + 1 if smooth else np.log(n / np.maximum(df, 1))).astype(np.float32)


# -- modes

def stratified(a: np.ndarray, rng, per_band: int = PER_BAND) -> np.ndarray:
    """Indices of up to `per_band` firings from each activation band; a 0/1 unit has one band and gets them all."""
    total = per_band * (len(BANDS) - 1)
    if len(np.unique(a)) == 1:
        return np.sort(rng.permutation(len(a))[:total])
    edges = np.percentile(a, BANDS[1:-1])
    band = np.searchsorted(edges, a, side="right")
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(band == b))[:per_band] for b in range(len(BANDS) - 1)]))


def communities(u: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Leiden communities of the cosine K-nearest-neighbour graph of unit-length rows. scikit-network's
    refinement draws from C's `rand` and ignores its own `random_state`, so the seed goes there."""
    n = len(u)
    if n <= 2:
        return np.zeros(n, np.int64)
    near = NearestNeighbors(n_neighbors=min(K + 1, n), metric="cosine", algorithm="brute").fit(u).kneighbors(u, return_distance=False)
    i, j = np.repeat(np.arange(n), near.shape[1]), near.ravel()
    w = np.einsum("ij,ij->i", u[i], u[j])
    keep = (i != j) & (w > 0)
    g = sparse.csr_matrix((w[keep].astype(np.float64), (i[keep], j[keep])), shape=(n, n))
    g = g.maximum(g.T)
    if not g.nnz:
        return np.arange(n)
    ctypes.CDLL(None).srand(ctypes.c_uint(seed))
    return Leiden().fit_predict(g).astype(np.int64)


def merge(u_in: np.ndarray, u_out: np.ndarray, label: np.ndarray, tau_in: float, tau_out: float) -> np.ndarray:
    """Join the two clusters most alike, among pairs whose centroids clear both cosines, until none do."""
    label = np.unique(label, return_inverse=True)[1]
    m = label.max() + 1
    s_in, s_out = (np.stack([u[label == c].sum(axis=0) for c in range(m)]) for u in (u_in, u_out))
    name = np.arange(m)
    while len(s_in) > 1:
        ci, co = (np.triu(unit_length(s) @ unit_length(s).T, 1) for s in (s_in, s_out))
        ok = np.triu((ci >= tau_in - 1e-6) & (co >= tau_out - 1e-6), 1)
        if not ok.any():
            break
        p, q = np.unravel_index(np.where(ok, ci + co, -np.inf).argmax(), ok.shape)
        for s in (s_in, s_out):
            s[p] += s[q]
        s_in, s_out = np.delete(s_in, q, 0), np.delete(s_out, q, 0)
        name = np.where(name == q, p, name)
        name -= name > q
    return name[label]


def centroids(u: np.ndarray, label: np.ndarray, m: int) -> np.ndarray:
    return unit_length(np.stack([u[label == c].sum(axis=0) for c in range(m)]))


# -- damage and its shares

def log_policy(out: np.ndarray, legal: np.ndarray, T: float) -> np.ndarray:
    """log softmax of the legal tiles' scores at temperature T; −inf on the rest."""
    s = np.where(legal, out / T, -np.inf)
    s -= s.max(axis=1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


def kl(lp: np.ndarray, lq: np.ndarray, legal: np.ndarray) -> np.ndarray:
    return np.maximum(np.where(legal, np.exp(lp) * (np.where(legal, lp, 0) - np.where(legal, lq, 0)), 0).sum(axis=1), 0)


def shares(damage: np.ndarray, mode: np.ndarray, m: int) -> np.ndarray | None:
    """Each mode's share of the damage; None when nothing broke."""
    s = np.bincount(mode, damage, m)
    return s / s.sum() if s.sum() > 0 else None


def n_eff(s: np.ndarray) -> float:
    return float(1 / (s ** 2).sum())


def temperature(out: np.ndarray, legal: np.ndarray) -> float:
    """One rule for every net: the median, over positions, of the spread (standard deviation) of the legal scores."""
    n = legal.sum(axis=1)
    mean = np.where(legal, out, 0).sum(axis=1) / n
    return float(np.median(np.sqrt((np.where(legal, out - mean[:, None], 0) ** 2).sum(axis=1) / n)))


# -- do the readers tell the modes apart?

def auroc(score: np.ndarray, pos: np.ndarray) -> float:
    r, n = rankdata(score), int(pos.sum())
    return float((r[pos].sum() - n * (n + 1) / 2) / (n * (len(pos) - n)))


def _separation(u_fit, fit_mode, u, mode, m) -> tuple[float, float] | None:
    here = [c for c in range(m) if (mode == c).sum() >= SEP_MIN and (fit_mode == c).any()]
    if len(here) < 2:
        return None
    score = np.round((u @ centroids(u_fit, fit_mode, m)[here].T).astype(np.float64), 5)      # equal profiles tie
    guess = np.array(here)[score.argmax(axis=1)]
    f1 = [2 * ((guess == c) & (mode == c)).sum() / ((guess == c).sum() + (mode == c).sum()) for c in here]
    return float(np.mean([auroc(score[:, i], mode == c) for i, c in enumerate(here)])), float(np.mean(f1))


def separation(u_fit: np.ndarray, fit_mode: np.ndarray, u: np.ndarray, mode: np.ndarray, m: int, rng, shuffles: int = 20) -> dict | None:
    """Mean one-against-rest AUROC and macro-F1 of telling modes by `u_out` alone, beside the same with
    the mode labels shuffled. Firings that change nothing downstream are left out: no reader saw them."""
    f, e = u_fit.any(axis=1), u.any(axis=1)
    u_fit, fit_mode, u, mode = u_fit[f], fit_mode[f], u[e], mode[e]
    real = _separation(u_fit, fit_mode, u, mode, m)
    if real is None:
        return None
    null = [_separation(u_fit, rng.permutation(fit_mode), u, rng.permutation(mode), m) for _ in range(shuffles)]
    a, f1 = np.array([v for v in null if v is not None]).T
    return {"auroc": real[0], "f1": real[1], "null_auroc": float(a.mean()),
            "null_auroc_hi": float(a.max()), "null_f1": float(f1.mean()), "rows": int(len(u))}


# -- one unit

@dataclass(frozen=True)
class Table:
    """A net over a sample, and what every unit is graded with."""
    net: object
    x: np.ndarray
    legal: np.ndarray
    actions: np.ndarray
    canon: np.ndarray
    qm: np.ndarray
    fit: np.ndarray         # [N] rows of the fit deals
    acts: Activations
    T: float
    pick: np.ndarray
    regret: np.ndarray

    @classmethod
    def of(cls, net, sample, qm: np.ndarray) -> "Table":
        x, legal, actions, canon, fit = sample.x, sample.legal, sample.actions, sample.canon(), deal_split(sample.deal)
        acts = forward(net, x)
        pick = picks(acts.out, actions, canon)
        return cls(net, x, legal, actions, canon, qm, fit, acts, temperature(acts.out[fit], legal[fit]), pick, regret_at(qm, actions, pick))


@dataclass(frozen=True)
class Firings:
    """Every firing of one unit: its profiles and what breaks without it."""
    rows: np.ndarray
    fit: np.ndarray
    sample: np.ndarray      # positions (into rows) of the firings that get clustered
    raw_in: np.ndarray
    read: np.ndarray
    shift: np.ndarray | None        # layer 1's u_out; layer 2's depends on T
    out: np.ndarray                 # tile scores with the unit
    without: np.ndarray             # ... and without it
    legal: np.ndarray
    flip: np.ndarray
    dregret: np.ndarray


def firings(t: Table, layer: int, j: int) -> Firings | None:
    a = (t.acts.a1 if layer == 1 else t.acts.a2)[:, j]
    rows = np.flatnonzero(a > 0)
    fit = t.fit[rows]
    if fit.sum() < MIN_ROWS or (~fit).sum() < MIN_ROWS:
        return None
    raw, read = input_profile(t.net, t.x[rows], t.acts.a1[rows], layer, j)
    without, shift = ablate(t.net, t.acts, rows, layer, j)
    pick = picks(without, t.actions[rows], t.canon[rows])
    at_fit = np.flatnonzero(fit)
    return Firings(rows, fit, at_fit[stratified(a[rows][at_fit], np.random.default_rng(SEED))], raw, read,
                   shift, t.acts.out[rows], without, t.legal[rows], pick != t.pick[rows],
                   regret_at(t.qm[rows], t.actions[rows], pick) - t.regret[rows])


@dataclass(frozen=True)
class Clustered:
    """One unit's firings at one temperature, clustered but not yet merged."""
    f: Firings
    u_in: np.ndarray
    u_out: np.ndarray
    kl: np.ndarray
    label: np.ndarray


def cluster(f: Firings, T: float, smooth: bool = True, seed: int = SEED) -> Clustered:
    lp, lq = log_policy(f.out, f.legal, T), log_policy(f.without, f.legal, T)
    shift = f.shift if f.shift is not None else (np.exp(lp) - np.exp(lq)).astype(np.float32)
    u_in = f.raw_in * idf(f.raw_in[f.fit], smooth)
    if not smooth:
        u_in[~u_in.any(axis=1), -1] = 1      # every input it has is in every firing: nothing left to tell it by
    u_in = unit_length(u_in)
    return Clustered(f, u_in, unit_length(shift), kl(lp, lq, f.legal), communities(u_in[f.sample], seed))


def count(c: Clustered, tau_in: float, tau_out: float, on_fit: bool = False, separate: bool = True) -> dict:
    """The unit's modes, graded on the eval deals (or, to settle thresholds, on the fit deals)."""
    f, s = c.f, c.f.sample
    label = merge(c.u_in[s], c.u_out[s], c.label, tau_in, tau_out)
    m = int(label.max()) + 1
    mode = (c.u_in @ centroids(c.u_in[s], label, m).T).argmax(axis=1)
    g = f.fit if on_fit else ~f.fit
    kl_share = shares(c.kl[g], mode[g], m)
    r = {"communities": int(c.label.max()) + 1, "modes": m, "firings": int(g.sum()), "kl_mean": float(c.kl[g].mean()),
         "flip_rate": float(f.flip[g].mean()), "mode": mode, "graded": g, "kl_share": kl_share}
    if kl_share is None:
        return r
    rng = np.random.default_rng(SEED)
    at = rng.permutation(np.flatnonzero(g))[:SEP_ROWS]
    return r | {"n_eff": n_eff(kl_share), "dominant": float(kl_share.max()), "live_modes": int((kl_share >= LIVE_SHARE).sum()),
                "firing_share": np.bincount(mode[g], minlength=m) / g.sum(),
                "flip_share": shares(f.flip[g].astype(float), mode[g], m),
                "regret_share": shares(np.maximum(f.dregret[g], 0), mode[g], m),
                "separation": separation(c.u_out[s], label, c.u_out[at], mode[at], m, rng) if separate else None}


# -- the calibration gate

def or_key(t: Table, f: Firings, damage: np.ndarray, g: np.ndarray) -> dict:
    """The unrelated OR's true shares: a firing's damage belongs to the branch that is on; where both
    are, they enter with equal weights, so each gets half."""
    x = t.x[f.rows]
    fives = x[:, handnet.f_ten(handnet.count_slots(5)[0][1])] > 0
    partner = x[:, handnet.f_winning("partner")] > 0
    both = damage[g & fives & partner].sum() / damage[g].sum()
    return {"partner": float(damage[g & partner].sum() / damage[g].sum() - both / 2),
            "fives": float(damage[g & fives].sum() / damage[g].sum() - both / 2), "both": float(both)}


def or_result(t: Table, c: Clustered, r: dict) -> dict:
    """Which modes are the partner branch and which the fives branch, and how far their shares sit from the key."""
    f, g = c.f, r["graded"]
    key = or_key(t, f, c.kl, g)
    col = {"partner": int(np.flatnonzero(f.read == handnet.f_winning("partner"))[0]),
           "fives": int(np.flatnonzero(f.read == handnet.f_ten(handnet.count_slots(5)[0][1]))[0])}
    found = {"partner": 0.0, "fives": 0.0}
    kinds = []
    for m in np.flatnonzero(r["kl_share"] >= LIVE_SHARE):
        on = {b: float((f.raw_in[g & (r["mode"] == m), i] > 0).mean()) for b, i in col.items()}
        kinds.append(max(on, key=on.get))
        found[kinds[-1]] += float(r["kl_share"][m])
    exact = sorted(kinds) == ["fives", "partner"]
    return {"key": key, "found": found, "exactly_two": exact,
            "ok": exact and all(abs(found[b] - key[b]) <= KEY_BAR for b in found)}


def controls(B) -> dict[str, tuple[str, int, int]]:
    """name -> (group, layer, j): every wired calibration unit, and every one-rule layer-1 unit some rule
    reads. Ten of the latter, drawn by seed among those alive that move some tile's score, are the gate's."""
    l1, l2 = list(B.l1), list(B.l2)
    out = {s["unit"]: (s["kind"], s["layer"], (l1 if s["layer"] == 1 else l2).index(s["unit"])) for s in handnet.CALIBRATION_SPECS}
    return out | {u.name: ("rule", 1, l1.index(u.name)) for u in B.l1.values() if u.kind == "bool"}


def verdict(rows: dict[str, dict], drawn: list[str]) -> dict:
    ones = [n for n, r in rows.items() if r["group"] == "graded"] + drawn
    ones = [n for n in ones if "n_eff" in rows[n]]         # a moved score can leave the legal policy as it was
    med = float(np.median([rows[n]["n_eff"] for n in ones]))
    rate = float(np.mean([rows[n]["dominant"] >= DOMINANT_BAR for n in ones]))
    split, shared = rows["cal-or-split"], rows["cal-or-shared"]
    s, h = split["separation"], shared["separation"]
    return {"one_job": med <= N_EFF_BAR and rate >= DOMINANT_RATE, "median_n_eff": med, "dominant_rate": rate,
            "or_shared": shared["or"]["ok"], "or_split": split["or"]["ok"],
            "split_separated": s is not None and s["auroc"] >= SEPARATION_BAR,
            "shared_at_null": h is not None and abs(h["auroc"] - h["null_auroc"]) <= NULL_BAR}


BARS = ("one_job", "or_shared", "or_split", "split_separated", "shared_at_null")


def _public(r: dict) -> dict:
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items() if k not in ("mode", "graded")}


def gate(sample, qm: np.ndarray, log=print) -> dict:
    """The controls, thresholds chosen on the fit deals, everything else on the eval deals."""
    B = handnet.with_calibration(handnet.build())
    t = Table.of(B.compile(), sample, qm)
    log(f"T = {t.T:.1f}; {int(t.fit.sum()):,} fit rows, {int((~t.fit).sum()):,} eval rows")
    units = controls(B)

    def matters(n: str) -> bool:
        f = firings(t, *units[n][1:])
        return f is not None and all((f.out[g] != f.without[g]).any() for g in (f.fit, ~f.fit))

    alive = sorted(n for n, (group, _, _) in units.items() if group == "rule" and matters(n))
    drawn = sorted(np.random.default_rng(SEED).choice(alive, 10, replace=False).tolist())
    log(f"{len(alive)} one-rule units alive and moving a score; drawn: {drawn}")
    named = [s["unit"] for s in handnet.CALIBRATION_SPECS] + drawn

    def graded(n: str, c: Clustered, tau: tuple[float, float], on_fit: bool = False) -> dict:
        r = count(c, *tau, on_fit=on_fit, separate=not on_fit or units[n][0].startswith("or-"))
        extra = {"or": or_result(t, c, r)} if units[n][0].startswith("or-") else {}
        return {"group": units[n][0], "layer": units[n][1]} | _public(r) | extra

    taus = [(i, o) for i in GRID for o in GRID]
    on_fit: dict = {tau: {} for tau in taus}
    for n in named:
        c = cluster(firings(t, *units[n][1:]), t.T)
        for tau in taus:
            on_fit[tau][n] = graded(n, c, tau, on_fit=True)
    sweep = []
    for tau in taus:
        v = verdict(on_fit[tau], drawn)
        sweep.append({"tau": tau, "bars": sum(v[b] for b in BARS)} | v)
        log(f"  fit deals, tau_in {tau[0]} tau_out {tau[1]}: {sweep[-1]['bars']} of 5; {v}")
    best = max(sweep, key=lambda s: (s["bars"], s["dominant_rate"], sum(s["tau"]), s["tau"]))["tau"]
    log(f"thresholds {best}")

    settings = {"T": (t.T, True), "T/2": (t.T / 2, True), "2T": (t.T * 2, True), "plain idf": (t.T, False),
                "seed 1": (t.T, True, 1), "seed 2": (t.T, True, 2), "seed 3": (t.T, True, 3)}
    rows: dict = {s: {} for s in settings}
    for n in named + [n for n in alive if n not in drawn]:
        f = firings(t, *units[n][1:])
        for s, how in settings.items():
            if s == "T" or n in named:
                rows[s][n] = graded(n, cluster(f, *how), best)
    verdicts = {s: verdict(r, drawn) for s, r in rows.items()}
    for s, v in verdicts.items():
        log(f"{s}: {v}")
    return {"T": t.T, "tau": best, "drawn": drawn, "alive": alive, "sweep": sweep,
            "passes": all(verdicts["T"][b] for b in BARS), "verdicts": verdicts, "units": rows}
