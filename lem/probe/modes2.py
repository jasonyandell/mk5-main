# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: CC0-1.0

"""Second gate. Run python -m lem.probe.modes2 SAMPLE.npz FIRST_GATE.json > result.json."""
import json
import sys

import numpy as np

from lem import handnet
from lem.probe import modes as M
from lem.probe.sample import Sample


def alternatives(raw, fit, mode, effects):
    """Join connected components of the reviewer's exclusive-input relation."""
    m = effects.shape[0]
    on = (raw[fit] > 0).astype(np.float32)
    co = on.T @ on
    rates = np.zeros((m, on.shape[1]))
    for k in np.unique(mode[fit]):
        rates[k] = on[mode[fit] == k].mean(0)
    group = np.arange(m)
    for a, b in zip(*np.where(np.triu(effects @ effects.T >= .7, 1))):
        left = (rates[a] > .95) & (rates[b] < .05)
        right = (rates[b] > .95) & (rates[a] < .05)
        if (co[np.ix_(left, right)] == 0).any():
            group[group == group[b]] = group[a]
    return np.unique(group, return_inverse=True)[1].ravel()


def memberships(raw, fit, mode, group):
    """Share rows matching multiple signatures. Fall back to nearest for ambiguous inputs."""
    on = raw > 0
    m = int(group.max()) + 1
    weights = np.zeros((len(mode), m))
    if m > 1:
        for k in np.unique(mode[fit]):
            inside = fit & (mode == k)
            outside = fit & (group[mode] != group[k])
            if not outside.any():
                continue
            signature = (on[inside].mean(0) > .95) & (on[outside].mean(0) < .05)
            weights[:, group[k]] = np.maximum(weights[:, group[k]], on[:, signature].any(1))
    empty = weights.sum(1) == 0
    weights[empty, group[mode[empty]]] = 1
    return weights / weights.sum(1, keepdims=True)


def grade(c):
    f, s = c.f, c.f.sample
    labels = M.merge(c.u_in[s], c.u_out[s], c.label, .7, .7)
    m = int(labels.max()) + 1
    mode = (c.u_in @ M.centroids(c.u_in[s], labels, m).T).argmax(1)
    effects = M.centroids(c.u_out[f.fit], mode[f.fit], m)
    group = alternatives(f.raw_in, f.fit, mode, effects)
    w = memberships(f.raw_in, f.fit, mode, group)
    g = ~f.fit
    damage = c.kl[g] @ w[g]
    if not damage.sum():
        return None
    share = damage / damage.sum()
    return dict(before=m, shares=share.tolist(), dominant=float(share.max()), effective=M.n_eff(share)), w


def score_pair(c, row, w):
    """Column order is immaterial. Match each live mode by its single-branch examples."""
    g = ~c.f.fit
    on = c.f.raw_in[:, :2] > 0
    key = on / on.sum(1, keepdims=True)
    truth = c.kl[g] @ key[g] / c.kl[g].sum()
    both = on.all(1)
    overlap = float(c.kl[g & both].sum() / c.kl[g].sum())
    live = np.flatnonzero(np.array(row["shares"]) >= M.LIVE_SHARE)
    row.update(key=truth.tolist(), overlap=overlap, passed=False)
    if len(live) != 2:
        return
    single = ~both
    mode = w[:, live].argmax(1)
    branches = [on[g & single & (mode == k)].sum(0).argmax() for k in range(2)]
    rng = np.random.default_rng(M.SEED)
    at = rng.permutation(np.flatnonzero(g))[:M.SEP_ROWS]
    s = c.f.sample
    sep = M.separation(c.u_out[s], mode[s], c.u_out[at], mode[at], 2, rng)
    row["separation"] = sep
    row["passed"] = bool(len(set(branches)) == 2 and sep and sep["auroc"] >= M.SEPARATION_BAR
                         and np.allclose(np.array(row["shares"])[live], truth[branches], atol=M.KEY_BAR, rtol=0))


def run(sample, excluded):
    B = handnet.second_controls(handnet.build())
    # Only KL is graded. Supply a constant regret table.
    q = np.zeros(sample.actions.shape)
    t = M.Table.of(B.compile(), sample, q)
    rules, pairs, twins = {}, {}, {}
    for j, u in enumerate(B.l1.values()):
        if u.name in excluded or u.kind not in ("bool", "calibration") or u.name == "second-seat":
            continue
        f = M.firings(t, 1, j)
        if f is None or not (f.out[f.fit] != f.without[f.fit]).any():
            continue
        c = M.cluster(f, t.T)
        result = grade(c)
        if result is None:
            continue
        row, w = result
        if u.kind == "bool":
            rules[u.name] = row
        elif u.name == "exclusive-shared":
            pairs[u.name] = row | {"passed": row["dominant"] >= M.DOMINANT_BAR}
        else:
            score_pair(c, row, w)
            pairs[u.name] = row
    for seed in (1, 2):
        twin = handnet.random_twin(B, seed)
        for name, reader in twin.l2.items():
            reader.out = B.l2[name].out
        table = M.Table.of(twin.compile(), sample, q)
        for j in range(10):
            f = M.firings(table, 1, j)
            result = grade(M.cluster(f, table.T)) if f is not None else None
            twins[f"{seed}/{j}"] = result[0] if result else None
    median = float(np.median([r["effective"] for r in rules.values()]))
    rate = float(np.mean([r["dominant"] >= M.DOMINANT_BAR for r in rules.values()]))
    passed = (median <= M.N_EFF_BAR and rate >= M.DOMINANT_RATE and len(pairs) == 4
              and all(r["passed"] for r in pairs.values()) and pairs["overlap-split"]["overlap"] > 0)
    return dict(T=t.T, passed=passed, median=median, rate=rate, pairs=pairs, twins=twins, rules=rules)


if __name__ == "__main__":
    with open(sys.argv[2]) as src:
        drawn = json.load(src)["drawn"]
    print(json.dumps(run(Sample(sys.argv[1]), drawn), indent=2, allow_nan=False))
