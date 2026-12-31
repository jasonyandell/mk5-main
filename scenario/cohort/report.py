"""Pair averages, 95% Student interval, cost. argv: directories of run.py outputs, one per arm."""
import glob, json, statistics as st, sys
for d in sys.argv[1:]:
    pairs, a, b, wins, n = {}, 0.0, 0.0, 0, 0
    na = nb = 0
    for f in sorted(glob.glob(d + "/*.json")):
        r = json.load(open(f))
        a += r["cost"]["a"]["seconds"]; b += r["cost"]["b"]["seconds"]
        na += r["cost"]["a"]["nodes"]; nb += r["cost"]["b"]["nodes"]
        for g in r["rows"]:
            m = g["marks_a"] - g["marks_b"]
            seats = pairs.setdefault((r["seed"], g["game_idx"]), {})
            assert g["a_team"] not in seats
            seats[g["a_team"]] = m
            wins += m > 0; n += 1
    assert all(len(p) == 2 for p in pairs.values())
    x = [(p[0] + p[1]) / 2 for p in pairs.values()]
    m, s = st.mean(x), st.stdev(x)
    h = 1.962 * s / len(x) ** 0.5
    print(f"{r['a']}  against {r['b']}\n  pairs {len(x)}  marks/game {m:+.3f} [{m-h:+.3f}, {m+h:+.3f}]  sd {s:.3f}"
          f"  games won {wins}/{n}  time ratio {a/b:.2f}  node ratio {na/nb:.2f}")
