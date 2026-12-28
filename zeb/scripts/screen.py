# SPDX-FileCopyrightText: Jason Yandell
# SPDX-License-Identifier: MIT

"""Resume the registered Zeb screen, one cpu-slot batch at a time."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from zeb.scripts.forecast_calibration import deal


def forecast(key):
    return deal(*key, minimum=0.5)


def run(path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows[row["decl"], row["seed"]] = row["pmake30"]
    with ThreadPoolExecutor(int(os.environ["MK5_CPU_SLOT_THREADS"])) as pool, path.open("a") as out:
        for start in range(80001, 100001, 500):
            keys = [(d, s) for s in range(start, start + 500) for d in (8, 10, 9)]
            missing = [key for key in keys if key not in rows]
            if not missing and start + 500 <= max(seed for _, seed in rows):
                continue
            for row in pool.map(forecast, missing):
                out.write(json.dumps(row) + "\n")
                out.flush()
                rows[row["decl"], row["seed"]] = row["pmake30"]
            counts = [sum(lo <= p < hi for (decl, _), p in rows.items() if decl == d)
                      for d in (8, 10, 9) for lo, hi in ((.6, .8), (.85, 2))]
            print(start + 499, counts, flush=True)
            if min(counts) >= 100:
                break


def report(path):
    """Print the registered cells for the common complete prefix."""
    import numpy as np
    from zeb.scripts.forecast_calibration import RESAMPLES, wilson

    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["decl"], row["seed"]
        assert key not in rows
        assert ("made" in row) == (row["pmake30"] >= .5)
        rows[key] = row
    end = 80001
    while all((d, end) in rows for d in (8, 10, 9)):
        end += 1
    print(f"Seeds 80001–{end - 1}, {end - 80001} per declaration.\n")
    print("|Rule|Forecast range|N|Mean forecast|Made (Wilson 95%)|Gap (bootstrap 95%)|")
    print("|---|---|---:|---:|---:|---:|")
    for d in (8, 10, 9):
        deals = [rows[d, s] for s in range(80001, end)]
        for lo, hi in ((.5, .6), (.6, .8), (.8, 1), (.8, .85), (.85, 1)):
            cell = [r for r in deals if lo <= r["pmake30"] and (hi == 1 or r["pmake30"] < hi)]
            label = f"[{lo},{hi}{']' if hi == 1 else ')'}"
            n = len(cell)
            if not n:
                print(f"|{d}|{label}|0|—|—|—|")
                continue
            p = np.array([r["pmake30"] for r in cell])
            y = np.array([r["made"] for r in cell])
            a, b = wilson(int(y.sum()), n)
            gap = p - y
            draws = np.random.default_rng(42).choice(gap, (RESAMPLES, n))
            c, e = np.percentile(draws.mean(axis=1), [2.5, 97.5])
            print(f"|{d}|{label}|{n}|{p.mean():.3f}|{y.mean():.3f} [{a:.3f}, {b:.3f}]|"
                  f"{gap.mean():+.3f} [{c:+.3f}, {e:+.3f}]|")


if __name__ == "__main__":
    action = {"report": report, "run": run}[sys.argv[1]]
    action(Path(sys.argv[-1]))
