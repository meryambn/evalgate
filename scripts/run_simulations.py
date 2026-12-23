"""Monte Carlo study of regression gates: false alarms, power and cost.

    python scripts/run_simulations.py --reps 2000 --workers 16
"""

from __future__ import annotations

import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from evalgate.gate import GATES
from evalgate.simulate import ItemModel, calibrate_delta, simulate_runs

ROOT = Path(__file__).resolve().parents[1]
N_ITEMS = [50, 100, 200, 500, 1000]
KS = [1, 5, 20]
EFFECTS = [0.0, -0.01, -0.02, -0.05]
TAUS = [0.0, 1.0, 2.0]


def run_config(cfg: tuple) -> list[dict]:
    n, k, effect, tau, reps, delta = cfg
    rng = np.random.default_rng(abs(hash(cfg[:4])) % 2**32)
    rows = []
    for r in range(reps):
        base, cand = simulate_runs(n, k, effect, tau, rng, delta=delta)
        order = list(rng.permutation(sorted(base)))
        for name, gate in GATES.items():
            if name in ("sequential", "pseudo-replicated") and k == 1 and name == "pseudo-replicated":
                continue
            if name == "sequential" and k > 1:
                continue
            v = gate(base, cand, order=order, bootstrap=False, margin=0.02)
            rows.append(dict(n_items=n, k=k, effect=effect, tau=tau, rep=r, gate=name, block=v.block,
                             items_used=v.items_used))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    model = ItemModel()
    deltas = {(e, t): calibrate_delta(model, t, e) for e in EFFECTS for t in TAUS}
    cfgs = [(n, k, e, t, a.reps, deltas[(e, t)]) for n, k, e, t in itertools.product(N_ITEMS, KS, EFFECTS, TAUS)]
    with Pool(a.workers) as pool:
        rows = [r for part in pool.imap_unordered(run_config, cfgs) for r in part]
    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "simulations.csv.gz", index=False)
    s = df.groupby(["tau", "k", "effect", "n_items", "gate"]).agg(block_rate=("block", "mean"),
                                                                    items=("items_used", "mean")).reset_index()
    s.to_csv(ROOT / "results" / "simulation_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s[s.effect == 0].pivot_table(index=["tau", "k", "n_items"], columns="gate", values="block_rate").round(3))
