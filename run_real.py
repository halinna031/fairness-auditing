import argparse
import os
import numpy as np
import pandas as pd
from audit.methods import AuditConfig, METHODS
from audit.metrics import true_problem
from audit.oracle import PoolSource
from audit.plotting import sweep_plot
from audit.realdata import LOADERS, error_pools
from audit.runner import run_real_setting, summarize

# (min group size in the held-out half, budgets)
DEFAULTS = {
    "acsincome": (300, [1000, 2000, 4000, 8000]),
    "adult": (150, [500, 1000, 2000, 4000]),
    "compas": (30, [200, 400, 800, 1200]),
    "synthetic": (150, [500, 1000, 2000, 4000]),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOADERS), default="acsincome")
    ap.add_argument("--path", default=None, help="local csv for adult / compas")
    ap.add_argument("--age-bins", action="store_true", help="add a 3-level age attribute to the groups")
    ap.add_argument("--min-size", type=int, default=None)
    ap.add_argument("--budgets", type=int, nargs="+", default=None)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", nargs="+", choices=list(METHODS),
                    default=["srs", "prop_strat", "equal_quota", "two_stage", "two_stage_random"])
    ap.add_argument("--out", default="results/real")
    a = ap.parse_args()

    min_size, budgets = DEFAULTS[a.dataset]
    min_size = a.min_size or min_size
    budgets = a.budgets or budgets
    os.makedirs(a.out, exist_ok=True)

    kw = {}
    if a.path:
        kw["path"] = a.path
    if a.age_bins:
        kw["age_bins"] = True
    X, y, groups = LOADERS[a.dataset](**kw)

    names, pools, overall = error_pools(X, y, groups, min_size=min_size, seed=a.seed)
    sizes = np.array([len(p) for p in pools])
    rates = np.array([p.mean() for p in pools])
    truth = true_problem(rates, sizes, a.delta)
    e_pop = rates @ (sizes / sizes.sum())

    ref = pd.DataFrame({"group": names, "n_heldout": sizes, "error_rate": rates,
                        "gap": rates - e_pop, "problematic": truth})
    ref.to_csv(f"{a.out}/{a.dataset}_reference_groups.csv", index=False)
    print(f"{len(names)} groups kept (min size {min_size}), retained-population error {e_pop:.3f}, "
          f"{truth.sum()} problematic at delta={a.delta}")
    print(f"Full held-out error: {overall:.3f}; retained rows: {sizes.sum()}")
    print(ref.sort_values("gap", ascending=False).to_string(index=False))

    cfg = AuditConfig(delta=a.delta)
    source = PoolSource(pools)
    frames = []
    for B in budgets:
        df = run_real_setting(source, truth, B, cfg, a.reps, a.seed, a.methods, a.jobs)
        df["B"] = B
        frames.append(df)
        print(f"  B={B} done", flush=True)
    raw = pd.concat(frames)
    raw.to_csv(f"{a.out}/{a.dataset}_raw.csv", index=False)
    summ = summarize(raw, ["B"])
    summ.to_csv(f"{a.out}/{a.dataset}.csv", index=False)
    sweep_plot(summ, "B", f"{a.out}/{a.dataset}.png",
               f"{a.dataset}: {len(names)} groups, {truth.sum()} problematic", log_x=True)
    print(summ.pivot_table(index="B", columns="method", values="recall").round(3))
    print(summ.pivot_table(index="B", columns="method", values="fwer").round(3))
