import argparse
import dataclasses
import os
import pandas as pd
from audit.methods import AuditConfig
from audit.plotting import sweep_plot
from audit.runner import run_sim_setting, summarize

DEFAULT_POP = dict(m=24, n_prob=3, gap=0.15, base=0.15, imbalance=0.5, jitter=0.02)
DEFAULT_B = 4000

ALL = ["srs", "prop_strat", "equal_quota", "two_stage", "two_stage_random"]
TWO_STAGE_ONLY = ["equal_quota", "two_stage", "two_stage_random"]


def sweep(name, var, values, where, methods, a, extra_methods=()):
    methods = list(methods) + list(extra_methods)
    frames = []
    for v in values:
        pop, B, cfg = dict(DEFAULT_POP), DEFAULT_B, AuditConfig()
        if where == "pop":
            pop[var] = v
        elif where == "B":
            B = v
        else:
            cfg = dataclasses.replace(cfg, **{var: v})
        df = run_sim_setting(dict(pop=pop, B=B, cfg=cfg), a.reps, a.seed, methods, a.jobs)
        df[var] = v
        frames.append(df)
        print(f"  {name}: {var}={v}", flush=True)
    return pd.concat(frames), var


def save(df, var, name, title, out, by=None, log_x=False):
    by = by or [var]
    df.to_csv(f"{out}/{name}_raw.csv", index=False)
    summ = summarize(df, by)
    summ.to_csv(f"{out}/{name}.csv", index=False)
    if len(by) == 1:
        sweep_plot(summ, var, f"{out}/{name}.png", title, log_x)
    else:
        for budget, data in summ.groupby("B"):
            sweep_plot(data, var, f"{out}/{name}_B{budget}.png", f"{var} sensitivity (B={budget})")


def grid(name, var, values, a, budgets):
    frames = []
    for B in budgets:
        for v in values:
            cfg = dataclasses.replace(AuditConfig(), **{var: v})
            df = run_sim_setting(dict(pop=dict(DEFAULT_POP), B=B, cfg=cfg), a.reps, a.seed,
                                 TWO_STAGE_ONLY, a.jobs)
            df[var], df["B"] = v, B
            frames.append(df)
            print(f"  {name}: B={B} {var}={v}", flush=True)
    return pd.concat(frames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/sim")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if "A" in a.only:
        df, var = sweep("A", "n_prob", [1, 2, 3, 6, 12], "pop", ALL, a, ["uncertain_first"])
        save(df, var, "expA_n_problematic",
             "Experiment A: number of groups with elevated error rates (m=24)", a.out)

    if "B" in a.only:
        df, var = sweep("B", "gap", [0.08, 0.10, 0.15, 0.20, 0.25], "pop", ALL, a, ["uncertain_first"])
        save(df, var, "expB_gap", "Experiment B: error gap above base rate", a.out)

    if "C" in a.only:
        df, var = sweep("C1", "B", [1000, 2000, 4000, 8000, 16000], "B", ALL, a, ["uncertain_first"])
        save(df, var, "expC1_budget", "Experiment C: annotation budget", a.out, log_x=True)

        df, var = sweep("C2", "imbalance", [0.0, 0.5, 1.0, 1.5], "pop", ALL, a)
        save(df, var, "expC2_imbalance", "Experiment C: group-size imbalance", a.out)

        budgets = [2000, 4000, 8000]
        df = grid("C3", "stage1_share", [0.3, 0.5, 0.7], a, budgets)
        save(df, "stage1_share", "expC3_split", None, a.out, by=["B", "stage1_share"])

        df = grid("C4", "k_frac", [0.125, 0.25, 0.5], a, budgets)
        save(df, "k_frac", "expC4_k", None, a.out, by=["B", "k_frac"])
