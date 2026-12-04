from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .methods import METHODS
from .metrics import METRICS, score
from .oracle import SimSource
from .simulate import build_population

METHOD_ID = {name: i for i, name in enumerate(METHODS)}


def evaluate(source, truth, B, cfg, methods, seed, rep):
    rows = []
    for name in methods:
        oracle = source.oracle(np.random.default_rng([seed, rep, METHOD_ID[name]]))
        res = METHODS[name](oracle, B, cfg)
        row = score(res.detected, res.selected, truth)
        row.update(method=name, rep=rep, spent=res.spent, n_true=int(truth.sum()), budget=B)
        rows.append(row)
    return rows


def sim_task(args):
    setting, seed, rep, methods = args
    pop = build_population(np.random.default_rng([seed, rep, 999]), setting["pop"])
    source = SimSource(pop["rates"], pop["weights"])
    return evaluate(source, pop["truth"], setting["B"], setting["cfg"], methods, seed, rep)


def real_task(args):
    return evaluate(*args)


def map_tasks(fn, tasks, jobs=1):
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            out = list(ex.map(fn, tasks, chunksize=max(1, len(tasks) // (4 * jobs))))
    else:
        out = [fn(t) for t in tasks]
    return pd.DataFrame([row for rows in out for row in rows])


def run_sim_setting(setting, reps, seed, methods, jobs=1):
    return map_tasks(sim_task, [(setting, seed, r, methods) for r in range(reps)], jobs)


def run_real_setting(source, truth, B, cfg, reps, seed, methods, jobs=1):
    return map_tasks(real_task, [(source, truth, B, cfg, methods, seed, r) for r in range(reps)], jobs)


def summarize(df, by):
    by = list(by) + ["method"]
    g = df.groupby(by, sort=False)
    cols = g[METRICS + ["spent", "n_true"]]
    out = cols.mean().join(cols.sem(), rsuffix="_se")
    out["reps"] = g.size()
    out["recall_reps"] = g["recall"].count()
    return out.reset_index()
