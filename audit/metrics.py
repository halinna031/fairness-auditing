import numpy as np

METRICS = ["recall", "fwer", "precision", "screen_recall", "select_precision", "confirm_power"]


def true_problem(rates, weights, delta, tol=1e-9):
    rates = np.asarray(rates, dtype=float)
    w = np.asarray(weights, dtype=float)
    e_pop = rates @ (w / w.sum())
    return rates - e_pop > delta + tol


def ratio(a, b):
    return a / b if b else np.nan


def score(detected, selected, truth):
    n_true = truth.sum()
    tp = (detected & truth).sum()
    out = {
        "recall": ratio(tp, n_true),
        "fwer": float((detected & ~truth).any()),
        "precision": ratio(tp, detected.sum()),
        "screen_recall": np.nan,
        "select_precision": np.nan,
        "confirm_power": np.nan,
    }
    if selected is not None:
        hit = (selected & truth).sum()
        out["screen_recall"] = ratio(hit, n_true)
        out["select_precision"] = ratio(hit, selected.sum())
        out["confirm_power"] = ratio(tp, hit)
    return out
