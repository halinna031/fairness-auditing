import numpy as np
from .metrics import true_problem


def group_weights(rng, m, imbalance):
    w = np.arange(1, m + 1, dtype=float) ** (-imbalance)
    rng.shuffle(w)
    return w / w.sum()


def build_population(rng, p):
    m = p.get("m", 24)
    base = p.get("base", 0.15)
    jitter = p.get("jitter", 0.02)
    delta = p.get("delta", 0.05)

    w = group_weights(rng, m, p.get("imbalance", 0.5))
    rates = base + rng.uniform(-jitter, jitter, m)

    idx = rng.choice(m, size=p.get("n_prob", 3), replace=False)
    rates[idx] = base + p.get("gap", 0.15)

    rates = np.clip(rates, 0.001, 0.999)

    return {
        "rates": rates,
        "weights": w,
        "truth": true_problem(rates, w, delta)
    }
