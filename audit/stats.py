import numpy as np
from scipy.stats import norm


def restricted_mle(x1, n1, x2, n2, delta, iters=50):
    # mle of p2 under p1 = p2 + delta; the score is decreasing so bisection works
    lo = np.zeros(x1.shape)
    hi = np.full(x1.shape, 1.0 - delta)
    for _ in range(iters):
        mid = (lo + hi) / 2
        s = (x1 / (mid + delta) - (n1 - x1) / (1 - mid - delta)
             + x2 / mid - (n2 - x2) / (1 - mid))
        lo = np.where(s > 0, mid, lo)
        hi = np.where(s > 0, hi, mid)
    return (lo + hi) / 2


def score_pvalues(x1, n1, x2, n2, delta):
    """One-sided score test of p1 - p2 <= delta. (x1, n1) group, (x2, n2) reference."""
    x1, n1, x2, n2 = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x1, n1, x2, n2)))
    q = restricted_mle(x1, n1, x2, n2, delta)
    p1 = q + delta
    n1c, n2c = np.maximum(n1, 1), np.maximum(n2, 1)
    var = p1 * (1 - p1) / n1c + q * (1 - q) / n2c
    z = (x1 / n1c - x2 / n2c - delta) / np.sqrt(np.maximum(var, 1e-12))
    return np.where((n1 > 0) & (n2 > 0), norm.sf(z), 1.0)


def holm(pvals, alpha=0.05):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    reject = np.zeros(m, dtype=bool)
    for rank, i in enumerate(np.argsort(p)):
        if p[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject
