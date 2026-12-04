import math
from dataclasses import dataclass
import numpy as np
from .stats import holm, score_pvalues


@dataclass
class AuditConfig:
    delta: float = 0.05
    alpha: float = 0.05
    ref_frac: float = 0.2
    stage1_share: float = 0.5  # share of the non-reference budget spent on screening
    k_frac: float = 0.25
    rounds: int = 4
    warm_frac: float = 0.5


@dataclass
class AuditResult:
    detected: np.ndarray
    selected: np.ndarray | None
    spent: int


def allocate(total, weights, capacity=None):
    """Split `total` labels across groups in proportion to weights (largest remainder)."""
    weights = np.asarray(weights, dtype=float)
    out = np.zeros(len(weights), dtype=int)
    if capacity is None:
        capacity = np.full(len(weights), total, dtype=int)
    total = min(total, int(np.sum(capacity)))

    while total > 0:
        room = capacity - out
        w = np.where(room > 0, weights, 0.0)
        if w.sum() == 0:
            w = (room > 0).astype(float)
        raw = total * w / w.sum()
        quota = np.floor(raw).astype(int)
        extra = np.argsort(-(raw - quota), kind="stable")[:total - quota.sum()]
        quota[extra] += 1
        step = np.minimum(quota, room)
        out += step
        total -= int(step.sum())
    return out


def split_budget(B, cfg):
    ref = int(round(cfg.ref_frac * B))
    s1 = int(round((B - ref) * cfg.stage1_share))
    return ref, s1, B - ref - s1


def test_groups(x, n, ref_x, ref_n, cfg, subset=None):
    idx = np.arange(len(x)) if subset is None else np.asarray(subset)
    p = score_pvalues(x[idx], n[idx], ref_x, ref_n, cfg.delta)
    detected = np.zeros(len(x), dtype=bool)
    detected[idx] = holm(p, cfg.alpha)
    return detected


def fixed_design(oracle, B, cfg, weights=None):
    ref_budget = split_budget(B, cfg)[0]
    rx, rn = oracle.reference(ref_budget)
    budget = B - ref_budget
    if weights is None:
        x, n = oracle.random_sample(budget)
    else:
        x, n = oracle.label(allocate(budget, weights, oracle.remaining))
    return AuditResult(test_groups(x, n, rx, rn, cfg), None, oracle.spent)


def simple_random(oracle, B, cfg):
    return fixed_design(oracle, B, cfg)


def proportional_stratified(oracle, B, cfg):
    return fixed_design(oracle, B, cfg, oracle.weights)


def equal_quota(oracle, B, cfg):
    return fixed_design(oracle, B, cfg, np.ones(oracle.m))


def shrunk(x, n):
    est = (x + 0.5) / (n + 1)
    return est, np.sqrt(est * (1 - est) / (n + 1))


def screen(oracle, budget, k, cfg):
    m = oracle.m
    if k == m:
        oracle.label(allocate(budget, np.ones(m), oracle.remaining))
        return np.arange(m)

    x, n = oracle.label(allocate(int(budget * cfg.warm_frac), np.ones(m), oracle.remaining))
    for r in range(cfg.rounds):
        round_budget = (budget - int(n.sum())) // (cfg.rounds - r)
        est, se = shrunk(x, n)
        order = np.argsort(-est)
        cutoff = (est[order[k - 1]] + est[order[k]]) / 2
        weights = np.exp(-0.5 * ((est - cutoff) / se) ** 2)
        dx, dn = oracle.label(allocate(round_budget, weights, oracle.remaining))
        x += dx
        n += dn
    est, _ = shrunk(x, n)
    return np.argsort(-est)[:k]


def two_stage(oracle, B, cfg, random_select=False):
    ref_budget, s1, s2 = split_budget(B, cfg)
    k = min(oracle.m, max(1, math.ceil(cfg.k_frac * oracle.m)))
    rx, rn = oracle.reference(ref_budget)
    chosen = screen(oracle, s1, k, cfg)
    if random_select:
        chosen = oracle.rng.choice(oracle.m, size=k, replace=False)

    remaining = oracle.remaining
    capacity = None if remaining is None else remaining[chosen]
    counts = np.zeros(oracle.m, dtype=int)
    counts[chosen] = allocate(s2, np.ones(k), capacity)
    x, n = oracle.label(counts)

    selected = np.zeros(oracle.m, dtype=bool)
    selected[chosen] = True
    return AuditResult(test_groups(x, n, rx, rn, cfg, subset=chosen), selected, oracle.spent)


def two_stage_random(oracle, B, cfg):
    return two_stage(oracle, B, cfg, random_select=True)


def uncertain_first(oracle, B, cfg):
    ref_budget = split_budget(B, cfg)[0]
    rest = B - ref_budget
    rx, rn = oracle.reference(ref_budget)
    ref_est = (rx + 0.5) / (rn + 1)
    ref_var = ref_est * (1 - ref_est) / (rn + 1)

    x, n = oracle.label(allocate(int(rest * cfg.warm_frac), np.ones(oracle.m), oracle.remaining))
    for r in range(cfg.rounds):
        round_budget = (rest - int(n.sum())) // (cfg.rounds - r)
        est, se = shrunk(x, n)
        z = (est - ref_est - cfg.delta) / np.sqrt(se ** 2 + ref_var)
        dx, dn = oracle.label(allocate(round_budget, np.exp(-0.5 * z ** 2), oracle.remaining))
        x += dx
        n += dn
    # the same adaptively collected labels are used for the test
    return AuditResult(test_groups(x, n, rx, rn, cfg), None, oracle.spent)


METHODS = {
    "srs": simple_random,
    "prop_strat": proportional_stratified,
    "equal_quota": equal_quota,
    "two_stage": two_stage,
    "two_stage_random": two_stage_random,
    "uncertain_first": uncertain_first,
}
