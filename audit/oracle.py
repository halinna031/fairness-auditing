import numpy as np


class Oracle:
    remaining = None

    def __init__(self, weights, rng):
        w = np.asarray(weights, dtype=float)
        self.weights = w / w.sum()
        self.m = len(w)
        self.rng = rng
        self.spent = 0

    def random_sample(self, n):
        return self.label(self.rng.multinomial(n, self.weights))

    def reference(self, n):
        x, got = self.random_sample(n)
        return int(x.sum()), int(got.sum())


class SimOracle(Oracle):
    def __init__(self, rates, weights, rng):
        super().__init__(weights, rng)
        self.rates = np.asarray(rates, dtype=float)

    def label(self, counts):
        counts = np.asarray(counts, dtype=int)
        self.spent += int(counts.sum())
        return self.rng.binomial(counts, self.rates), counts


class PoolOracle(Oracle):
    """Draws held-out error labels without replacement within each group."""

    def __init__(self, pools, rng):
        super().__init__([len(p) for p in pools], rng)
        self.pools = [rng.permutation(p) for p in pools]
        self.sizes = np.array([len(p) for p in pools])
        self.pos = np.zeros(self.m, dtype=int)

    @property
    def remaining(self):
        return self.sizes - self.pos

    def random_sample(self, n):
        n = min(n, int(self.remaining.sum()))
        if n == 0:
            return self.label(np.zeros(self.m, dtype=int))
        return self.label(self.rng.multivariate_hypergeometric(self.remaining, n))

    def label(self, counts):
        got = np.minimum(np.asarray(counts, dtype=int), self.remaining)
        x = np.zeros(self.m, dtype=int)
        for g in np.flatnonzero(got):
            end = self.pos[g] + got[g]
            x[g] = self.pools[g][self.pos[g]:end].sum()
            self.pos[g] = end
        self.spent += int(got.sum())
        return x, got


class SimSource:
    def __init__(self, rates, weights):
        self.rates = rates
        self.weights = weights

    def oracle(self, rng):
        return SimOracle(self.rates, self.weights, rng)


class PoolSource:
    def __init__(self, pools):
        self.pools = pools

    def oracle(self, rng):
        return PoolOracle(self.pools, rng)
