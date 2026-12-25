"""Random test of the convex order theorem: at a given mean, a fixed remnant gives the smallest E phi(N), for any growth law.
Growth laws are random step functions on [0,1] and remnant laws are random finite mixtures; closed-form integrals are evaluated in floating point.
For the equal means here the tests use phi(n) = max(n - k, 0) at 101 strikes."""
import numpy as np

rng = np.random.default_rng(2)
M = 200                                        # steps of the growth law
e = np.linspace(0, 1, M + 1)
ks = np.linspace(0, 1, 101)

def moments(r, inv_v, calls=True):
    """clock length, time integral of n, time integral of max(n-k,0), for one cycle starting at r."""
    a, b = np.maximum(e[:-1], r), np.maximum(e[1:], r)
    T = np.sum((b - a) * inv_v)
    I = np.sum((b * b - a * a) / 2 * inv_v)
    if not calls:
        return T, I
    J = ((np.clip(b[None, :] - ks[:, None], 0, None)**2 - np.clip(a[None, :] - ks[:, None], 0, None)**2) / 2) @ inv_v
    return T, I, J

worst = 0.0
for trial in range(400):
    inv_v = np.exp(rng.normal(0, rng.uniform(0, 2.5), M))
    n = rng.integers(2, 6); rs = rng.uniform(0, 0.97, n); q = rng.dirichlet(np.ones(n))
    T = I = J = 0
    for r, w in zip(rs, q):
        t, i, j = moments(r, inv_v); T += w * t; I += w * i; J = J + w * j
    mean, lo, hi = I / T, 0.0, 1 - 1e-12
    for _ in range(60):                        # fixed remnant with the same mean
        mid = (lo + hi) / 2; t, i = moments(mid, inv_v, calls=False)
        lo, hi = (mid, hi) if i / t < mean else (lo, mid)
    t, i, j = moments(lo, inv_v)
    worst = min(worst, np.min(J / T - j / t))
print("400 random models, smallest value of E(N-k)_+ minus its fixed-remnant value:", worst)
assert worst > -1e-10
