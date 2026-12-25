"""Counts at a prescribed clock time: spread before and after the collapses dephase, and the small fluctuation limit
E exp(2 pi i k B(x)/d) = exp(-2 pi i k u - 2 pi^2 k^2 c^2 u) + O(c), with u = x/d, checked at u = round(0.05/c^2) + 0.3."""
import numpy as np
rng = np.random.default_rng(3)

def residual(c, u, paths):  # B(x)/d for cycle lengths d*(1 + c*xi), xi uniform with mean 0 and variance 1
    S = np.zeros(paths); B = np.full(paths, -1.0); todo = np.arange(paths)
    while len(todo):
        S[todo] += 1 + np.sqrt(3) * c * rng.uniform(-1, 1, len(todo))
        done = todo[S[todo] > u]; B[done] = S[done] - u; todo = todo[S[todo] <= u]
    assert np.all((B>0) & (B<=1+np.sqrt(3)*c+1e-12))
    return B

C, d = 7000.0, 4000.0
for c in (0.1, 0.25):
    print(f"c = {c}: sd of the loss {c*d:.0f}")
    for K in (0.25, 1, 2, 5, 10, 20):
        N = C - d * residual(c, K, 100000)
        print(f"  clock Q + {K:>5} d: mean {N.mean():.0f}, sd {N.std():.0f}")

t, theta = 0.05, 0.3
for c in (0.1, 0.05, 0.025):
    u = round(t / c**2) + theta
    B = np.concatenate([residual(c, u, 200000) for _ in range(5)])
    for k in (1, 2):
        got = np.mean(np.exp(2j * np.pi * k * B))
        limit = np.exp(-2j * np.pi * k * u - 2 * np.pi**2 * k**2 * c**2 * u)
        print(f"c = {c}, u = {u}, k = {k}: |simulation - formula| = {abs(got - limit):.4f}, |formula| = {abs(limit):.4f}")
