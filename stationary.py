"""Stationary law p = F/(v E X) of the growth-collapse cycles: simulation against the formula, and the two indistinguishable models."""
import numpy as np
rng = np.random.default_rng(1)
C, r = 1.0, 0.3
edges = np.linspace(0, C, 11); M = 400000

def time_histogram(R, tau, taui, s=200001):
    """Sample uniformly in time over many cycles. tau(n) is the growth time to n, taui its inverse."""
    T = tau(C) - tau(R); S = np.cumsum(T); t = rng.uniform(0, S[-1], s)
    k = np.searchsorted(S, t)
    N = taui(tau(R[k]) + t - (S[k] - T[k]))
    return np.histogram(N, edges, density=True)[0]

# model 1: linear growth, always the same remnant r
h1 = time_histogram(np.full(M, r), lambda n: n, lambda t: t)
# model 2: exponential growth, remnant equal to r with probability r/C, otherwise uniform on (r, C)
R = np.where(rng.random(M) < r / C, r, rng.uniform(r, C, M)); R = np.minimum(R, C - 1e-12)
h2 = time_histogram(R, np.log, np.exp)
exact = np.clip(edges[1:] - np.maximum(edges[:-1], r), 0, None) / (C - r) / np.diff(edges)
print("exact ", np.round(exact, 3)); print("linear", np.round(h1, 3)); print("expon.", np.round(h2, 3))
assert max(np.max(abs(h1-exact)), np.max(abs(h2-exact))) < 0.08
