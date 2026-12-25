"""Stability of the inverse problem, on random lattice laws of the cycle length, where everything is exact.
G(x) = E B(x) = mu U(x) - x, and between lattice points the two curves G decrease with the same slope."""
import numpy as np
rng = np.random.default_rng(116)

def curve(P):
    u = np.zeros(len(P)); u[0] = 1
    for i in range(1, len(P)):
        u[i] = P[1:i + 1] @ u[i - 1::-1]
    return (P @ np.arange(len(P))) * np.cumsum(u) - np.arange(len(P))

m, worst_sup, worst_grid = 40, 0.0, 0.0
for trial in range(4000):
    P, P2 = [np.r_[0.0, rng.dirichlet(np.ones(m) * rng.uniform(0.03, 1))] for _ in range(2)]
    if trial % 2: P2 = (1 - 0.05) * P + 0.05 * P2          # close laws too
    G, G2 = curve(P), curve(P2); H, H2 = np.cumsum(P), np.cumsum(P2); mu = max(G[0], G2[0])
    worst_sup = max(worst_sup, np.max(np.abs(H - H2)) * mu / np.max(np.abs(G - G2)))
    spacing = int(rng.integers(1, 8)); pts = np.unique(np.r_[np.arange(0, m + 1, spacing), m])
    eps = np.max(np.abs(G - G2)[pts])
    W1 = np.sum(np.abs(H - H2)[:-1])
    worst_grid = max(worst_grid, W1 / (eps + 4 * m * (eps + 2 * spacing) / mu))
print(f"sup bound: largest value of mu |H1-H2| / |G1-G2| is {worst_sup:.3f}  (theorem: at most 4)")
print(f"grid bound: largest ratio of W1 to the bound is {worst_grid:.3f}  (theorem: at most 1)")
assert worst_sup <= 4 + 1e-10 and worst_grid <= 1 + 1e-10
