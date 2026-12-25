"""Spread and skewness. Random tests of comparison with the uniform law on [2m-C, C] in convex order, the two-sided
bound on the third central moment, and the minimal values of sd/mean for power growth laws with a fixed remnant."""
import numpy as np
rng = np.random.default_rng(7)
trapz = getattr(np, "trapezoid", None) or np.trapz

low = high = cx = 0.0
ks = np.linspace(0, 1, 101)
for trial in range(100000):
    n = rng.integers(1, 6)
    z = rng.uniform(1e-3, 1, n); q = rng.dirichlet(np.ones(n))   # C - N = U Z, with C = 1
    a = q @ z; S = q @ (z - a)**2; t = q @ (z - a)**3
    third = -(a * S + t) / 4
    high = max(high, third + S * S / (4 * a))
    low = max(low, -S / 4 * (1 - S / (1 - a)) - third)
    if trial < 5000:                                             # E max(N-k,0) >= the same for the uniform law
        k = 1 - ks[:, None]                                      # N > 1-k means C - N < k
        own = (np.where(k < z, k**2 / (2 * z), k - z / 2)) @ q
        uni = np.where(k[:, 0] < a, k[:, 0]**2 / (2 * a), k[:, 0] - a / 2)
        cx = max(cx, np.max(uni - own))
print("largest violation of the upper bound on E(N-m)^3:", high, "and of the lower bound:", low)
print("largest violation of the convex order with the uniform law:", cx)

assert max(low, high, cx) < 1e-12

z = np.array([0.3 - 0.2 / (1 - 0.3), 1.0]); q = np.array([1 - (0.3 - z[0]) / (1 - z[0]), (0.3 - z[0]) / (1 - z[0])])
a = q @ z; S = q @ (z - a)**2; t = q @ (z - a)**3
print("two point law attaining the lower bound, difference:", -(a * S + t) / 4 + S / 4 * (1 - S / (1 - a)))

assert abs(-(a*S+t)/4+S/4*(1-S/(1-a))) < 1e-12

def fixed(r, beta):  # fixed remnant r, growth v = n^beta, C = 1: mean and variance
    x = np.linspace(r, 1, 20001); p = x**(-beta); p /= trapz(p, x)
    m = trapz(x * p, x); return m, trapz((x - m)**2 * p, x)
for beta in (-1, 0, 1, 2):
    lo, hi = 0.001, 0.999
    for _ in range(60):
        r = (lo + hi) / 2; lo, hi = (r, hi) if fixed(r, beta)[0] < 0.8 else (lo, r)
    assert abs(fixed(lo,beta)[0] - .8)<1e-10
    print(f"v = n^{beta:+d}: r/C = {lo:.3f}, sd/mean at m = 0.8 C is {np.sqrt(fixed(lo, beta)[1])/0.8:.4f}, uniform law gives {0.2/np.sqrt(3)/0.8:.4f}")
