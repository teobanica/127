"""Random thresholds. Closed-form tests of the variance identity and of the least law for v = n^(1-p) with p >= 1,
and the two examples where there is no least law. A model is a finite list of pairs (R,C) with sampled weights q."""
import numpy as np
rng = np.random.default_rng(5)

def mean_call(R, C, p, k):
    """mean and E max(N-k,0) for density proportional to n^(p-1) on [R,C]; R, C arrays, k an array of strikes"""
    norm = (C**p - R**p) / p
    mean = (C**(p + 1) - R**(p + 1)) / (p + 1) / norm
    lo = np.clip(k[:, None], R, C)
    call = ((C**(p + 1) - lo**(p + 1)) / (p + 1) - k[:, None] * (C**p - lo**p) / p) / norm
    return mean, call

def mean_fixed(a, b, p):
    """Mean on [a,b] for v(n) = n^(1-p), avoiding cancellation as a tends to b."""
    if a >= b:
        return b
    u = np.log(a / b)
    return b * p / (p + 1) * np.expm1((p+1)*u) / np.expm1(p*u)

ks = np.linspace(0, 1, 201)
for p in (1, 1.5, 2, 3):
    worst = 0.0
    for trial in range(3000):
        m_ = rng.integers(2, 6)
        R, C = np.sort(rng.uniform(0, 1, (2, m_)), axis=0); q = rng.dirichlet(np.ones(m_))
        means, calls = mean_call(R, C, p, ks)
        m, B = q @ means, q @ C
        lo, hi = 0.0, B * (1 - 1e-12)
        for _ in range(60):
            a = (lo + hi) / 2
            lo, hi = (a, hi) if mean_fixed(a, B, p) < m else (lo, a)
        worst = min(worst, np.min(calls @ q - mean_call(np.array([lo]), np.array([B]), p, ks)[1][:, 0]))
    assert worst > -1e-10
    print(f"p = {p}: smallest value of E(N-k)_+ minus its value for the fixed pair: {worst:.1e}")

worst = 0.0
for trial in range(1000):                       # variance identity for v = 1
    m_ = rng.integers(2, 6)
    R, C = np.sort(rng.uniform(0, 1, (2, m_)), axis=0); q = rng.dirichlet(np.ones(m_))
    mean = q @ (R + C) / 2; var = q @ ((R * R + R * C + C * C) / 3) - mean**2
    V = lambda x: q @ x**2 - (q @ x)**2
    worst = max(worst, abs(var - ((q @ C - mean)**2 / 3 + V(C) / 4 + V(R + C / 2) / 3)))
print("variance identity, largest error:", worst)
assert worst < 1e-12

mu = lambda a, b: (b - a) / np.log(b / a)        # v(n) = n
print(f"v = n: K = 3, mixed mean {(mu(1,2) + mu(1,4))/2:.6f} < mean of the pair (1,3) {mu(1,3):.6f}")
m3, m4 = [(1.5 + b * b - 4) / (1 + 2 * (b - 2)) for b in (3, 4)]     # v = 1 below 2, 1/2 above 2
print(f"step: K = 3.5, mixed mean {(m3 + m4)/2:.6f} < mean of the pair (1,3.5) {(1.5 + 3.5**2 - 4)/(1 + 2*1.5):.6f}")
assert (mu(1,2)+mu(1,4))/2 < mu(1,3)
assert (m3+m4)/2 < (3.5**2-2.5)/(2*3.5-3)
