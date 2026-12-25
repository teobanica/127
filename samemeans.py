"""Two different remnant laws, one smooth growth law, and the same mean number of atoms at every delay.
Cycle lengths X have atoms at 1 and 4 and a density on [0,4]; the second law adds eps*delta(t) to the density, where
delta(t) = Re E[exp(z(X-t)) ; X > t] and E exp(zX) = 1. The growth law is v(C - h(y)) = w(y), with h' = w.
The renewal equation D = T + law*D for D(x) = E h(B(x)) is solved for both laws, and the difference shrinks with the mesh."""
import numpy as np
from scipy.special import erf

rho = 0.2
a1, a4 = (1 - rho) * 5 / 6, (1 - rho) / 6                 # atoms of X at 1 and 4; uniform part rho/4 on [0,4]
mgf = lambda z: a1 * np.exp(z) + a4 * np.exp(4 * z) + rho / 4 * (np.exp(4 * z) - 1) / z
z = np.log(2) + 1j * np.pi
for _ in range(50):
    z -= (mgf(z) - 1) / ((mgf(z + 1e-6) - mgf(z - 1e-6)) / 2e-6)
assert abs(mgf(z) - 1) < 1e-10 and z.real > 0

g, gw = np.polynomial.legendre.leggauss(60)
def gauss(lo, hi):
    """nodes and weights on [lo,hi], lo and hi may be arrays"""
    m, r = (np.asarray(lo) + hi) / 2, (np.asarray(hi) - lo) / 2
    return m[..., None] + r[..., None] * g, r[..., None] * gw

surv = lambda u: (u < 1) * a1 + (u < 4) * a4 + rho * np.clip(1 - u / 4, 0, 1)
def kappa(t):                                             # int_0^t exp(-z(t-u)) P(X>u) du
    u1, w1 = gauss(0.0, np.minimum(t, 1.0)); u2, w2 = gauss(np.minimum(t, 1.0), t)
    return sum((w * surv(u) * np.exp(-z * (t[..., None] - u))).sum(-1) for u, w in ((u1, w1), (u2, w2)))

centres, sig, floor = np.array([0.75, 1.25, 2.0]), 0.12, 0.05
bump = lambda y, c: np.exp(-((y - c) / sig)**2 / 2)
nodes = [gauss(k / 2, (k + 1) / 2) for k in range(8)]
ts = np.concatenate([n for n, _ in nodes]); ws = np.concatenate([w for _, w in nodes])
K = kappa(ts)
I = [np.sum(ws * K * f) for f in [np.full_like(ts, floor)] + [bump(ts, c) for c in centres]]
rhs = -I[0] - I[3]
amp = np.linalg.solve([[I[1].real, I[2].real], [I[1].imag, I[2].imag]], [rhs.real, rhs.imag])
amp = np.r_[amp, 1.0]
assert amp.min() > 0, amp
w = lambda y: floor + sum(a * bump(y, c) for a, c in zip(amp, centres))
def h(y):
    y = np.clip(y, 0, 4)
    return floor * y + sum(a * sig * np.sqrt(np.pi / 2) * (erf((y - c) / sig / np.sqrt(2)) + erf(c / sig / np.sqrt(2))) for a, c in zip(amp, centres))

def delta(t):
    t = np.asarray(t, float)
    return ((t < 1) * a1 * np.exp(z * (1 - t)) + (t < 4) * (a4 * np.exp(z * (4 - t)) + rho / 4 * (np.exp(z * (4 - t)) - 1) / z)).real
fine = np.linspace(0, 4, 400001)
eps = 0.9 * rho / 4 / -delta(fine).min()

def solve(e, N, fun, X=8):
    """D(x) = E fun(B(x)) on the mesh x = (i+1/2)/N, density rho/4 + e*delta."""
    step = 1 / N
    x = (np.arange(X * N) + 0.5) * step
    dens = lambda s: (s < 4) * (rho / 4 + e * delta(s))
    T = (x < 1) * a1 * fun(1 - x) + (x < 4) * a4 * fun(4 - x)
    for lo, hi in ((np.minimum(x, 1), np.ones_like(x)), (np.clip(x, 1, 4), np.full_like(x, 4.0))):
        s, q = gauss(lo, hi)
        T = T + (q * dens(s) * fun(np.clip(s - x[:, None], 0, None))).sum(-1)
    s = np.arange(4 * N + 1) * step
    f = (dens(np.clip(s - 1e-9, 0, None)) + dens(s + 1e-9)) / 2        # average of the two limits at jumps
    f[-1] = (rho / 4 + e * delta(4 - 1e-9)) / 2
    head = step / 2 * dens(step / 4)
    D = np.zeros_like(x)
    for i in range(len(x)):
        j = min(i, 4 * N)
        v = T[i] + step * np.dot(f[1:j + 1], D[i - j:i][::-1])
        if i >= N: v += a1 * D[i - N]
        if i >= 4 * N: v += a4 * D[i - 4 * N]
        D[i] = v / (1 - head)
    return x, D

if __name__ == "__main__":
    print(f"z = {z:.6f}, bump heights {amp.round(5)}, C = h(4) = {float(h(4)):.6f}, eps = {eps:.5f}")
    print("cancellation |int kappa w| =", abs(np.sum(ws * K * w(ts))))
    pieces = [gauss(k, k + 1) for k in range(4)]
    mass = sum(np.sum(q * delta(t)) for t, q in pieces); first = sum(np.sum(q * t * delta(t)) for t, q in pieces)
    print(f"mass of delta = {mass:.1e}, first moment = {first:.5f}, delta(0) = {float(delta(0)):.5f}, smallest density = {(rho/4 + eps*delta(fine[:-1])).min():.5f}")
    assert abs(np.sum(ws*K*w(ts))) < 1e-11
    assert abs(mass) < 1e-11 and abs(first + (a1+4*a4+2*rho)*(1/z).real) < 1e-11
    # For 0<t<1 and 1<t<4, delta' = Re(-z*complex_tail) - rho/4.
    # The complex tail is bounded by 2. Compare the sampled minimum
    # with a derivative bound times the grid step, separately on each side.
    margin = (rho/4 + eps*delta(fine[:-1])).min()
    assert margin > eps*(2*abs(z)+rho/4)*(fine[1]-fine[0])
    previous = np.inf
    for N in (250, 500, 1000):
        x, D0 = solve(0, N, h); _, D1 = solve(eps, N, h)
        _, G0 = solve(0, N, lambda y: y); _, G1 = solve(eps, N, lambda y: y)
        print(f"N = {N:5d}: max difference of mean atom numbers {np.max(np.abs(D0 - D1)):.2e}, of mean times left {np.max(np.abs(G0 - G1)):.2e}")
        current = np.max(np.abs(D0-D1))
        assert current < 0.4*previous and np.max(np.abs(G0-G1)) > 0.01
        previous = current
    assert current < 1e-8
