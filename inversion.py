"""Check of x + E B(x) = E X * U(x), and recovery of the law of the cycle length X from the curve G(x) = E B(x) alone.
Here X is uniform on (0.6, 1.4). Also the recovery from the mean atom number alone, for the affine growth law v(n) = n."""
import numpy as np

h, X = 1e-3, 2.0
x = np.arange(0, X + h / 2, h); n = len(x)
F = np.clip((x - 0.6) / 0.8, 0, 1)
dF = np.diff(F, prepend=0.0)
tail = np.where(x < 0.6, 1 - x, np.where(x < 1.4, np.clip(1.4 - x, 0, None)**2 / 1.6, 0.0))   # E (X - x)_+

G = np.zeros(n)
for i in range(n):                              # renewal equation G = E(X-x)_+ + F * G
    G[i] = tail[i] + np.dot(dF[1:i + 1], G[i - 1::-1][:i]) if i else tail[0]

# Monte Carlo, independent of the renewal equation
rng = np.random.default_rng(3)
S = np.cumsum(rng.uniform(0.6, 1.4, (200000, 5)), axis=1)
for t in (0.3, 0.9, 1.7):
    k = np.argmax(S > t, axis=1)
    B = S[np.arange(len(S)), k] - t; U = 1 + k.mean()
    assert abs(t+B.mean()-U) < 0.01
    print(f"x={t}: x + E B = {t + B.mean():.4f}, E X * U = {U:.4f}, grid E B = {np.interp(t, x, G):.4f}, simulated {B.mean():.4f}")

U = (x + G) / G[0]                              # recovery: only G is used from here on
d = np.zeros(n)
for i in range(1, n):                           # U = 1 + dF * U
    d[i] = U[i] - 1 - np.dot(d[1:i], U[i - 1:0:-1])
print("largest error of the recovered distribution function:", np.max(np.abs(np.cumsum(d) - F)))
assert np.max(np.abs(np.cumsum(d) - F)) < 1e-3

# affine growth v(n) = n, threshold C = 1: here the mean atom number M(x) = E exp(-B(x)) is enough
tailM = np.where(x < 0.6, (np.exp(-(0.6 - x)) - np.exp(-(1.4 - x))) / 0.8, np.where(x < 1.4, (1 - np.exp(-np.clip(1.4 - x, 0, None))) / 0.8, 0.0))
M = np.zeros(n)
for i in range(n):                              # renewal equation M = E[exp(-(X-x)); X>x] + F * M
    M[i] = tailM[i] + np.dot(dF[1:i + 1], M[i - 1::-1][:i]) if i else tailM[0]
integral = np.r_[0, np.cumsum((M[1:] + M[:-1]) / 2) * h]
U = (1 - M + integral) / (1 - M[0])             # (C - M(0)) U = C - M + int_0^x E v(N)
d = np.zeros(n)
for i in range(1, n):
    d[i] = U[i] - 1 - np.dot(d[1:i], U[i - 1:0:-1])
print("v = n: largest error of the law recovered from the mean atom number:", np.max(np.abs(np.cumsum(d) - F)))
assert np.max(np.abs(np.cumsum(d) - F)) < 1e-3
for t in (0.9, 1.7):                            # the same mean, by simulation
    k = np.argmax(S > t, axis=1); B = S[np.arange(len(S)), k] - t
    print(f"x={t}: mean atom number, renewal equation {np.interp(t, x, M):.4f}, simulation {np.exp(-B).mean():.4f}")
