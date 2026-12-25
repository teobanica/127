"""Generate the ten scaled TikZ coordinate lists used in the paper.

BM/BZ/BP show the fixed-remnant spread for three growth laws.
SA/SB and MA/MB show the residual SD and mean for uniform cycle lengths.
DA/DB and GD show a signed density perturbation and a residual-mean difference.
"""
import sys
import numpy as np
import samemeans as sm
from extensions import uniform_moments

trapz = getattr(np, "trapezoid", None) or np.trapz

def pairs(pts, xs=1.0, ys=1.0, digits=2):
    return " ".join(f"({x * xs:.{digits}f},{y * ys:.{digits}f})" for x, y in pts)

def bound_curve(beta):
    """sd/mean against mean/C for a fixed remnant r and growth law v = n^beta."""
    out = []
    for r in np.linspace(0.02, 0.95, 400):
        x = np.linspace(r, 1, 4001); p = x**(-float(beta)); p /= trapz(p, x)
        m = trapz(x * p, x)
        if 0.65 <= m <= 0.95:
            out.append((m, np.sqrt(trapz((x - m)**2 * p, x)) / m))
    return out[::6]

def moments(c):
    """Residual mean and SD at the 161 delays x/d = 0, 0.05, ..., 8."""
    x = np.arange(161) / 20
    # Use decimal strings so the delays entering the high-precision sum
    # are exact multiples of 1/20 up to the working precision.
    m, sd = np.array([uniform_moments(c, f"{u:.2f}") for u in x]).T
    assert np.allclose([m[0], sd[0]], [1, c])
    return x, m, sd

def coordinates():
    """Return coordinates in the same centimetre scales as the TikZ figures."""
    out = {}
    for key, beta in (("BM", -1), ("BZ", 0), ("BP", 1)):
        out[key] = pairs([(m - 0.65, s) for m, s in bound_curve(beta)], 30, 12)
    for key, c in (("A", 0.1), ("B", 0.25)):
        x, m, sd = moments(c)
        out["S" + key] = pairs(zip(x, sd), 1.25, 8)
        out["M" + key] = pairs(zip(x, m), 1.25, 3.5)
    for key, lo, hi in (("DA", 0.0, 1.0), ("DB", 1.0, 4.0)):    # the perturbation delta, with its jump at 1
        t = np.linspace(lo + 1e-9, hi - 1e-9, int(20 * (hi - lo)) + 1)
        out[key] = pairs(zip(t, sm.delta(t)), 1.4, 1.2)
    N = 500
    x, G0 = sm.solve(0, N, lambda y: y); _, G1 = sm.solve(sm.eps, N, lambda y: y)
    out["GD"] = pairs(zip(x[::25], (G1 - G0)[::25]), 0.75, 110)
    return out

if __name__ == "__main__":
    for key, val in coordinates().items():
        print(key, val)
    for c in (0.1, 0.25):
        m, sd = uniform_moments(c, 8)
        print(f"c={c}, mean at x/d=8 {m:.9f}, SD {sd:.9f}, "
              f"limiting mean {(1 + c*c)/2:.9f}", file=sys.stderr)
