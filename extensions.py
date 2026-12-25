#!/usr/bin/env python3
"""Additional tests for Collapse remnants in an attractive strontium gas.

Use Python 3, NumPy, SciPy and mpmath. No manuscript files are read.
All random tests are seeded. The numerical results complement the proofs.
"""
from math import sqrt, exp, factorial, comb, log, pi
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, root
from scipy.special import expit
from scipy.signal import lfilter
import mpmath as mp
rng = np.random.default_rng(20261225)


def speed_and_skew():
    print("\nSpeed contrast assuming stationarity, m = 6000, sd = 540")
    for C in (7000, 7200, 7500):
        delta = C - 6000
        u = 540 / delta
        r = (sqrt(1 + u*u) - u)**2
        A = 1 + (3*r-1)/(1-r)**3
        b = delta*(1+r)/(2*r)
        # Piecewise-constant deficit density with upper piece A times higher
        raw = [b**k * (A+(1-A)*r**(k+1))/((k+1)*(A+(1-A)*r)) for k in (1, 2)]
        assert np.allclose([raw[0], sqrt(raw[1]-raw[0]**2)], [delta, 540])
        print("C %d   A %.8f   R %.4f   change %.4f" % (C,A,C-b,C-r*b))
    for _ in range(1000):
        z = rng.uniform(.01, 1, 6)
        p = rng.dirichlet(np.ones(6))
        a = p@z
        S = p@(z-a)**2
        d = 1 / (p@(1/z))
        T3 = -p@(z*(z-a)**2)/4
        assert -S*(1-S/(1-a))/4 - 1e-14 <= T3 <= -S**2/(4*(a-d)) + 1e-14
        b = S/(a-d)
        x,y = np.sort(np.roots([1,-a-b,b*d]))
        assert 0 < x < a < y < 1+1e-11
        assert abs(((y-a)/x+(a-x)/y)/(y-x) - 1/d) < 1e-8
    print("Rate-refined skew bound and equality supports: 1000 trials passed")


def intw(w,a,b,level=None):
    f = w if level is None else lambda x:(x-level)*w(x)
    return quad(f,a,b,epsabs=1e-13,epsrel=1e-12)[0]


def criterion():
    print("\nMean convexity and call Hessian")
    w = lambda x: 1 + exp(x-11)
    mu = lambda a,b:intw(w,a,b,0)/intw(w,a,b)
    trip = mu(0,15), (mu(1,14)+mu(1,16))/2, mu(1,15)
    print("Analytic failure: %.9f < %.9f < %.9f" % trip)
    assert trip[0] < trip[1] < trip[2]
    err = 0.
    for j in range(120):
        # Increasing w, with and without the universal comparison property
        a = rng.uniform(.2,.8)
        b = a+rng.uniform(.8,2.4)
        t = a+(b-a)*rng.uniform(.2,.8)
        c = rng.uniform(.2,4.0)
        if j%2:
            w = lambda x:exp(c*(x-b))
            q = c
        else:
            w = lambda x:(1+exp(c*(x-t)))/(1+exp(c*(b-t)))
            q = c*expit(c*(b-t))
        z, s = intw(w,a,b), intw(w,t,b)
        m = mu(a,b)
        k, l = w(b)/z,w(a)/z
        lam = intw(w,t,b,t)/intw(w,a,b,a)
        D = b-t-lam*(b-a)
        psi = 2*k+k*l*D/lam-(1-lam)/D
        # r is the average tail mass on [a,t] in count coordinates
        r = quad(lambda x:intw(w,x,b), a,t)[0]/(t-a)
        star = s*(2-s/r)
        left = brentq(lambda x:intw(w,x,b)-star,a,t,xtol=1e-14)
        short = 2/star - 1/(b-mu(left,b))
        assert psi <= short + 2e-10
        if j%2:
            assert short <= q + 2e-10
        da,db = rng.uniform(-.6,.6,2)
        dm = l*(m-a)*da+k*(b-m)*db
        H2 = l*lam*da**2+2*k*l*D*da*db+k*((q-2*k)*D+1-lam)*db**2
        def call(h):
            right = b+h*db
            aa = brentq(lambda x:mu(x,right)-m-h*dm,a-.1,a+.1,xtol=1e-14)
            return intw(w,t,right,t)/intw(w,aa,right)
        h = .0007
        fd = (-call(2*h)+16*call(h)-30*call(0)+16*call(-h)-call(-2*h))/(12*h*h)
        err = max(err,abs(H2-fd))
    print("120 shorter-interval tests passed. Maximum |Hessian - finite diff| %.2g" % err)
    assert err < 1e-6


@mp.workdps(65)
def uniform_moments(c, x):
    """Mean and SD of B(x) for unit mean uniform cycles with SD c.

    For lengths uniform on [a,a+d], the CDF of the j-th renewal time
    is sum_k (-1)^k binom(j,k) (x-ja-kd)_+^j / (j! d^j).
    Sum it and its integral to obtain U, iU. The precision is chosen for
    the plotted range 0 <= x <= 8 and the two values c=0.1 and c=0.25.
    """
    x,c = mp.mpf(str(x)),mp.mpf(str(c))
    a = 1-mp.sqrt(3)*c
    if not (x >= 0 and 0 < a < 1):
        raise ValueError("Require x >= 0 and 0 < c < 1/sqrt(3).")
    d = 2*(1-a)
    U, iU = mp.mpf(1),x
    for j in range(1, int(x/a)+1):
        for k in range(j+1):
            t = max(x-a*j-k*d,mp.mpf(0))
            fac = (-1)**k*comb(j,k)/(factorial(j)*d**j)
            U += fac*t**j
            iU += fac*t**(j+1)/(j+1)
    G = U-x
    G2 = (1+c*c)*U-2*iU+x*x
    return float(G),float(mp.sqrt(G2-G*G))


def phase():
    print("\nUniform cycle lengths, x/d = 8")
    for c in (.1,.25):
        print("c %.2f   E B %.9f   sd %.9f" % ((c,)+uniform_moments(c,8)))
    # Unit exponential law with conditional tail replaced by a two-point law
    z = np.array([2-sqrt(2),2+sqrt(2)])
    p = (4-z)/4
    assert np.allclose([p@z**i for i in range(4)], [1,1,2,6])
    print("Root observable for a nonsymmetric 2-point noise")
    xi,p = np.array([-.5,2.]),np.array([.8,.2])
    theta = 2*pi
    for c in [.04,.02,.01,.005]:
        times = 1+c*xi
        def residual(q):
            a = p@np.exp(complex(*q)*times)-1
            return [a.real,a.imag]
        solution = root(residual,[0,theta],tol=1e-12)
        q = complex(*solution.x)
        assert np.linalg.norm(residual(solution.x)) < 1e-11
        approx = 1j*theta+theta**2*c*c/2+1j*theta**3*(p@xi**3)*c**3/6
        # Integer ticks keep first passage strictly after x = 4.12,
        # even when this delay is itself a possible renewal epoch.
        ticks = np.rint(times*400).astype(int)
        assert np.allclose(times, ticks/400)
        def visit(t):
            if t > 1648:
                return np.exp(q*((t-1648)/400))
            return sum(prob*visit(t+h) for prob,h in zip(p,ticks))
        discrepancy = abs(visit(0)-np.exp(-q*4.12))
        print("c %.3f  root truncation / c^4 %.5g   stopped error %.2g" %
              (c,abs(q-approx)/c**4,discrepancy))
        assert discrepancy < 1e-10


def analytic_failure():
    """Use a genuinely positive smooth density; check the cone after smoothing."""
    from scipy.special import ndtr
    from scipy.integrate import solve_ivp
    print("\nAnalytic counterexample")
    z0 = log(4)+1j*pi
    widths = np.array([1.,2.,2.5])
    vectors = 1+z0*widths-np.exp(z0*widths)
    determinants = lambda v: np.imag(v.conj()*np.roll(v,-1))
    print("Atomic cyclic determinants",determinants(vectors))
    assert min(determinants(vectors)) > 0
    sigma = .012
    centers = np.array([1.,4.])
    weights = np.array([51.,1.])/52
    a,b = -centers/sigma,(4-centers)/sigma
    denominators = ndtr(b)-ndtr(a)
    def mgf(z):
        return weights@(np.exp(z*centers+.5*(sigma*z)**2) *
                         (ndtr(b-z*sigma)-ndtr(a-z*sigma))/denominators)
    def eq(pair):
        f = mgf(complex(*pair))-1
        return [f.real,f.imag]
    res = root(eq,[z0.real,z0.imag],tol=1e-12)
    z = complex(*res.x)
    assert abs(mgf(z)-1)<1e-12
    def rhs(t,state):
        survival = weights@((ndtr(b)-ndtr((t-centers)/sigma))/denominators)
        k = state[0]
        return np.r_[survival-z*k,k,k*expit(40*(t-4+widths))]
    ode = solve_ivp(rhs,(0,4),np.zeros(5,complex),rtol=1e-11,atol=2e-14,
                    method="DOP853",max_step=.008)
    assert ode.success
    end,base,*integrals = ode.y[:,-1]
    integrals = np.array(integrals)
    det = determinants(integrals)
    assert min(det)>0 and abs(end)<1e-10
    mat = np.vstack((integrals.real,integrals.imag))
    lam = np.linalg.lstsq(mat,[-base.real,-base.imag],rcond=None)[0]
    null = np.roll(det,-1)
    lam += null*max(0,max((.1-lam)/null))
    print("Smoothed root",z,"positive coefficients",lam)
    print("Scaled cyclic determinants",determinants(integrals*z*z*52))
    print("Cancellation",abs(base+lam@integrals))
    assert np.all(lam>0) and abs(base+lam@integrals)<1e-10
    # Existence of a positive perturbation is mathematical. The Gaussian minimum
    # may underflow in machine arithmetic and no sign claim rests on that minimum.


def stability():
    print("\nOptimal constant 4 on the time interval [0,6]")
    f = np.array([0.,1.,-1.,1.])
    d = np.convolve(f,[1.,-3.,3.,-1.])
    for eta in (.02,.01,.005,.001,.0001):
        p = np.r_[0.,np.ones(6)*eta/6]
        p[1] += 1-eta
        q = p+eta**2*d
        assert min(q)>=0 and abs((q-p)@np.arange(7))<1e-14
        denom = np.convolve(1-np.cumsum(p)[:-1],1-np.cumsum(q)[:-1])
        # First 7 coefficients give the exact trace difference on [0,6],
        # after division by the factor mu*eta**2.
        g = lfilter(f,denom,np.r_[1.,np.zeros(6)])
        ratio = max(abs(np.cumsum(d)))/max(abs(g))
        print("eta %.4g     ratio %.9f" % (eta,ratio))
        assert ratio<=4.0000001
    # Test the nonlinear increasing-speed theorem for a time-coordinate
    # derivative w(y)=1.5-y and T=1. Use discrete cycles and exact real arithmetic
    # formulas for conditional first-cycle rewards, evaluated in double precision.
    n = 30
    t = np.arange(n+1)/n
    h = lambda y:1.5*y-.5*y*y
    def traces(p):
        r = np.maximum(0,t[None,:]-t[:,None])
        return lfilter([1],np.r_[1.,-p[1:]],np.column_stack((h(r)@p,r@p)),axis=0)
    maxratio = 0.
    for _ in range(500):
        p,q = (np.r_[0.,rng.dirichlet(np.ones(n)*.15)] for _ in range(2))
        mu = max(p@t,q@t)
        # For 0 <= s < 1/n the residual satisfies B(j/n+s)=B(j/n)-s.
        # With this quadratic h, the difference in E h(B) is piecewise
        # affine, so both sides of each jump give the exact supremum.
        D,G = (traces(p)-traces(q)).T
        eps = max(max(abs(D)),max(abs(D[:-1]+G[:-1]/n)))
        bound = 4*eps/(.5*mu)
        maxratio = max(maxratio,max(abs(np.cumsum(p-q)))/bound)
    print("Largest increasing-speed ratio on lattice",maxratio)
    assert maxratio<1


if __name__ == "__main__":
    speed_and_skew()
    criterion()
    phase()
    analytic_failure()
    stability()
    print("\nAll checks passed.")
