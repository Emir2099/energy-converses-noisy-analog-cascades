"""
Numerical verification of the candidate theorems (noise sigma = 1 unless stated; energies in units of sigma^2).

 L1  Lemma 1, one-hop lemma      TV(mu*N, nu*N) <= t (1 - 2Q(sqrt(E/t)/sigma)),  t = TV(mu,nu), E = avg energy
 T1  Theorem 1, chain converse     iterate F; product form  T_L = prod_l (1 - 2Q(sqrt(E_l/T_{l-1})))
                        => sum_l Q(sqrt(E_l/theta)) <= 0.5 ln(1/theta), theta = 1-2eps
 T2  Theorem 2, linear/affine relays      (a) 1/rho_L >= sum_l sigma_l^2/||m_l||^2,  (b) E_l >= ||m_l||^2 (1 + sum_{j<l} sigma_j^2/||m_j||^2)
                        => (equal sigma) E_tot >= sigma^2 L / ((1+Q^-1(eps)^-2)^(1/L) - 1), attained by scalar geometric schedule
 P2  hybrid design      E(R) = (L/R) [ sigma^2 R / ((1+u_R^-2)^(1/R) - 1) + e_c ],  R divides L, u_R = Q^-1(q_R)
"""
import numpy as np
from scipy.special import erfc
from scipy.stats import norm
from scipy.optimize import minimize

rng = np.random.default_rng(12345)
Q = lambda u: 0.5 * erfc(np.asarray(u) / np.sqrt(2))
Qinv = lambda p: norm.isf(p)


# ---------------------------------------------------------------- L1: one-hop lemma
def tv_after_noise(xs, a, b, sigma, ngrid=200001):
    lo, hi = xs.min() - 12 * sigma, xs.max() + 12 * sigma
    z = np.linspace(lo, hi, ngrid)
    dz = z[1] - z[0]
    diff = np.zeros_like(z)
    for x, ai, bi in zip(xs, a, b):
        diff += (ai - bi) * np.exp(-0.5 * ((z - x) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    return 0.5 * np.abs(diff).sum() * dz


worst = -1.0
viol = 0
n_tests = 400
for _ in range(n_tests):
    K = rng.integers(2, 7)
    xs = rng.normal(0, rng.choice([0.5, 1, 3, 8]), K)
    a = rng.dirichlet(np.ones(K) * rng.choice([0.2, 1, 5]))
    b = rng.dirichlet(np.ones(K) * rng.choice([0.2, 1, 5]))
    sigma = rng.choice([0.5, 1.0, 2.0])
    t = 0.5 * np.abs(a - b).sum()
    E = 0.5 * ((a + b) * xs**2).sum()
    if t < 1e-6 or E < 1e-9:
        continue
    bound = t * (1 - 2 * Q(np.sqrt(E / t) / sigma))
    tv = tv_after_noise(xs, a, b, sigma, ngrid=60001)
    worst = max(worst, tv - bound)
    if tv > bound + 1e-6:
        viol += 1
print(f"[L1] random pairs: {n_tests} tests, violations={viol}, max(TV-bound)={worst:.2e}")

# equality case: mu=(1-t)d0+t d_{+c}, nu=(1-t)d0+t d_{-c}
t, E, sigma = 0.7, 3.0, 1.0
c = np.sqrt(E / t)
tv = tv_after_noise(np.array([0.0, c, -c]), [1 - t, t, 0], [1 - t, 0, t], sigma)
print(f"[L1] extremal pair: TV={tv:.6f}  bound={t*(1-2*Q(c/sigma)):.6f}")


# ---------------------------------------------------------------- T1: chain
def iterate_F(Es, sigma=1.0, T0=1.0):
    T = T0
    for E in Es:
        T = T * (1 - 2 * Q(np.sqrt(E / T) / sigma))
    return T


def regen_tv(Es, sigma=1.0):
    # decode-and-forward with antipodal +-sqrt(E_l): hop bit error p_l=Q(sqrt(E_l)/sigma); TV = prod (1-2p_l)
    return np.prod([1 - 2 * Q(np.sqrt(E) / sigma) for E in Es])


# grid-based exact propagation for 1-D relays with K-cell piecewise-constant maps
YG = np.linspace(-14, 14, 2801)
DY = YG[1] - YG[0]
PHI = lambda d: np.exp(-0.5 * d**2) / np.sqrt(2 * np.pi)


def chain_tv(params, Es, L, K):
    """params: per hop l>=2: (K-1 sorted cut points, K output values); hop 1: encoder +-a asymmetric (x0,x1)."""
    idx = 0
    x0, x1 = params[idx], params[idx + 1]
    idx += 2
    # rescale encoder to energy E_1
    e = 0.5 * (x0**2 + x1**2)
    s = np.sqrt(Es[0] / max(e, 1e-12))
    x0, x1 = x0 * s, x1 * s
    p = [PHI(YG - x0), PHI(YG - x1)]
    for l in range(1, L):
        cuts = np.sort(params[idx: idx + K - 1])
        idx += K - 1
        vals = params[idx: idx + K]
        idx += K
        cell = np.searchsorted(cuts, YG)
        m = [np.bincount(cell, weights=pw * DY, minlength=K) for pw in p]
        en = 0.5 * sum((mw * vals**2).sum() for mw in m)
        vals = vals * np.sqrt(Es[l] / max(en, 1e-12))
        p = [sum(mw[k] * PHI(YG - vals[k]) for k in range(K)) for mw in m]
    return 0.5 * np.abs(p[0] - p[1]).sum() * DY


print("\n[T1] chain, 1-D numerically optimized relays (K=5 cells), sigma=1")
print("  L   E/hop   bound T_L   regen TV   best found TV   (found <= bound required)")
for L, E in [(2, 4.0), (3, 4.0), (3, 6.0), (4, 5.0)]:
    Es = [E] * L
    K = 5
    best = 0.0
    for trial in range(10):
        x = [1.0, -1.0]
        for l in range(1, L):
            x += list(np.sort(rng.normal(0, 1.5, K - 1))) + list(rng.normal(0, 2, K))
        x = np.array(x)
        f = lambda th: -chain_tv(th, Es, L, K)
        r = minimize(f, x, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-3, fatol=1e-7))
        best = max(best, -r.fun)
    print(f"  {L}   {E:4.1f}    {iterate_F(Es):.6f}   {regen_tv(Es):.6f}    {best:.6f}")

# violation sweep: random relays vs bound at many energies
viol = 0
for _ in range(300):
    L = rng.integers(2, 5)
    K = rng.integers(2, 6)
    Es = list(rng.uniform(0.5, 10, L))
    x = [rng.normal(), rng.normal()]
    for l in range(1, L):
        x += list(np.sort(rng.normal(0, 2, K - 1))) + list(rng.normal(0, 3, K))
    tv = chain_tv(np.array(x), Es, L, K)
    if tv > iterate_F(Es) + 1e-6:
        viol += 1
print(f"  random-relay sweep: 300 chains, violations of iterated-F bound = {viol}")

# necessary-condition form: sum Q(sqrt(E_l/theta)) <= 0.5 ln(1/theta)
print("\n[T1] consequence: sum_l Q(sqrt(E_l/theta)/sigma) <= 0.5 ln(1/theta); check on regenerative chains")
bad = 0
for _ in range(2000):
    L = rng.integers(1, 200)
    Es = rng.uniform(2, 40, L)
    tv = regen_tv(Es)
    eps = 0.5 * (1 - tv)             # achieved Bayes error
    if eps >= 0.5:
        continue
    theta = 1 - 2 * eps
    lhs = Q(np.sqrt(Es / theta)).sum()
    if lhs > 0.5 * np.log(1 / theta) + 1e-12:
        bad += 1
print(f"  violations={bad} (must be 0)")

# ---------------------------------------------------------------- scaling table
print("\n[Scaling] sigma=1, eps=0.01: total energy needed over L hops")
print("      L   converse(any relay)   regenerative   linear (exact opt)   lin/regen")
u_eps = Qinv(0.01)
for L in [1, 10, 100, 1000, 10**4, 10**6]:
    theta = 1 - 2 * 0.01
    # converse: L Q(sqrt(Ebar/theta)) <= 0.5 ln(1/theta)
    Ebar_c = theta * Qinv(0.5 * np.log(1 / theta) / L) ** 2
    # achievability: hop error p with (1-2p)^L = theta
    p = 0.5 * (1 - theta ** (1 / L))
    Ebar_a = Qinv(p) ** 2
    Elin = L / np.expm1(np.log1p(1.0 / u_eps**2) / L)   # exact linear-class optimum (Theorem 2)
    print(f"{L:7d}   {L*Ebar_c:16.1f}   {L*Ebar_a:12.1f}   {Elin:13.1f}   {Elin/(L*Ebar_a):8.1f}")

print("\n[Scaling] converse/achievability per-hop energy ratio -> 1 (eps=0.01):")
for L in [10, 1000, 10**6, 10**9]:
    theta = 0.98
    Ebar_c = theta * Qinv(0.5 * np.log(1 / theta) / L) ** 2
    p = 0.5 * (1 - theta ** (1 / L))
    Ebar_a = Qinv(p) ** 2
    print(f"  L={L:>10d}  ach/conv = {Ebar_a/Ebar_c:.4f}")

# ---------------------------------------------------------------- T2: linear relays (exact optimum incl. forwarded noise)
from scipy.optimize import brentq


def lin_opt_equal(L, rho, sig2=1.0):
    """exact minimum energy of the linear class, equal noise: sig2*L / ((1+1/rho)^(1/L) - 1)."""
    return sig2 * L / np.expm1(np.log1p(1.0 / rho) / L)


def lin_lb_hetero(sig2, rho):
    """min sum s_l/(e^{x_l}-1)  s.t. sum x_l = ln(1+1/rho)  (convex; KKT by bisection on the multiplier)."""
    sig2 = np.asarray(sig2, float)
    target = np.log1p(1.0 / rho)

    def xs_of(lam):
        out = []
        for s in sig2:
            f = lambda x: s * np.exp(x) / np.expm1(x) ** 2 - lam
            out.append(brentq(f, 1e-13, 80.0))
        return np.array(out)

    lo, hi = -40.0, 40.0                      # bisection on ln(lambda)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if xs_of(np.exp(mid)).sum() > target:
            lo = mid
        else:
            hi = mid
    x = xs_of(np.exp(0.5 * (lo + hi)))
    return float((sig2 / np.expm1(x)).sum())


print("\n[T2] random linear relays, exact energies E_l = |m_l|^2 + tr(A C A^T), heterogeneous sigma")
viol = 0
worst = 0.0
n_ok = 0
for _ in range(1500):
    L = int(rng.integers(1, 7))
    d = int(rng.integers(1, 5))
    m = rng.normal(size=d)
    sig2 = rng.uniform(0.2, 3, L)
    C = sig2[0] * np.eye(d)
    Etot = float(m @ m)
    for l in range(1, L):
        A = rng.normal(size=(d, d))
        if rng.random() < 0.25:
            A[:, int(rng.integers(0, d))] = 0
        m = A @ m
        Etot += float(m @ m) + float(np.trace(A @ C @ A.T))
        C = A @ C @ A.T + sig2[l] * np.eye(d)
    rho = float(m @ np.linalg.solve(C, m))
    if rho < 1e-9:
        continue
    lb = lin_lb_hetero(sig2, rho)
    n_ok += 1
    worst = max(worst, lb / Etot)
    if lb > Etot * (1 + 1e-7):
        viol += 1
print(f"  {n_ok} chains, violations of new bound={viol}, max bound/energy = {worst:.6f} (<=1 required)")

print("  old claim check (scalar identity relays, equal sigma): energy exceeds u^2 L^2 because noise is forwarded")
u2 = Qinv(0.01) ** 2
for L in [10, 1000]:
    m2 = L * u2
    Eid = L * m2 + L * (L - 1) / 2
    print(f"   L={L}: identity relays E={Eid:.1f}   u^2 L^2={u2*L*L:.1f}   exact optimum={lin_opt_equal(L,u2):.1f}")

print("  scalar geometric schedule attains the exact optimum (eps=0.01, sigma=1):")
c = 1.0 / u2
for L in [1, 2, 5, 10, 50, 100, 1000]:
    r = (1 + c) ** (np.arange(L + 1) / L)
    a = np.diff(r)
    mm = 1.0 / np.sqrt(a)
    Etot = mm[0] ** 2
    Cc = 1.0
    for l in range(1, L):
        A = mm[l] / mm[l - 1]
        Etot += mm[l] ** 2 + A * A * Cc
        Cc = A * A * Cc + 1.0
    rho = mm[-1] ** 2 / Cc
    print(f"   L={L:5d}  E_sched={Etot:12.3f}  E_formula={lin_opt_equal(L,u2):12.3f}  rho={rho:.5f}  u^2={u2:.5f}")
print(f"   asymptote L^2/ln(1+1/u^2) per L^2 = {1/np.log1p(1/u2):.4f}  (u^2 = {u2:.4f})")

# ---------------------------------------------------------------- closed form with positive part
print("\n[T1] positive-part fix for the closed form (L=1, eps=0.4):")
eps_, L_ = 0.4, 1
th = 1 - 2 * eps_
p_ = np.log(1 / th) / (2 * L_)
naive = th * Qinv(p_) ** 2
fixed = th * max(Qinv(p_), 0.0) ** 2
print(f"   p={p_:.3f}  naive bound={naive:.3f}  corrected={fixed:.3f}  one-hop achievable={Qinv(eps_)**2:.3f}")

# ---------------------------------------------------------------- P2: hybrid with exact segment energy
print("\n[P2] hybrid: R-hop linear segments (exact optimal schedule) + one decision (cost e_c); L=1000, eps=0.01, sigma=1")
L, eps = 1000, 0.01
theta = 1 - 2 * eps
divs = [R for R in range(1, L + 1) if L % R == 0]


def hybrid_E(R, ec):
    nseg = L // R
    q = 0.5 * (1 - theta ** (1.0 / nseg))
    u2 = Qinv(q) ** 2
    Eseg = R / np.expm1(np.log1p(1.0 / u2) / R)
    return nseg * (Eseg + ec), u2


print("   e_c      R*(divisor)   E_total(R*)   E(R=1)      E(R=L)       R*_approx   E*_approx")
for ec in [0.0, 10.0, 100.0, 1000.0, 1e4]:
    best = min(((hybrid_E(R, ec)[0], R) for R in divs))
    Eb, Rb = best
    u2b = hybrid_E(Rb, ec)[1]
    lg = np.log1p(1.0 / u2b)
    Ra = np.sqrt(ec * lg)
    Ea = 2 * L * np.sqrt(ec / lg)
    print(f"{ec:8.0f}   {Rb:8d}   {Eb:12.1f}   {hybrid_E(1,ec)[0]:9.1f}  {hybrid_E(L,ec)[0]:11.1f}   {Ra:8.1f}   {Ea:10.1f}")
