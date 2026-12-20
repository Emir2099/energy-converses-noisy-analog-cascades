"""Additional checks (second round): common randomness, three-level erasure relays at large eps,
the Section V fixed-point rule, and affine relays (Theorem 2 with biases and non-antipodal stage 1).
sigma = 1 throughout; energies in units of sigma^2.   Run: python3 verify_extra.py   (needs numpy, scipy)"""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import minimize, minimize_scalar

Q = lambda x: ndtr(-x)
Qinv = lambda p: -ndtri(p)

def E_df(L, e_end):
    th = 1 - 2 * e_end
    return L * Qinv(0.5 * (-np.expm1(np.log(th) / L))) ** 2

def bound(L, eps):
    th = 1 - 2 * eps
    p = np.log(1 / th) / (2 * L)
    return 0.0 if p >= 0.5 else th * L * Qinv(p) ** 2

print("=== E1. common randomness: duty-cycled decode-and-forward (chain on w.p. q, off otherwise; detector knows)")
print("   eps        L        converse  shared-coin   plain DF   shared/conv   DF/conv")
for eps in [0.2, 0.45]:
    th = 1 - 2 * eps
    for L in [10**3, 10**5, 10**7, 10**9]:
        f = lambda le: (th / (1 - 2 * np.exp(le))) * E_df(L, np.exp(le))
        r = minimize_scalar(f, bounds=(np.log(1e-12), np.log(eps * 0.999999)), method="bounded", options={"xatol": 1e-10})
        b = bound(L, eps)
        print(f"  {eps:5.2f} {L:9.0e} {b:12.1f} {r.fun:12.1f} {E_df(L, eps):12.1f} {r.fun/b:10.3f} {E_df(L, eps)/b:10.3f}")

print("\n=== E2. private randomness: three-level erasure relay (stage 1 sends 0 w.p. 1-q; relays threshold at +-tau)")
def transition(c, tau):
    pp = Q(tau - c); pm = Q(c + tau); p0 = 1 - pp - pm; zp = Q(tau)
    return np.array([[pp, p0, pm], [zp, 1 - 2 * zp, zp], [pm, p0, pp]])

def run_doubling(T, L):
    def rec(n):
        if n == 0:
            return np.eye(3), np.zeros((3, 3))
        if n % 2 == 1:
            Pn, Sn = rec(n - 1); return Pn @ T, Sn + Pn
        Ph, Sh = rec(n // 2); return Ph @ Ph, Sh + Ph @ Sh
    return rec(L)

def energy(c, tau, L, eps):
    th = 1 - 2 * eps
    PL, SL = run_doubling(transition(c, tau), L)
    u = np.array([1.0, 0, 1.0])
    vs, v0 = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    nz_s, nz_0 = float(vs @ SL @ u), float(v0 @ SL @ u)    # sum_l P(X_l != 0)
    fin = vs @ PL
    e_sig = fin[2] + 0.5 * fin[1]
    if e_sig >= 0.5: return np.inf, None
    q = th / (1 - 2 * e_sig)
    if q > 1: return np.inf, None
    return c * c * (q * nz_s + (1 - q) * nz_0), (q, e_sig)

def energy_slow(c, tau, L, eps):
    th = 1 - 2 * eps; T = transition(c, tau)
    def run(v):
        nz = 0.0
        for _ in range(L):
            nz += v[0] + v[2]; v = v @ T
        return nz, v
    nz_s, fs = run(np.array([1.0, 0, 0])); nz_0, _ = run(np.array([0, 1.0, 0]))
    e_sig = fs[2] + 0.5 * fs[1]; q = th / (1 - 2 * e_sig)
    return c * c * (q * nz_s + (1 - q) * nz_0)

for (c, tau, L, eps) in [(8.0, 4.0, 500, 0.45), (9.0, 4.5, 2000, 0.45), (7.0, 3.0, 300, 0.49)]:
    print(f"  cross-check doubling vs loop (c={c}, tau={tau}, L={L}, eps={eps}): {energy(c, tau, L, eps)[0]:.6f} vs {energy_slow(c, tau, L, eps):.6f}")

def best(L, eps):
    bst = (np.inf, None, None)
    for c0 in np.linspace(4, 22, 19):
        for r0 in [0.4, 0.5, 0.6]:
            def obj(x):
                c, r = x
                if c <= 1 or not (0.3 < r < 0.8): return 1e300
                v, _ = energy(c, r * c, L, eps)
                return v if np.isfinite(v) else 1e300
            res = minimize(obj, [c0, r0], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 500})
            if res.fun < bst[0]: bst = (res.fun, res.x, energy(res.x[0], res.x[0] * res.x[1], L, eps)[1])
    return bst

print("   eps    L          DF/conv   3-level/conv   3-level/DF   (c, tau/c)   q       4*theta")
for eps in [0.38, 0.40, 0.42, 0.45, 0.49]:
    th = 1 - 2 * eps
    for L in [10**3, 10**5, 10**7, 10**10]:
        val, x, (q, es) = best(L, eps)
        d, b = E_df(L, eps), bound(L, eps)
        print(f"  {eps:4.2f} {L:9.0e} {d/b:9.3f} {val/b:12.3f} {val/d:11.3f}   ({x[0]:5.2f},{x[1]:4.2f})  {q:6.3f}  {4*th:6.3f}")

print("\n=== E3. Section V rule (L=1000, eps=0.01): seed R0, one step R1, and exact E at R1 versus the continuous minimiser")
L = 1000; eps = 0.01; th = 1 - 2 * eps
def Eseg(R):
    q = 0.5 * (-np.expm1(R / L * np.log(th))); u = Qinv(q)
    return R / np.expm1(np.log1p(1 / u**2) / R), u
Etot = lambda R, ec: (L / R) * (Eseg(R)[0] + ec)
u0 = np.sqrt(2 * np.log(2 * L / np.log(1 / th)))
divs = [R for R in range(1, L + 1) if L % R == 0]
for ec in [10, 100, 1000, 10000]:
    R0 = np.sqrt(ec * np.log1p(1 / u0**2))
    R1 = np.sqrt(ec * np.log1p(1 / Eseg(R0)[1] ** 2))
    rc = minimize_scalar(lambda lr: Etot(np.exp(lr), ec), bounds=(np.log(0.5), np.log(L)), method="bounded", options={"xatol": 1e-9})
    Eb, Rb = min((Etot(R, ec), R) for R in divs)
    print(f"  e_c={ec:6d}: R0={R0:6.2f} R1={R1:6.2f}  E(R1)={Etot(max(R1,0.5), ec):11.1f}  continuous R*={np.exp(rc.x):6.2f} E={rc.fun:11.1f}"
          f" (excess {100*(Etot(max(R1,0.5), ec)/rc.fun-1):4.2f}%)  best divisor R={Rb:3d} E={Eb:11.1f}")

print("\n=== E4. affine relays X_l = A_l Y_{l-1} + b_l, general first stage; (a) and (b) with m_l = (mu_{l,0} - mu_{l,1})/2")
rng = np.random.default_rng(7)
va = vb = n = 0; worst = 0.0
for _ in range(1500):
    Lc = int(rng.integers(2, 7)); d = int(rng.integers(1, 5))
    s2 = rng.uniform(0.2, 3, Lc)
    m0 = rng.normal(size=d); m1 = rng.normal(size=d)
    C = s2[0] * np.eye(d)
    ms = [(m0 - m1) / 2]; Es = [0.5 * (m0 @ m0 + m1 @ m1)]; rhos = [ms[0] @ ms[0] / s2[0]]
    for l in range(1, Lc):
        A = rng.normal(size=(d, d))
        if rng.random() < 0.25: A[:, int(rng.integers(0, d))] = 0
        b = rng.normal(size=d) * rng.choice([0, 1, 3])
        m0 = A @ m0 + b; m1 = A @ m1 + b
        P = A @ C @ A.T
        Es.append(0.5 * (m0 @ m0 + m1 @ m1) + np.trace(P)); C = P + s2[l] * np.eye(d)
        ml = (m0 - m1) / 2; ms.append(ml); rhos.append(ml @ np.linalg.solve(C, ml))
    if min(m @ m for m in ms) < 1e-12: continue
    n += 1
    a = [s2[i] / (ms[i] @ ms[i]) for i in range(Lc)]
    if 1 / rhos[-1] < sum(a) * (1 - 1e-9): va += 1
    for l in range(Lc):
        rhs = (ms[l] @ ms[l]) * (1 + sum(a[:l]))
        if Es[l] < rhs * (1 - 1e-9): vb += 1
        worst = max(worst, rhs / Es[l])
print(f"  affine chains tested: {n}; violations of (a): {va}; of (b): {vb}; max bound/energy = {worst:.6f}")
