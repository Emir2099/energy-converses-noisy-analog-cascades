"""Random non-square affine chains X_l = A_l Y_{l-1} + b_l (stage 1 possibly off-center): check Theorem 2(a),(b).
sigma_l random; energies E_l = |m_l|^2 + |mu_bar_l|^2 + tr(A_l C_{l-1} A_l^T). Run: python3 verify_nonsquare.py"""
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(7)
viol=0; maxratio=0; n=0
for trial in range(3000):
    L=rng.integers(2,6)
    dims=rng.integers(1,5,size=L)
    sig=rng.uniform(0.3,2.0,size=L)
    m=rng.normal(size=dims[0]); mu_bar=rng.normal(size=dims[0])*rng.integers(0,2)
    C=sig[0]**2*np.eye(dims[0])
    E=[m@m+mu_bar@mu_bar]
    ms=[m]; Cs=[C]; ok=True
    for l in range(1,L):
        A=rng.normal(size=(dims[l],dims[l-1]))*rng.uniform(0.2,2)
        b=rng.normal(size=dims[l])*rng.integers(0,2)
        P=A@C@A.T
        m=A@m
        mu_bar=A@mu_bar+b          # mean offset E[X_l] after the stage
        E.append(m@m+mu_bar@mu_bar+np.trace(P))
        C=P+sig[l]**2*np.eye(dims[l])
        ms.append(m); Cs.append(C)
    rho=m@np.linalg.solve(C,m)
    # (a)
    lhs=1/rho; rhs=sum(sig[l]**2/(ms[l]@ms[l]) for l in range(L))
    if lhs<rhs*(1-1e-9): viol+=1
    # (b)
    for l in range(L):
        bb=(ms[l]@ms[l])*(1+sum(sig[j]**2/(ms[j]@ms[j]) for j in range(l)))
        if E[l]<bb*(1-1e-9): viol+=1
        maxratio=max(maxratio,bb/E[l])
    n+=1
print(n,'chains, violations',viol,'max bound/energy',maxratio)
