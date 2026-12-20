"""Figure: total energy E/sigma^2 vs depth L (eps = 0.01): converse, decode-and-forward, exact linear optimum,
and the hybrid design of Section V for several decision costs e_c (best divisor R of L)."""
import numpy as np
from scipy.special import ndtr, ndtri
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

eps = 0.01
th = 1 - 2 * eps
Qinv = lambda p: -ndtri(p)

def conv(L):
    p = np.log(1 / th) / (2 * L)
    return th * L * np.maximum(Qinv(p), 0) ** 2

def df(L):
    p = 0.5 * (-np.expm1(np.log(th) / L))
    return L * Qinv(p) ** 2

def lin(L):
    u = Qinv(eps)
    return L / np.expm1(np.log1p(1 / u**2) / L)

def eseg(R, L):
    q = 0.5 * (-np.expm1(R / L * np.log(th)))
    u = Qinv(q)
    return R / np.expm1(np.log1p(1 / u**2) / R)

def hybrid(L, ec):
    best = np.inf
    for R in range(1, L + 1):
        if L % R == 0:
            best = min(best, (L / R) * (eseg(R, L) + ec))
    return best

# 5-smooth depths from 10 to 1e6 (many divisors, so the divisor constraint is not binding)
Ls = sorted({2**a * 3**b * 5**c for a in range(0, 21) for b in range(0, 13) for c in range(0, 9)
             if 10 <= 2**a * 3**b * 5**c <= 10**6})
# thin the grid to roughly 8 per decade in log space
grid = []
last = 0
for L in Ls:
    if np.log10(L) - last >= 0.07:
        grid.append(L); last = np.log10(L)
Ls = np.array(grid)

ecs = [10, 100, 1000, 10000]
hyb = {ec: np.array([hybrid(int(L), ec) for L in Ls]) for ec in ecs}

# palette (reference palette slots 1, 2; text ink for the bound)
INK = "#191919"; MUTED = "#666666"
BLUE = "#257de0"; ORANGE = "#f47230"
GREENS = ["#8fd19a", "#4fb261", "#1f8a36", "#0b5c22"]   # one hue, light to dark = low to high e_c

plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.45, 2.55), constrained_layout=True)
Lc = np.logspace(1, 6, 400)
ax.plot(Lc, lin(Lc), color=ORANGE, lw=1.5, ls=(0, (6, 2)), label="affine relays (Thm. 2)", zorder=3)
ax.plot(Lc, df(Lc), color=BLUE, lw=1.2, ls=(0, (1, 1.8)), label="decode-and-forward (Prop. 1)", zorder=5)
ax.plot(Lc, conv(Lc), color=INK, lw=1.8, label="converse (Thm. 1)", zorder=3)
for ec, col in zip(ecs, GREENS):
    ax.plot(Ls, hyb[ec], color=col, lw=1.2, marker="o", ms=1.6, zorder=2,
            label=rf"hybrid, $e_c=10^{int(np.log10(ec))}\sigma^2$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(10, 1.0e6); ax.set_ylim(30, 3e13)
ax.set_xlabel(r"depth $L$")
ax.set_ylabel(r"total energy $\sum_l E_l/\sigma^2$")
ax.grid(True, which="major", color="#e6e6e6", lw=0.5, zorder=0)
ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=6, handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)
ax.set_xticks([10, 100, 1e3, 1e4, 1e5, 1e6])
ax.set_xticklabels(["$10$", "$10^2$", "$10^3$", "$10^4$", "$10^5$", "$10^6$"])
fig.savefig("fig_scaling_spl.pdf")
fig.savefig("fig_scaling_spl.png", dpi=300)
print("ok", len(Ls))
