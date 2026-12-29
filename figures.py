"""All figures of the paper.  python figures.py  ->  figs/f01.pdf ... and the printed numbers."""
import math
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma, gammaln

import hag

warnings.filterwarnings("ignore")
os.makedirs("figs", exist_ok=True)
BLUE, RED, GREEN, PINK, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6b6b6b"
COL = [BLUE, RED, GREEN, PINK]
STY = ["-", "--", "-.", ":"]
MARK = ["o", "s", "^", "D"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "legend.frameon": False, "figure.figsize": (5.2, 3.0),
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})
FLAT = [0.5, 0.5]
SKEW = [0.7, 0.2, 0.1]
S = hag.entropy(FLAT)
_cache = {}


def err(k, eps, mu=tuple(FLAT)):
    key = (k, eps, tuple(mu))
    if key not in _cache:
        _cache[key] = hag.model(k, eps, list(mu))
    return _cache[key]


def W(k, mu=tuple(FLAT)):
    key = ("W", k, tuple(mu))
    if key not in _cache:
        _cache[key] = hag.model_W(k, list(mu))
    return _cache[key]


def limit_C(k):
    """N(E) ~ C e^E E^(k-1) for the model spectrum."""
    return hag.off(k) ** (1 - k)


def done(fig, name, note=""):
    fig.savefig("figs/%s.pdf" % name)
    plt.close(fig)
    print(name, note, flush=True)


def lines(ax, xs, curves, labels, **kw):
    for i, (y, lab) in enumerate(zip(curves, labels)):
        ax.plot(xs, y, STY[i % 4], color=COL[i % 4], label=lab, **kw)


def f01():
    fig, ax = plt.subplots()
    ks = [0.5, 1.0, 2.0, 4.0]
    r = hag.RANKS
    lines(ax, r, [np.exp(-hag.levels(k)) for k in ks], ["k = %g" % k for k in ks])
    ax.set(xscale="log", yscale="log", xlabel="rank r", ylabel=r"$e^{-E_r}$", title="the model spectra at beta = 1")
    ax.legend()
    done(fig, "f01")


def primon(eps, mu, R):
    p = np.arange(1, R + 1, dtype=float) ** (-(1 + eps))
    q = hag.sorted_products(p, mu)
    return p, q


def f02():
    p, q = primon(0.1, FLAT, 24)
    r = np.arange(1, 25)
    fig, ax = plt.subplots()
    ax.step(r, np.sqrt(p), where="mid", color=BLUE, label=r"$\sqrt{p_r}$  (shared state)")
    ax.step(r, np.sqrt(q), where="mid", color=RED, ls="--", label=r"$\sqrt{q_r}$  (with the target)")
    ax.set(xlabel="rank r", ylabel="Schmidt coefficient (times $\\sqrt{Z}$)")
    ax.legend()
    done(fig, "f02")


def f03():
    r = np.arange(1, 200001)
    fig, ax = plt.subplots()
    for i, k in enumerate((1.0, 3.0)):
        eps = 0.05
        E = hag.levels(k)
        p = np.exp(-(1 + eps) * E)
        q = hag.sorted_products(p, FLAT)
        n = 100000                       # the last ranks of q are affected by the cut
        ratio = np.log(q[:n] / p[:n])
        ax.plot(E[:n], ratio, STY[i], color=COL[i], lw=0.9, label="k = %g, computed" % k)
        x = np.linspace(2, E[n - 1], 200)
        ax.plot(x, S * (eps - (k - 1) / (x + hag.off(k))), color=GREY, lw=1.0, ls=STY[i + 2],
                label=r"k = %g, $S(\epsilon-(k-1)/(E+c))$" % k)
    ax.set(xlabel=r"level $E_r$", ylabel=r"$\ln(q_r/p_r)$", ylim=(-0.5, 0.25), xlim=(0, None))
    ax.legend(fontsize=7)
    done(fig, "f03", "eps=0.05 flat rank 2")


def f04():
    beta = 1.05
    d = np.linspace(0, 6, 400)
    k = 3.0
    N = lambda E: np.exp(E) * ((E + k) / k) ** (k - 1)
    Nq = sum(np.where(d + math.log(m) / beta >= 0, N(np.maximum(d + math.log(m) / beta, 0)), 0) for m in FLAT)
    fig, ax = plt.subplots()
    ax.plot(d, N(d), color=BLUE, label=r"$N(E)$: levels of the shared state")
    ax.plot(d, Nq, color=RED, ls="--", label=r"$N_q(E)$: levels of state and target")
    level = N(4.0)
    g = 4.0 + hag.shift(k, 4.0, beta, FLAT)
    ax.annotate("", xy=(g, level), xytext=(4.0, level), arrowprops=dict(arrowstyle="<->", color="black", lw=0.8))
    ax.plot([4.0, g], [level, level], "o", color="black", ms=3)
    ax.text(3.95, level * 1.5, r"$\delta$ = %.3f" % (g - 4.0), ha="right")
    ax.set(yscale="log", xlabel="E", ylabel="number of levels below E", ylim=(1, None))
    ax.legend()
    done(fig, "f04")


def f05():
    eps = np.logspace(-4, -1.3, 14)
    fig, ax = plt.subplots()
    for i, k in enumerate((0.5, 1.0, 1.5)):
        y = [err(k, e)[0] for e in eps]
        ax.plot(eps, y, MARK[i], color=COL[i], ms=4, label="k = %g, computed" % k)
        ax.plot(eps, [W(k) * e ** k / (limit_C(k) * gamma(k)) for e in eps], STY[i], color=COL[i])
    ax.set(xscale="log", yscale="log", xlabel=r"$\epsilon=\beta-1$", ylabel="error 1 - F")
    ax.legend()
    done(fig, "f05", "lines: W eps^k/(C Gamma(k))")


def f06():
    eps = np.logspace(-4, -1.3, 14)
    fig, ax = plt.subplots()
    for i, k in enumerate((2.0, 3.0, 4.0, 6.0)):
        ax.plot(eps, [err(k, e)[0] for e in eps], MARK[i], color=COL[i], ms=4, label="k = %g, computed" % k)
        if k == 2:
            pred = S ** 2 * eps ** 2 * np.log(1 / eps) / 8
        else:
            pred = S ** 2 * eps ** 2 / (8 * (k - 2))
        ax.plot(eps, pred, STY[i], color=COL[i])
    ax.set(xscale="log", yscale="log", xlabel=r"$\epsilon=\beta-1$", ylabel="error 1 - F")
    ax.legend()
    done(fig, "f06", "lines: S^2 eps^2/(8(k-2)); k=2: with ln(1/eps)")


def f07():
    ks = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0]
    fig, ax = plt.subplots()
    k = np.linspace(0.4, 5, 200)
    ax.plot(k, np.minimum(k, 2), color=GREY, label=r"$\min(k,2)$")
    for i, (a, b) in enumerate(((1e-3, 1e-4), (1e-7, 1e-8))):
        slope = [math.log(err(x, a)[0] / err(x, b)[0]) / math.log(a / b) for x in ks]
        ax.plot(ks, slope, MARK[i], color=COL[i], ms=5 - i, label=r"slope between $\epsilon$ = %g and %g" % (a, b))
        print("   slopes", ["%.3f" % s for s in slope])
    ax.set(xlabel="index k of the density of states", ylabel="measured exponent")
    ax.legend()
    done(fig, "f07")


def f08():
    eps = np.logspace(-6, -1.3, 14)
    fig, ax = plt.subplots()
    for i, k in enumerate((3.0, 4.0, 6.0, 12.0)):
        y = [err(k, e)[0] * 8 * (k - 2) / (S * e) ** 2 for e in eps]
        ax.plot(eps, y, STY[i], color=COL[i], marker=MARK[i], ms=3, label="k = %g" % k)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set(xscale="log", xlabel=r"$\epsilon$", ylabel=r"error $\times\,8(k-2)/(S\epsilon)^2$")
    ax.legend()
    done(fig, "f08")


def f09():
    eps = np.logspace(-12, -2, 21)
    y = [err(2.0, e)[0] * 8 / (S * e) ** 2 / math.log(1 / e) for e in eps]
    x = 1 / np.log(1 / eps)
    a = np.polyfit(x[:8], y[:8], 1)
    fig, ax = plt.subplots()
    ax.plot(x, y, "o", color=BLUE, ms=4, label="k = 2, computed")
    xx = np.linspace(0, x.max(), 50)
    ax.plot(xx, a[1] + a[0] * xx, "--", color=RED, label="fit %.4f %+.3f x" % (a[1], a[0]))
    ax.plot([0], [1], "*", color="black", ms=9, label="predicted limit 1")
    ax.set(xlabel=r"$x = 1/\ln(1/\epsilon)$", ylabel=r"error $\times\,8/(S\epsilon)^2\ln(1/\epsilon)$")
    ax.legend()
    done(fig, "f09", "intercept %.5f slope %.4f" % (a[1], a[0]))


def f10():
    eps = np.logspace(-6, -1, 11)
    fig, ax = plt.subplots()
    for i, k in enumerate((0.5, 1.0, 2.0, 4.0)):
        y = [err(k, e)[1] * e ** k / (limit_C(k) * gamma(k)) for e in eps]
        ax.plot(eps, y, STY[i], color=COL[i], marker=MARK[i], ms=3, label="k = %g" % k)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set(xscale="log", xlabel=r"$\epsilon$", ylabel=r"$Z\epsilon^k/C\,\Gamma(k)$")
    ax.legend()
    done(fig, "f10")


def f11():
    ks = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.75, 1.85, 1.92, 1.96])
    w = np.array([W(float(k)) for k in ks])
    fig, ax = plt.subplots()
    ax.plot(ks, w * (2 - ks), "o-", color=BLUE, ms=4, label=r"$W(k)\,(2-k)$")
    ax.plot([2], [limit_C(2.0) * S ** 2 / 8], "*", color="black", ms=10, label=r"$C S^2/8$ at k = 2")
    ax.set(xlabel="k", ylabel=r"$W\,(2-k)$", ylim=(0, None))
    ax.legend()
    done(fig, "f11", "W " + " ".join("%.5f" % x for x in w) + " | CS^2/8 = %.5f" % (limit_C(2.0) * S ** 2 / 8))


def share(k, eps):
    E = hag.levels(k)
    p = np.exp(-(1 + eps) * E)
    q = hag.sorted_products(p, FLAT)
    return E, np.cumsum((np.sqrt(p) - np.sqrt(q)) ** 2) / 2 / err(k, eps)[1]


def f12():
    fig, ax = plt.subplots()
    eps = 0.01
    for i, k in enumerate((1.0, 2.0, 3.0, 4.0)):
        E, c = share(k, eps)
        ax.plot(hag.RANKS, c / err(k, eps)[0], STY[i], color=COL[i], label="k = %g" % k)
    ax.set(xscale="log", xlabel="ranks up to r", ylabel="share of the error", ylim=(0, 1.02))
    ax.legend()
    done(fig, "f12", "eps=0.01")


def f13():
    u = np.linspace(0.02, 12, 600)
    fig, ax = plt.subplots()
    for i, k in enumerate((2.0, 3.0, 4.0, 6.0)):
        y = u ** (k - 1) * np.exp(-u) / gamma(k) * (1 - (k - 1) / u) ** 2
        ax.plot(u, y, STY[i], color=COL[i], label="k = %g" % k)
    ax.set(xlabel=r"$u=\epsilon E$", ylabel=r"$\frac{u^{k-1}e^{-u}}{\Gamma(k)}(1-\frac{k-1}{u})^2$", ylim=(0, 0.5))
    ax.legend()
    done(fig, "f13")


def f14():
    fig, ax = plt.subplots()
    eps = 0.02
    for i, k in enumerate((1.0, 3.0, 6.0)):
        c = hag.off(k)
        u = np.linspace(1e-3, 16, 400)
        E = u / eps
        dens = np.exp(-eps * E) * ((E + c) / c) ** (k - 1) * (1 + (k - 1) / (E + c)) / err(k, eps)[1] / eps
        ax.plot(u, dens, STY[i], color=COL[i], label="k = %g" % k)
        ax.plot(u, u ** (k - 1) * np.exp(-u) / gamma(k), color=GREY, lw=0.8)
    ax.set(xlabel=r"$\epsilon E$", ylabel="density of the Schmidt weight", ylim=(0, 1.1))
    ax.legend()
    done(fig, "f14", "eps=0.02; grey: Gamma(k,1)")


def f15():
    eps = np.logspace(-4, -0.7, 16)
    fig, ax = plt.subplots()
    for i, k in enumerate((1.0, 2.0, 4.0)):
        out = []
        for e in eps:
            E = hag.levels(k)
            c = hag.off(k)
            Z = err(k, e)[1]
            p = np.exp(-(1 + e) * E)
            x = np.linspace(math.log(E[-1]), math.log(80 / e), 4000)
            t = np.exp(x)
            w = t * np.exp(-e * t) * ((t + c) / c) ** (k - 1) * (1 + (k - 1) / (t + c))
            m1 = ((p * E).sum() + np.trapezoid(w * t, x)) / Z
            m2 = ((p * E * E).sum() + np.trapezoid(w * t * t, x)) / Z
            out.append((1 + e) ** 2 * (m2 - m1 * m1) * e * e / k)
        ax.plot(eps, out, STY[i], color=COL[i], marker=MARK[i], ms=3, label="k = %g" % k)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set(xscale="log", xlabel=r"$\epsilon$", ylabel=r"Var$(-\ln p)\;\epsilon^2/k$")
    ax.legend()
    done(fig, "f15")


def f16():
    fig, ax = plt.subplots()
    x = np.logspace(1, math.log10(hag.X), 300)
    for i, n in enumerate((2, 3)):
        D = np.cumsum(hag.divisor(n))
        P = hag.main_poly(n)
        rel = [D[int(v)] / (int(v) * P(math.log(int(v)))) - 1 for v in x]
        ax.plot(np.log(x), np.abs(rel), STY[i], color=COL[i], lw=0.9, label="n = %d gases" % n)
    ax.set(yscale="log", xlabel=r"$E=\ln N$", ylabel="relative error of the smooth count")
    ax.legend()
    done(fig, "f16")


def gas_cached(n, eps, mu=tuple(FLAT)):
    key = ("g", n, eps, tuple(mu))
    if key not in _cache:
        _cache[key] = hag.gas(n, eps, list(mu))
    return _cache[key]


def f17():
    eps = np.logspace(-6, -1, 11)
    r = np.arange(1, 4_000_001, dtype=float)
    fig, ax = plt.subplots()
    for i, (m, lab) in enumerate(((2, "flat, rank 2"), (3, "flat, rank 3"))):
        mu = tuple([1.0 / m] * m)
        c = ((r ** -0.5 - (m * np.ceil(r / m)) ** -0.5) ** 2).sum()
        y = [gas_cached(1, float(e), mu)[0] * gas_cached(1, float(e), mu)[1] for e in eps]
        ax.plot(eps, y, MARK[i], color=COL[i], ms=4, label=lab)
        ax.axhline(c / 2, color=COL[i], ls=STY[i + 1], lw=1)
        print("   c_%d/2 = %.6f, last %.6f" % (m, c / 2, y[0]))
    ax.set(xscale="log", xlabel=r"$\beta-1$", ylabel=r"$\zeta(\beta)\,(1-F)$", ylim=(0, None))
    ax.legend()
    done(fig, "f17", "lines: c_m/2")


def f18():
    eps = np.logspace(-4, -1, 10)
    fig, ax = plt.subplots()
    Sq = S ** 2
    for i, n in enumerate((1, 2, 3)):
        ax.plot(eps, [gas_cached(n, float(e))[0] for e in eps], MARK[i], color=COL[i], ms=4, label="%d gas%s" % (n, "es" if n > 1 else ""))
    ax.plot(eps, 0.047369 * eps, "-", color=COL[0])
    ax.plot(eps, Sq * eps ** 2 * np.log(1 / eps) / 8, "--", color=COL[1])
    ax.plot(eps, Sq * eps ** 2 / 8, "-.", color=COL[2])
    ax.set(xscale="log", yscale="log", xlabel=r"$\beta-1$", ylabel="error 1 - F")
    ax.legend()
    done(fig, "f18")


def f19():
    eps = np.logspace(-5, -1, 9)
    fig, ax = plt.subplots()
    a = [gas_cached(1, float(e)) for e in eps]
    b = [hag.fermion(float(e), FLAT) for e in eps]
    ax.plot(eps, [x[0] * x[1] for x in a], "o-", color=BLUE, ms=4, label="bosonic primon gas (all integers)")
    ax.plot(eps, [x[0] * x[1] for x in b], "s--", color=RED, ms=4, label="fermionic (square-free integers)")
    ax.set(xscale="log", xlabel=r"$\beta-1$", ylabel=r"$Z\,(1-F)$", ylim=(0, None))
    ax.legend()
    done(fig, "f19", "fermion Z err %.6f" % (b[0][0] * b[0][1]))


def f20():
    eps = np.logspace(-3, -0.3, 14)
    h = 1.0
    bound = (1 - math.exp(-min(math.log(2), h - math.log(2)) / 2)) ** 2 / 2
    y = [hag.lattice(h, float(e), FLAT) for e in eps]
    z = [gas_cached(1, float(e))[0] for e in eps]
    fig, ax = plt.subplots()
    ax.plot(eps, y, "s--", color=RED, ms=4, label="levels in Z, multiplicity about $e^{E}$")
    ax.plot(eps, z, "o-", color=BLUE, ms=4, label="levels ln N (primon gas)")
    ax.axhline(bound, color=GREY, lw=1, ls=":", label="lower bound for the lattice")
    ax.set(xscale="log", yscale="log", xlabel=r"$\beta-1$", ylabel="error 1 - F")
    ax.legend()
    done(fig, "f20", "bound %.5f last %.5f" % (bound, y[0]))


def f21():
    h = np.linspace(0.02, 4, 800)
    fig, ax = plt.subplots()
    for i, m in enumerate((2, 3, 4)):
        t = math.log(m)
        d = np.abs(t - h * np.round(t / h))
        ax.plot(h, (1 - np.exp(-d / 2)) ** 2 / 2, STY[i], color=COL[i], label="flat, rank %d" % m)
    ax.axvline(hag.HYM, color=GREY, lw=0.8)
    ax.text(hag.HYM + 0.05, 0.103, "pure Yang-Mills on $S^3$", fontsize=8)
    ax.set(xlabel="level spacing h (in units of the Hagedorn temperature)", ylabel="lower bound on 1 - F at beta = 1", ylim=(0, 0.11))
    ax.legend(loc="upper left")
    done(fig, "f21")


def f22():
    d = hag.yang_mills_counts(80)
    m = np.arange(2, 81)
    fig, ax = plt.subplots()
    ax.plot(m, [d[i] * hag.XH ** i for i in m], "o", color=BLUE, ms=3)
    ax.set(xlabel="energy m (units 1/R)", ylabel=r"$d_m\,x_H^{\,m}$", ylim=(0, None))
    done(fig, "f22", "limit %.8f d2..d6 %s" % (d[80] * hag.XH ** 80, d[2:7]))


def f23():
    eps = np.logspace(-3, 0, 16)
    h = hag.HYM
    y = [hag.lattice(h, float(e), FLAT, logmult=hag.ym_logmult) for e in eps]
    bound = [(1 - math.exp(-(1 + e) * min(math.log(2) / (1 + e), h - math.log(2) / (1 + e)) / 2)) ** 2 / 2 for e in eps]
    fig, ax = plt.subplots()
    ax.plot(eps, y, "o-", color=BLUE, ms=4, label="pure Yang-Mills, exact multiplicities")
    ax.plot(eps, bound, "--", color=RED, label="lower bound")
    ax.set(xscale="log", xlabel=r"$\beta/\beta_H-1$", ylabel="error 1 - F", ylim=(0, None))
    ax.legend()
    done(fig, "f23", "err %.5f bound %.5f" % (y[0], bound[0]))


def f24():
    eps = np.logspace(-7, -1, 13)
    fig, ax = plt.subplots()
    for i, k in enumerate((-1.0, -0.5, 0.5, 1.0)):
        ax.plot(eps, [err(k, float(e))[0] for e in eps], STY[i], color=COL[i], marker=MARK[i], ms=3, label="k = %g" % k)
    ax.set(xscale="log", yscale="log", xlabel=r"$\epsilon$", ylabel="error 1 - F")
    ax.legend()
    done(fig, "f24", "k=-1: %.6f  k=-0.5: %.6f" % (err(-1.0, 1e-7)[0], err(-0.5, 1e-7)[0]))


def f25():
    targets = [[1 - a, a] for a in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)] + [SKEW, [0.25] * 4, [0.125] * 8]
    ent = [hag.entropy(m) for m in targets]
    fig, ax = plt.subplots()
    for i, (k, lab) in enumerate(((3.0, "k = 3"), (4.0, "k = 4"))):
        y = [err(k, 1e-4, tuple(m))[0] * 8 * (k - 2) / 1e-8 for m in targets]
        ax.plot(ent, y, MARK[i], color=COL[i], ms=6 - 2 * i, label=lab)
    x = np.linspace(0, 2.15, 50)
    ax.plot(x, x ** 2, color=GREY, label=r"$S^2$")
    ax.set(xlabel="entropy S of the target", ylabel=r"error $\times\,8(k-2)/\epsilon^2$")
    ax.legend()
    done(fig, "f25")


def f26():
    ms = [2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64]
    fig, ax = plt.subplots()
    w = [W(1.0, tuple([1.0 / m] * m)) / math.log(m) ** 2 for m in ms]
    v = [err(3.0, 1e-4, tuple([1.0 / m] * m))[0] / (math.log(m) * 1e-4) ** 2 * 8 for m in ms]
    ax.plot(ms, w, "o-", color=BLUE, ms=4, label=r"k = 1: $W/(\ln m)^2$")
    ax.set(xscale="log", xlabel="rank m of the flat target", ylabel=r"$W/(\ln m)^2$", ylim=(0, None))
    ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.legend()
    done(fig, "f26", "k=3 collapse " + " ".join("%.4f" % x for x in v))


def f27():
    eps = np.logspace(math.log10(0.05), math.log10(3), 16)
    fig, ax = plt.subplots()
    for i, K in enumerate((4, 8, 12, 16)):
        n = 2 ** K
        r = np.arange(1, n + 1, dtype=float)
        out = []
        for e in eps:
            p = r ** (-(1 + e))
            p /= p.sum()
            out.append(1 - np.sqrt(p * np.repeat(p[: n // 2], 2) / 2).sum())
        ax.plot(eps, out, STY[i], color=COL[i], marker=MARK[i], ms=3, label="K = %d" % K)
        print("   K", K, "eps 0.5..3:", " ".join("%.4f" % v for v, e in zip(out, eps) if e >= 0.5))
    inf = [gas_cached(1, float(e))[0] for e in eps]
    print("   inf", " ".join("%.4f" % v for v, e in zip(inf, eps) if e >= 0.5))
    ax.plot(eps, inf, color="black", lw=1.0, label="infinite system")
    ax.set(xscale="log", yscale="log", xlabel=r"$\beta-1$", ylabel="error 1 - F")
    ax.legend(fontsize=7)
    done(fig, "f27")


def f28():
    E = hag.cantor_levels()
    t = np.linspace(9 * math.log(2), 12 * math.log(2), 3000)
    G = np.searchsorted(E, t, side="right") * np.exp(-t)
    fig, ax = plt.subplots()
    ax.plot(t / math.log(2), G, color=BLUE, lw=1.0)
    ax.set(xlabel=r"$t/\ln 2$", ylabel=r"$G(t)=e^{-t}N(t)$", ylim=(0, None))
    done(fig, "f28")


def f29():
    E = hag.cantor_levels()
    lo = 2 ** 14
    r = np.arange(lo, 2 * lo)
    fig, ax = plt.subplots()
    for i, m in enumerate((2, 3, 5)):
        d = E[np.ceil(r / m).astype(np.int64) - 1] + math.log(m) - E[r - 1]
        ax.plot(np.log2(r / lo), d, color=COL[i], ls=STY[i], lw=0.9, label="rank %d" % m)
    ax.set(xlabel=r"$\log_2 r - 14$", ylabel=r"level shift $\delta_r$")
    ax.legend()
    done(fig, "f29")


def f30():
    eps = np.logspace(-6, -0.5, 16)
    fig, ax = plt.subplots()
    for i, m in enumerate((2, 3, 4, 5, 6)):
        y = [hag.cantor_error(m, float(e)) for e in eps]
        ax.plot(eps, y, color=(COL + [GREY])[i], ls=STY[i % 4], marker=(MARK + ["v"])[i], ms=3, label="rank %d" % m)
    ax.set(xscale="log", yscale="log", xlabel=r"$\beta-1$", ylabel="error 1 - F")
    ax.legend(fontsize=7)
    done(fig, "f30", " ".join("L(%d)=%.6f" % (m, hag.cantor_limit(m)) for m in (2, 3, 4, 5, 6, 7)))


def f31():
    x = np.linspace(0, 1, 201)
    curve = [hag.cantor_limit_exact(float(2 ** v), grid=2 ** 16) for v in x]
    ms = np.arange(2, 65)
    pts = [hag.cantor_limit_exact(int(m), grid=2 ** 16) for m in ms]
    fig, ax = plt.subplots()
    ax.plot(x, curve, color=GREY, lw=1.0, label="formula at real m")
    ax.plot(np.log2(ms) % 1, pts, "o", color=BLUE, ms=3.5, label="ranks 2 to 64")
    ax.set(xlabel=r"fractional part of $\log_2 m$", ylabel=r"limit of the error, L", ylim=(0, None))
    ax.legend()
    done(fig, "f31", "max %.6f" % max(curve))


def f32():
    beta = 1.02
    at = 2 * math.pi * np.arange(1, 5) / math.log(2)
    tau = np.sort(np.concatenate([np.linspace(0, 40, 4001), at]))
    cant = hag.cantor_ratio(beta, tau)
    prim = np.array([abs(hag.zeta(beta + 1j * x)) for x in tau]) / abs(hag.zeta(complex(beta)))
    fig, ax = plt.subplots()
    for ell in range(1, 5):
        ax.axvline(2 * math.pi * ell / math.log(2), color=GREY, lw=0.7, ls=":")
    ax.plot(tau, cant, color=BLUE, lw=1.0, label="Cantor gas")
    ax.plot(tau, prim, color=COL[1], lw=1.0, ls="--", label="primon gas")
    ax.set(xlabel=r"$\tau$", ylabel=r"$|Z(\beta+i\tau)|/Z(\beta)$", yscale="log", ylim=(1e-3, 2))
    ax.legend()
    peaks = hag.cantor_ratio(beta, at)
    done(fig, "f32", "ratio at 2 pi l/ln2, l=1..4: " + " ".join("%.4f" % v for v in peaks))


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or ["f%02d" % i for i in range(1, 33)]
    for name in names:
        globals()[name]()
