"""Exact embezzlement error of thermal states near a Hagedorn temperature.

Model spectrum of index k: the r-th level E solves  e^E ((E+c)/c)^(k-1) = r  with c = max(k, 1)  (E_1 = 0).
Gases: n primon gases, levels ln N with multiplicity d_n(N).
In both cases 1-F = (1/2) sum (sqrt p_r - sqrt q_r)^2, p decreasing and q the sorted products p_i mu_j.
The first ranks are summed one by one; beyond them the smooth counting function and the counting equation
sum_j N(E + delta + ln mu_j / beta) = N(E) give the level shift delta.
"""
import math

import numpy as np
from scipy.integrate import quad

R = 200_000
RANKS = np.arange(1, R + 1, dtype=float)
_levels = {}


def off(k):
    return max(k, 1.0) if k >= 0 else 2.0 * (1.0 - k)   # keeps the level equation increasing


def levels(k):
    """First R levels of the model spectrum (Newton iteration)."""
    if k not in _levels:
        target = np.log(RANKS)
        c = off(k)
        E = np.maximum(target.copy(), 0.0)
        for _ in range(80):
            step = (E + (k - 1) * np.log((E + c) / c) - target) / (1 + (k - 1) / (E + c))
            E = np.maximum(E - step, 0.0)
            if np.abs(step).max() < 1e-13:
                break
        _levels[k] = E
    return _levels[k]


def log_count(k, E):
    return E + (k - 1) * math.log((E + off(k)) / off(k))


def solve_shift(extra, beta, mu):
    """d with sum_j N(E + d + ln mu_j / beta) = N(E), where extra(t) = ln(N(E+t)/N(E)) - t.
    Written with expm1 so that shifts of size 1e-12 keep their digits."""
    w = [m ** (1 / beta) for m in mu]
    m1 = sum(m * math.expm1((1 / beta - 1) * math.log(m)) for m in mu)      # sum mu^(1/beta) - 1
    lm = [math.log(m) / beta for m in mu]
    d = 0.0
    for _ in range(60):
        ex = [extra(d + t) for t in lm]
        f = d + math.log1p(m1 + sum(wj * math.expm1(e) for wj, e in zip(w, ex)))
        d -= f
        if abs(f) <= 1e-15 * max(abs(d), 1e-3) or abs(f) < 1e-18:
            break
    return d


def shift(k, E, beta, mu):
    c = off(k)
    return solve_shift(lambda t: (k - 1) * math.log1p(max(t / (E + c), -0.999999)), beta, mu)


def sorted_products(p, mu):
    return np.sort(np.concatenate([p * m for m in mu]))[::-1][: len(p)]


def _pieces(cuts, f):
    return sum(quad(f, a, b, limit=200, epsabs=0, epsrel=1e-9)[0] for a, b in zip(cuts, cuts[1:]) if b > a)


def model(k, eps, mu):
    """Return (error, Z) for the model spectrum of index k at beta = 1+eps."""
    beta = 1 + eps
    E = levels(k)
    p = np.exp(-beta * E)
    q = sorted_products(p, mu)
    head = ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()
    zhead = p.sum()
    E0 = E[-1]

    def density(x):                                     # e^(-beta x) dN/dx
        return math.exp(-eps * x) * ((x + off(k)) / off(k)) ** (k - 1) * (1 + (k - 1) / (x + off(k)))

    def ft(t):                                          # in t = ln x
        x = math.exp(t)
        return x * density(x) * math.expm1(-beta * shift(k, x, beta, mu) / 2) ** 2

    def fz(t):
        x = math.exp(t)
        return x * density(x)

    top = math.log(60 / eps)
    cuts = [math.log(E0)] + [c for c in np.linspace(math.log(E0), top, 5)[1:]]
    ztail = _pieces(cuts, fz)
    tail = _pieces(cuts, ft)
    Z = zhead + ztail
    return (head + tail) / (2 * Z), Z


def model_W(k, mu):
    """lim Z * error for k<2: the unnormalised sum at beta=1."""
    E = levels(k)
    p = np.exp(-E)
    q = sorted_products(p, mu)
    head = ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()
    E0 = E[-1]

    def ft(t):                                          # E = E0 e^t
        x = E0 * math.exp(t)
        dens = ((x + off(k)) / off(k)) ** (k - 1) * (1 + (k - 1) / (x + off(k)))
        return x * dens * math.expm1(-shift(k, x, 1.0, mu) / 2) ** 2

    # beyond x = 1e7 the integrand is its asymptote A x^(k-3), integrated in closed form
    T = math.log(1e7 / E0)
    tail = _pieces(list(np.linspace(0, T, 6)), ft)
    last = ft(T)
    tail += last / (2 - k)
    return (head + tail) / 2


GAM = 0.5772156649015329
X = 200_000
_div = {}


def divisor(n):
    if n not in _div:
        d = np.ones(X + 1, dtype=np.int64)
        d[0] = 0
        for _ in range(n - 1):
            new = np.zeros_like(d)
            for a in range(1, X + 1):
                new[a::a] += d[1:X // a + 1]
            d = new
        _div[n] = d
    return _div[n]


def main_poly(n):
    """D_n(x) = x P(ln x) + smaller terms; the constant of n=3 is fitted at x = X."""
    if n == 1:
        return np.polynomial.Polynomial([1.0])
    if n == 2:
        return np.polynomial.Polynomial([2 * GAM - 1, 1.0])
    c1 = 3 * GAM - 1
    c0 = divisor(3).sum() / X - (math.log(X) ** 2 / 2 + c1 * math.log(X))
    return np.polynomial.Polynomial([c0, c1, 0.5])


def gas(n, eps, mu):
    """Return (error, Z) for n primon gases (n = 1, 2, 3)."""
    beta = 1 + eps
    d = divisor(n)
    N = np.arange(1, X + 1, dtype=float)
    p = np.repeat(N ** (-beta), d[1:])
    q = sorted_products(p, mu)
    head = ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()
    zhead = p.sum()
    P = main_poly(n)
    dP = P.deriv()

    def lnN(E):
        return E + math.log(P(E))

    def density(x):
        return math.exp(-eps * x) * (P(x) + dP(x))

    def delta(x):
        base = P(x)
        return solve_shift(lambda t: math.log(P(x + t) / base), beta, mu)

    def ft(t):
        x = math.exp(t)
        return x * density(x) * math.expm1(-beta * delta(x) / 2) ** 2

    def fz(t):
        x = math.exp(t)
        return x * density(x)

    cuts = list(np.linspace(math.log(math.log(X)), math.log(60 / eps), 5))
    ztail = _pieces(cuts, fz)
    tail = _pieces(cuts, ft)
    Z = zhead + ztail
    return (head + tail) / (2 * Z), Z


def lattice(h, eps, mu, top=40.0, logmult=None, beta=None):
    """Levels m h; logmult(m) is the log multiplicity (None: the level is absent).
    Default multiplicity round(e^(m h)).  The two ladders are merged exactly; counts are held in units e^(scale)."""
    beta = 1 + eps if beta is None else beta
    if logmult is None:
        def logmult(m):
            return m * h if m * h >= 30 else math.log(max(1.0, round(math.exp(m * h))))
    M = int(top / (eps * h)) + 2
    lm = [logmult(m) for m in range(M)]
    P = [m for m in range(M) if lm[m] is not None]
    Q = sorted((m * h - math.log(t) / beta, m) for m in P for t in mu)
    i = j = 0
    scale = lm[P[0]]
    ra = 1.0
    rb = math.exp(lm[Q[0][1]] - scale)
    total = zed = 0.0
    while i < len(P) and j < len(Q):
        take = min(ra, rb)
        lp = -beta * P[i] * h
        lq = -beta * Q[j][0]
        a = math.exp(0.5 * (lp + scale))
        b = math.exp(0.5 * (lq + scale))
        total += take * (a - b) ** 2
        zed += take * a * a
        ra -= take
        rb -= take
        if ra <= 1e-12:
            i += 1
            if i >= len(P):
                break
            new = lm[P[i]]
            rb *= math.exp(scale - new)
            scale = new
            ra = 1.0
        if rb <= 1e-12 * math.exp(lm[Q[j][1]] - scale):
            j += 1
            if j < len(Q):
                rb = math.exp(lm[Q[j][1]] - scale)
    return total / (2 * zed)


XH = 2 - math.sqrt(3)                    # Hagedorn point of pure Yang-Mills on the three-sphere
HYM = -math.log(XH)


def yang_mills_counts(order=80):
    """Exact multiplicities d_m of the planar free theory: prod_n 1/(1 - z(x^n)), z = (6x^2-2x^3)/(1-x)^3."""
    z = [0] * (order + 1)
    for n in range(2, order + 1):
        c = lambda j: (j + 2) * (j + 1) // 2 if j >= 0 else 0     # coefficients of (1-x)^-3
        z[n] = 6 * c(n - 2) - 2 * c(n - 3)
    d = [1] + [0] * order
    for n in range(1, order // 2 + 1):
        zn = [(k * n, z[k]) for k in range(2, order // n + 1)]
        new = d[:]
        for m in range(1, order + 1):
            new[m] = d[m] + sum(c * new[m - s] for s, c in zn if s <= m)
        d = new
    return d


_ym = {}


def ym_logmult(m, order=80):
    if not _ym:
        _ym["d"] = yang_mills_counts(order)
        _ym["c"] = math.log(_ym["d"][order]) - order * HYM
    d = _ym["d"]
    if m <= order:
        return math.log(d[m]) if d[m] > 0 else None
    return _ym["c"] + m * HYM


def squarefree(limit=X):
    flag = np.ones(limit + 1, dtype=bool)
    flag[0] = False
    for a in range(2, int(limit ** 0.5) + 1):
        flag[a * a::a * a] = False
    return np.nonzero(flag)[0].astype(float)


def fermion(eps, mu):
    """Fermionic primon gas: levels ln N, N squarefree, N(E) = (6/pi^2) e^E + smaller."""
    beta = 1 + eps
    N = squarefree()
    p = N ** (-beta)
    q = sorted_products(p, mu)
    head = ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()
    zhead = p.sum()
    E0 = math.log(N[-1])
    c = 6 / math.pi ** 2
    M = sum(m ** (1 / beta) for m in mu)
    d = -math.log(M)
    tail = c * math.expm1(-beta * d / 2) ** 2 * math.exp(-eps * E0) / eps
    ztail = c * math.exp(-eps * E0) / eps
    Z = zhead + ztail
    return (head + tail) / (2 * Z), Z


def entropy(mu):
    return -sum(m * math.log(m) for m in mu)


CANTOR_ALPHA = math.log(2) / math.log(3)
_cantor = []


def cantor_levels(digits=20):
    """Energies alpha ln n of the n >= 1 with ternary digits 0 and 1, increasing."""
    if not _cantor:
        n = np.zeros(1, dtype=np.int64)
        for d in range(digits):
            n = np.concatenate([n, n + 3 ** d])
        _cantor.append(CANTOR_ALPHA * np.log(n[1:].astype(float)))
    return _cantor[0]


def _flat_products(p, m):
    """q_r = p_ceil(r/m) / m; m may be any real number >= 1 (used for the limit curve)."""
    idx = np.ceil(np.arange(1, len(p) + 1) / m).astype(np.int64) - 1
    return p[idx] / m


def cantor_error(m, eps, top=18):
    """Error at beta = 1 + eps for a flat target; beyond rank 2^(top+1) the block sums repeat with factor 2^(-eps)."""
    E = cantor_levels()
    p = np.exp(-(1 + eps) * E)
    q = _flat_products(p, m) if eps == 0 else -np.sort(-np.repeat(p / m, int(m))[: len(p)])
    t = (np.sqrt(p) - np.sqrt(q)) ** 2
    lo, hi = 2 ** top - 1, 2 ** (top + 1) - 1
    r = 2.0 ** (-eps)
    tail = r / (1 - r)
    return (t[:hi].sum() + t[lo:hi].sum() * tail) / (2 * (p[:hi].sum() + p[lo:hi].sum() * tail))


def cantor_limit(m, top=18):
    """The limit L from one block of ranks at beta = 1."""
    E = cantor_levels()
    p = np.exp(-E)
    q = _flat_products(p, m)
    lo, hi = 2 ** top - 1, 2 ** (top + 1) - 1
    return ((np.sqrt(p[lo:hi]) - np.sqrt(q[lo:hi])) ** 2).sum() / (2 * p[lo:hi].sum())


def cantor_ratio(beta, tau, top=18):
    """|Z(beta + i tau)| / Z(beta) for the Cantor gas; later blocks repeat with factor 2^(1-beta) 2^(-i tau)."""
    E = cantor_levels()
    lo, hi = 2 ** top - 1, 2 ** (top + 1) - 1
    tau = np.atleast_1d(tau)
    out = []
    for x in np.concatenate([[0.0], tau]):
        w = np.exp(-(beta + 1j * x) * E[:hi])
        r = 2.0 ** (1 - beta) * np.exp(-1j * x * math.log(2))
        out.append(w.sum() + w[lo:].sum() * r / (1 - r))
    out = np.array(out)
    return np.abs(out[1:]) / abs(out[0])


def zeta(s, N=2000):
    """Riemann zeta by Euler-Maclaurin, for Re s > 1 and moderate |Im s|."""
    n = np.arange(1, N, dtype=float)
    head = np.exp(-s * np.log(n)).sum()
    return (head + N ** (1 - s) / (s - 1) + 0.5 * N ** (-s) + s * N ** (-s - 1) / 12
            - s * (s + 1) * (s + 2) * N ** (-s - 3) / 720)


def bound(ratio, mu_sum, s):
    """Lower bound on 1 - F: ratio = |sum p^(1+is)|, mu_sum = sum mu^(1+is)."""
    return (ratio * abs(1 - mu_sum)) ** 2 / (8 * (1 + s * s))


def _cantor_T(x, lo=-52):
    """Ternary reading of the binary expansion of x > 0: sum of 3^i over the set bits 2^i of x."""
    x = np.asarray(x, dtype=float)
    T = np.zeros_like(x)
    for i in range(lo, int(math.floor(math.log2(x.max()))) + 1):
        T += np.floor(x * 2.0 ** (-i)) % 2 * 3.0 ** i
    return T


def cantor_limit_exact(m, grid=2 ** 20):
    """Limit of the error of the Cantor gas at beta -> 1 for a flat target of (real) rank m >= 1:
    one block of ranks, p(u) = T(u)^(-alpha), q(u) = p(u/m)/m, 1 <= u < 2 (rank r = u 2^K, K large)."""
    u = 1 + (np.arange(grid) + 0.5) / grid
    W = lambda x: _cantor_T(x) ** (-CANTOR_ALPHA)
    w, q = W(u), W(u / m) / m
    return ((np.sqrt(w) - np.sqrt(q)) ** 2).mean() / (2 * w.mean())
