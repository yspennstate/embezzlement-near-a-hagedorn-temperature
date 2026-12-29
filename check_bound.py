"""The general bound against exact errors: random catalysts, the Cantor gas, a lattice spectrum."""
import math

import numpy as np

import hag

rng = np.random.default_rng(1)
worst = 0.0
for trial in range(4000):
    n, m = int(rng.integers(1, 40)), int(rng.integers(2, 6))
    p = np.sort(rng.dirichlet(np.full(n, rng.uniform(0.1, 3))))[::-1]
    mu = rng.dirichlet(np.full(m, rng.uniform(0.3, 3)))
    q = np.sort(np.outer(p, mu).ravel())[::-1]
    pp = np.concatenate([p, np.zeros(len(q) - n)])
    err = 0.5 * ((np.sqrt(pp) - np.sqrt(q)) ** 2).sum()
    s = float(rng.uniform(-30, 30))
    P = (p[p > 0] ** (1 + 1j * s)).sum()
    low = hag.bound(abs(P), (mu ** (1 + 1j * s)).sum(), s)
    worst = max(worst, low / err)
print("random catalysts: largest bound/error = %.4f (must not exceed 1)" % worst)

for m in (2, 3, 5):
    for ell in (1, 2):
        tau = 2 * math.pi * ell / math.log(2)
        eps = 3e-6
        ratio = float(hag.cantor_ratio(1 + eps, tau)[0])
        s = tau / (1 + eps)
        low = hag.bound(ratio, m * (1 / m) ** (1 + 1j * s), s)
        print("Cantor m=%d l=%d: bound %.3e, error %.3e" % (m, ell, low, hag.cantor_error(m, eps)))
for m in (3, 33, 129, 513, 2049):
    print("Cantor limit rank %d (one block, exact): %.7f" % (m, hag.cantor_limit_exact(m)))
