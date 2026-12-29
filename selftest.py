"""Checks of hag.py against independent facts before any figure is drawn."""
import math

import numpy as np

import hag

flat = [0.5, 0.5]
S = hag.entropy(flat)
for k in (3.0, 4.0):
    for eps in (0.01, 0.001):
        e, Z = hag.model(k, eps, flat)
        print("k %g eps %g ratio %.4f Z eps^k/(k^(1-k) Gamma(k)) %.4f" %
              (k, eps, e * 8 * (k - 2) / (S * eps) ** 2, Z * eps ** k / (k ** (1 - k) * math.gamma(k))))
for k in (0.5, 1.0, 1.5):
    W = hag.model_W(k, flat)
    for eps in (0.003, 0.0001):
        e, Z = hag.model(k, eps, flat)
        print("k %g eps %g Z err %.6f W %.6f" % (k, eps, e * Z, W))
# primon gas against the closed sum c_m / 2
r = np.arange(1, 4_000_001, dtype=float)
W2 = ((r ** -0.5 - (2 * np.ceil(r / 2)) ** -0.5) ** 2).sum() / 2
e, Z = hag.gas(1, 1e-5, flat)
print("primon Z err %.6f c_2/2 %.6f" % (e * Z, W2))
# lattice spectrum: the error must stay above (1/2) sum mu (1-e^(-d/2))^2
h = 1.0
bound = sum(m * (1 - math.exp(-min((-math.log(m)) % h, h - (-math.log(m)) % h) / 2)) ** 2 for m in flat) / 2
for eps in (0.3, 0.1, 0.03, 0.01):
    print("lattice eps %g err %.5f lower bound %.5f" % (eps, hag.lattice(h, eps, flat), bound))
