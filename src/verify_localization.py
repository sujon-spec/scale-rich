"""
Verification of the localization index.

L1  one strip        -- damage confined to a single strip must give L = 1
L2  perfectly spread -- equal mass in every strip must give L = 0
L3  scale invariance -- multiplying every broken mass by a constant cannot
                        change L
L4  baseline is unbiased -- a crack actually drawn from the null distribution
                        must give L* close to zero, which is the property that
                        makes L* interpretable
L5  a single strip beats the baseline -- L* = 1 for a one-strip crack
"""

import numpy as np

import localization as lz

M = lz.M_STRIPS


def verdict(name, got, want, tol):
    ok = abs(got - want) <= tol
    print("  %-52s got %-12.6g want %-12.6g  %s"
          % (name, got, want, "PASS" if ok else "FAIL"))
    return ok


res = []
rng = np.random.default_rng(0)

print("L1  all damage in one strip")
n = 30
xy = np.column_stack([rng.random(n), np.full(n, 0.5 / M + 1e-6)])
w = rng.random(n) + 0.1
res.append(verdict("L after %d breaks in strip 0" % n,
                   lz.strip_localization(xy, w, M=M)[-1], 1.0, 1e-12))

print("\nL2  equal mass in every strip")
ys = (np.arange(M) + 0.5) / M
xy = np.column_stack([np.full(M, 0.5), ys])
w = np.ones(M)
res.append(verdict("L after one equal break per strip",
                   lz.strip_localization(xy, w, M=M)[-1], 0.0, 1e-12))

print("\nL3  invariance to the mass scale")
n = 40
xy = np.column_stack([rng.random(n), rng.random(n)])
w = rng.random(n) + 0.05
a = lz.strip_localization(xy, w, M=M)[-1]
b = lz.strip_localization(xy, 1000.0 * w, M=M)[-1]
res.append(verdict("L unchanged under a factor of 1000", b, a, 1e-12))

print("\nL4  the random baseline is unbiased")
# draw cracks from exactly the null the baseline assumes, and check that the
# mean excess localization comes out at zero
counts = np.array([40, 55, 30, 48, 61, 36], dtype=float)[:M]
if len(counts) < M:
    counts = np.resize(counts, M)
p = counts / counts.sum()
masses = rng.random(25) + 0.05
base = lz.random_baseline(counts, masses, M=M, trials=400)
vals = []
for _ in range(400):
    idx = rng.choice(M, size=len(masses), p=p)
    y = (idx + 0.5) / M
    xy = np.column_stack([np.full(len(masses), 0.5), y])
    L = lz.strip_localization(xy, masses, M=M)
    vals.append(lz.excess(L, base)[-1])
res.append(verdict("mean L* of a genuinely random crack",
                   float(np.mean(vals)), 0.0, 0.03))

print("\nL5  a one-strip crack against the same baseline")
xy = np.column_stack([np.full(len(masses), 0.5),
                      np.full(len(masses), 0.5 / M)])
L = lz.strip_localization(xy, masses, M=M)
res.append(verdict("L* of a crack confined to one strip",
                   float(lz.excess(L, base)[-1]), 1.0, 1e-9))

print("\n%d/%d checks passed" % (sum(1 for v in res if v), len(res)))
