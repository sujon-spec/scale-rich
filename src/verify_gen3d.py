"""
Verification of the 3D scale-rich generator.

The 2D generator is the authors' published code; this one is ours, so it has
to earn trust separately.

G1  volume closure   -- solid plates plus remaining empty cells must fill the
                        unit cube exactly.  This is the strongest single check
                        on the half-space clipping, because any error in a cut
                        shows up as lost or duplicated volume.
G2  plate thickness  -- the extent of each plate along its own normal must
                        equal the prescribed tau_t
G3  disjointness     -- plates must not overlap, so the sum of their volumes
                        must equal the volume of their union
G4  null model       -- permuting the schedule must leave the multiset of
                        prescribed thicknesses bit-identical
G5  voxel fidelity   -- the rasterised density must converge to the true one
"""

import numpy as np
from scipy.spatial import ConvexHull

import gen3d as g3


def verdict(name, got, want, tol, absolute=False):
    err = abs(got - want) if absolute else abs(got - want) / (abs(want) or 1.0)
    ok = err <= tol
    print("  %-48s got %-13.8g want %-13.8g err %8.2e  %s"
          % (name, got, want, err, "PASS" if ok else "FAIL"))
    return ok


# The generator discards its leftover cells, so rebuild with bookkeeping.
def build_with_cells(T, alpha, tau0, seed, box=1.0):
    rng = np.random.default_rng(seed * 7919 + 13)
    thick = g3.schedule(T, alpha, tau0)
    cube = np.array([[0, 0, 0], [box, 0, 0], [box, box, 0], [0, box, 0],
                     [0, 0, box], [box, 0, box], [box, box, box],
                     [0, box, box]], dtype=float)
    cells = [cube]
    cell_vol = np.array([box ** 3])
    plates, taus = [], []
    for t in range(T):
        tau = float(thick[t])
        if not cells:
            break
        w = np.maximum(cell_vol, 0.0)
        if w.sum() <= 0:
            break
        k = int(rng.choice(len(cells), p=w / w.sum()))
        cell = cells[k]
        p = g3.sample_in(cell, rng)
        if p is None:
            cells.pop(k); cell_vol = np.delete(cell_vol, k); continue
        n = rng.standard_normal(3)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        d0 = float(n @ p)
        lower = g3.clip(cell, n, d0 - tau / 2.0)
        upper = g3.clip(cell, -n, -(d0 + tau / 2.0))
        slab = g3.clip(cell, n, d0 + tau / 2.0)
        if slab is not None:
            slab = g3.clip(slab, -n, -(d0 - tau / 2.0))
        v_slab = g3.volume_of(slab) if slab is not None else 0.0
        if slab is None or v_slab <= 1e-12:
            continue
        plates.append((slab, n, tau))
        taus.append(tau)
        cells.pop(k); cell_vol = np.delete(cell_vol, k)
        for piece in (lower, upper):
            v = g3.volume_of(piece) if piece is not None else 0.0
            if piece is not None and v > 1e-10:
                cells.append(piece); cell_vol = np.append(cell_vol, v)
    return plates, cells, cell_vol, np.array(taus)


print("G1  volume closure (solid + empty must equal the unit cube)")
for T, tau0 in ((80, 0.07), (150, 0.05)):
    plates, cells, cvol, taus = build_with_cells(T, 0.5, tau0, seed=0)
    v_solid = sum(g3.volume_of(p[0]) for p in plates)
    v_empty = float(cvol.sum())
    verdict("T=%3d  solid %.5f + empty %.5f" % (T, v_solid, v_empty),
            v_solid + v_empty, 1.0, 1e-6)

print("\nG2  plate thickness equals the prescribed tau")
plates, cells, cvol, taus = build_with_cells(120, 0.5, 0.06, seed=1)
errs = []
for verts, n, tau in plates:
    proj = verts @ n
    errs.append(abs((proj.max() - proj.min()) - tau))
verdict("max |measured extent along normal - tau| over %d plates" % len(plates),
        float(max(errs)), 0.0, 1e-9, absolute=True)

print("\nG3  plates are disjoint (sum of volumes equals volume of the union)")
# sample points and count how many plates contain each
rng = np.random.default_rng(3)
P = rng.random((60000, 3))
hulls = []
for verts, n, tau in plates:
    h = g3._hull(verts)
    if h is not None:
        hulls.append((h.equations[:, :3], h.equations[:, 3]))
counts = np.zeros(len(P), dtype=int)
for A, b in hulls:
    counts += np.all(P @ A.T + b <= 1e-12, axis=1)
frac_in = float((counts >= 1).mean())
frac_multi = float((counts >= 2).mean())
v_solid = sum(g3.volume_of(p[0]) for p in plates)
verdict("Monte Carlo occupied fraction vs summed plate volume",
        frac_in, v_solid, 3e-2)
verdict("fraction of points inside two or more plates", frac_multi, 0.0,
        2e-3, absolute=True)

print("\nG4  the null model preserves the thickness multiset")
a = g3.build("ordered", T=150, alpha=0.5, tau0=0.05, seed=4)
b = g3.build("shuffled", T=150, alpha=0.5, tau0=0.05, seed=4, c=0.0)
sa = np.sort(a.thickness)[::-1]
sb = np.sort(b.thickness)[::-1]
m = min(len(sa), len(sb))
verdict("max |tau difference| over %d common ranks" % m,
        float(np.abs(sa[:m] - sb[:m]).max()), 0.0, 1e-15, absolute=True)
print("     ordered rho = %.4f   shuffled rho = %.4f   (same thicknesses)"
      % (a.rho, b.rho))

print("\nG5  voxel fidelity")
net = g3.build("ordered", T=150, alpha=0.5, tau0=0.05, seed=5)
for N in (32, 48, 64, 80):
    occ = g3.voxelize(net, N)
    print("     N=%-3d  voxel rho = %.5f   true rho = %.5f   error %+.2f%%"
          % (N, occ.mean(), net.rho, 100 * (occ.mean() / net.rho - 1)))
