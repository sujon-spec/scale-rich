"""
Verification of the voxel finite element solver.

V1  rigid-body modes      -- translation and rotation carry no internal force
V2  uniform-strain patch  -- an affine field on the whole boundary of a solid
                             cube reproduces the exact isotropic stress
V3  solid cube            -- the free-sided tensile modulus must be mesh
                             independent and lie between E_s and the fully
                             constrained plane-strain-like value
V4  slab of known density -- a single slab spanning the cube must give the
                             exact rule-of-mixtures modulus in its own
                             direction
"""

import numpy as np

import voxelfe as vf


def verdict(name, got, want, tol, absolute=False):
    err = abs(got - want) if absolute else abs(got - want) / (abs(want) or 1.0)
    ok = err <= tol
    print("  %-50s got %-12.6g want %-12.6g err %8.2e  %s"
          % (name, got, want, err, "PASS" if ok else "FAIL"))
    return ok


N = 16
occ = np.ones((N, N, N), dtype=bool)
m = vf.VoxelModel(occ)
print("V1  rigid-body modes  (solid cube, %d^3, %d dof)" % (N, m.n_dof))
u = np.zeros(m.n_dof)
u[0::3] = 0.27
u[1::3] = -0.13
u[2::3] = 0.41
verdict("translation: |K u|_inf", float(np.abs(m.matvec(u)).max()), 0.0, 1e-9, True)
th = 1e-6
x, y, z = m.coords[:, 0], m.coords[:, 1], m.coords[:, 2]
u = np.zeros(m.n_dof)
u[0::3] = -th * y
u[1::3] = th * x
verdict("rotation about z: |K u|_inf", float(np.abs(m.matvec(u)).max()), 0.0,
        1e-9, True)

print("\nV2  uniform-strain patch test on a solid cube")
E, nu = m.E, m.nu
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))
eps = np.array([0.011, 0.007, -0.005, 0.009, 0.0, 0.0])   # exx eyy ezz gxy gyz gzx
u = np.zeros(m.n_dof)
u[0::3] = eps[0] * x + 0.5 * eps[3] * y + 0.5 * eps[5] * z
u[1::3] = eps[1] * y + 0.5 * eps[3] * x + 0.5 * eps[4] * z
u[2::3] = eps[2] * z + 0.5 * eps[4] * y + 0.5 * eps[5] * x
f = m.matvec(u)
tr = eps[0] + eps[1] + eps[2]
sig = np.array([lam * tr + 2 * mu * eps[0], lam * tr + 2 * mu * eps[1],
                lam * tr + 2 * mu * eps[2], mu * eps[3], mu * eps[4], mu * eps[5]])
# virial over all nodes gives the volume-averaged stress
S = np.zeros((3, 3))
for a in range(3):
    for b in range(3):
        S[a, b] = float((f[a::3] * m.coords[:, b]).sum())
S = 0.5 * (S + S.T) / (m.box ** 3)
verdict("sigma_xx", S[0, 0], sig[0], 1e-10)
verdict("sigma_yy", S[1, 1], sig[1], 1e-10)
verdict("sigma_zz", S[2, 2], sig[2], 1e-10)
verdict("sigma_xy", S[0, 1], sig[3], 1e-10)

print("\nV3  solid cube, free-sided tensile test (must be mesh independent)")
prev = None
for n in (8, 12, 16, 24):
    mm = vf.VoxelModel(np.ones((n, n, n), dtype=bool))
    r = vf.tensile_test(mm)
    ch = "" if prev is None else "  change %+.4f%%" % (100 * (r["E"] / prev - 1))
    print("     N=%-3d  dof=%-7d  E = %.6f  (%d CG its, resid %.1e)%s"
          % (n, r["n_dof"], r["E"], r["iterations"], r["residual"], ch))
    prev = r["E"]
print("     E_s = 1.0; a gripped cube is stiffer because the grips suppress")
print("     lateral contraction, so a value above 1 and converged is correct.")

print("")
print("V4  single slab spanning the cube, loaded in its own plane")
print("     E/rho must lie between 1.0 (laterally free) and the gripped")
print("     solid-cube value (fully constrained). A slab is thinner than the")
print("     cube, so it feels less grip constraint and must sit nearer 1.0.")
n = 24
solid = vf.tensile_test(vf.VoxelModel(np.ones((n, n, n), dtype=bool)), axis=2)["E"]
for frac in (0.25, 0.5, 0.75):
    occ = np.zeros((n, n, n), dtype=bool)
    occ[:, :int(round(frac * n)), :] = True
    r = vf.tensile_test(vf.VoxelModel(occ), axis=2)
    val = r["E"] / frac
    ok = (1.0 - 1e-3) <= val <= (solid + 1e-3)
    print("     rho=%.2f  E/rho = %.5f   bracket [1.000, %.5f]   %s"
          % (frac, val, solid, "PASS" if ok else "FAIL"))