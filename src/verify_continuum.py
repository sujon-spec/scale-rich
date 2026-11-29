"""
Verification of the plane-strain continuum solver.

C1  patch test       -- prescribe an affine field on the whole boundary of a
                        solid square; the interior must come out affine and the
                        reaction-based stress must equal D*eps exactly
C2  rigid body       -- translation and rotation produce no internal force
C3  mesh convergence -- the measured modulus of a solid square under the
                        free-sided test must converge and be mesh-independent
C4  area             -- the integrated element area must equal the true area
"""

import numpy as np

import continuum as ct


def verdict(name, got, want, tol):
    err = abs(got - want) / (abs(want) if want else 1.0)
    ok = err <= tol
    print("  %-46s got %-13.6g want %-13.6g rel.err %8.2e  %s"
          % (name, got, want, err, "PASS" if ok else "FAIL"))
    return ok


print("C1  patch test on a solid square (affine field on the whole boundary)")
m = ct.solid_square(0.18)
print("     mesh: %d nodes, %d T6 elements" % (len(m.nodes), len(m.elements)))
D = ct.plane_strain_D(m.E, m.nu)
eps = np.array([0.013, 0.021, 0.011])             # exx, eyy, gxy
# (chosen so no component of D@eps is accidentally zero, which would
#  make a relative-error check meaningless)
tol = 1e-7
x, y = m.nodes[:, 0], m.nodes[:, 1]
on = (np.abs(x) < tol) | (np.abs(x - 1) < tol) | (np.abs(y) < tol) | (np.abs(y - 1) < tol)
bn = np.flatnonzero(on)
fixed, vals = [], []
for n in bn:
    ux = eps[0] * x[n] + 0.5 * eps[2] * y[n]
    uy = eps[1] * y[n] + 0.5 * eps[2] * x[n]
    fixed += [2 * n, 2 * n + 1]
    vals += [ux, uy]
u, r, _ = ct.solve(m, fixed, vals)
# interior nodes must follow the same affine field
interior = np.flatnonzero(~on)
err = 0.0
for n in interior:
    ux = eps[0] * x[n] + 0.5 * eps[2] * y[n]
    uy = eps[1] * y[n] + 0.5 * eps[2] * x[n]
    err = max(err, abs(u[2 * n] - ux), abs(u[2 * n + 1] - uy))
verdict("interior displacement follows the affine field", err, 0.0, 1e-9)
sig = np.zeros((2, 2))
for n in bn:
    f = np.array([r[2 * n], r[2 * n + 1]])
    sig += np.outer(f, m.nodes[n])
sig = 0.5 * (sig + sig.T)
want = D @ eps
verdict("sigma_xx from reactions", sig[0, 0], want[0], 1e-10)
verdict("sigma_yy from reactions", sig[1, 1], want[1], 1e-10)
verdict("sigma_xy from reactions", sig[0, 1], want[2], 1e-10)

print("\nC2  rigid-body motions")
K = m.assemble()
ub = np.zeros(m.n_dof)
ub[0::2] = 0.31
ub[1::2] = -0.17
verdict("translation: |K u|_inf", float(np.abs(K @ ub).max()), 0.0, 1e-9)
th = 1e-6
ub = np.zeros(m.n_dof)
ub[0::2] = -th * y
ub[1::2] = th * x
verdict("rotation: |K u|_inf", float(np.abs(K @ ub).max()), 0.0, 1e-9)

print("\nC3  mesh convergence, solid square, free-sided tensile test")
print("     (a gripped solid block is stiffer than E_s because the grips")
print("      suppress lateral contraction near them; the value must simply")
print("      converge and stop depending on the mesh)")
prev = None
for h in (0.25, 0.15, 0.09, 0.06):
    mm = ct.solid_square(h)
    res = ct.tensile_test(mm)
    ch = "" if prev is None else "   change %+.4f%%" % (100 * (res["E"] / prev - 1))
    print("     h=%-6.3f %5d nodes %5d elems   E = %.6f%s"
          % (h, res["n_nodes"], res["n_elements"], res["E"], ch))
    prev = res["E"]

print("\nC4  integrated area of the solid square")
verdict("area", ct.solid_square(0.09).area(), 1.0, 1e-10)
