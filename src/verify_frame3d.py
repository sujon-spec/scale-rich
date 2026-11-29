"""
Verification of the 3D frame solver.  It is our own code, so it earns trust
against closed-form answers before it is used for anything.

F1  axial          -- a bar under end load, PL/(EA)
F2  cantilever     -- tip deflection PL^3/(3EI) + PL/(G A_s), both planes
F3  torsion        -- twist TL/(GJ) with the square torsion constant
F4  rigid body     -- six and only six zero eigenvalues for a free frame
F5  frame indifference -- rotating a whole structure cannot change its energy
F6  cubic lattice  -- E/Es = rho/3 for a simple cubic lattice in tension
"""

import numpy as np
import scipy.sparse.linalg as spl

import frame3d as f3


def verdict(name, got, want, tol, absolute=False):
    err = abs(got - want) if absolute else abs(got - want) / (abs(want) or 1.0)
    ok = err <= tol
    print("  %-52s got %-14.8g want %-14.8g err %8.2e  %s"
          % (name, got, want, err, "PASS" if ok else "FAIL"))
    return ok


E, NU = 1.0, 0.3
G = E / (2 * (1 + NU))
ok = []

# ---------------------------------------------------------------- F1
print("F1  axial bar")
L, tau = 2.0, 0.05
fr = f3.Frame3D(nodes=np.array([[0, 0, 0], [L, 0, 0]], float),
                elements=[(0, 1)], thickness=np.array([tau]), E=E, nu=NU)
K = fr.assemble()
fixed = np.arange(6)
u = np.zeros(12)
P = 1e-4
f = np.zeros(12)
f[6] = P
free = np.arange(6, 12)
u[free] = spl.spsolve(K[free][:, free].tocsc(), f[free])
ok.append(verdict("tip extension", u[6], P * L / (E * tau ** 2), 1e-10))

# ---------------------------------------------------------------- F2
print("\nF2  cantilever tip deflection, both bending planes")
A = tau ** 2
I = tau ** 4 / 12.0
As = f3.KAPPA * A
want = P * L ** 3 / (3 * E * I) + P * L / (G * As)
for comp, name in ((1, "load along local y"), (2, "load along local z")):
    f = np.zeros(12)
    f[6 + comp] = P
    u = np.zeros(12)
    u[free] = spl.spsolve(K[free][:, free].tocsc(), f[free])
    ok.append(verdict(name, u[6 + comp], want, 1e-9))

# ---------------------------------------------------------------- F3
print("\nF3  torsion")
T = 1e-6
f = np.zeros(12)
f[9] = T
u = np.zeros(12)
u[free] = spl.spsolve(K[free][:, free].tocsc(), f[free])
J = f3.J_SQUARE * tau ** 4
ok.append(verdict("twist angle", u[9], T * L / (G * J), 1e-10))

# ---------------------------------------------------------------- F4
print("\nF4  rigid-body modes of a free frame")
lat = f3.cubic_lattice(2, 0.1)
Kf = lat.assemble().toarray()
w = np.linalg.eigvalsh(Kf)
scale = max(abs(w).max(), 1e-30)
n_zero = int(np.sum(np.abs(w) < 1e-9 * scale))
ok.append(verdict("number of zero eigenvalues", n_zero, 6, 0, absolute=True))
ok.append(verdict("smallest non-zero eigenvalue is positive",
                  float(np.sort(w)[6] > 0), 1.0, 0, absolute=True))

# ---------------------------------------------------------------- F5
print("\nF5  frame indifference")
rng = np.random.default_rng(0)
base = f3.cubic_lattice(3, 0.08)
th = rng.random(len(base.elements)) * 0.02 + 0.01
base.thickness = th
disp = rng.standard_normal(6 * len(base.nodes)) * 1e-3
e0 = float(disp @ (base.assemble() @ disp))
# rotate the structure and the displacement field by the same rotation
ang = 0.7
c, s = np.cos(ang), np.sin(ang)
R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
rot = f3.Frame3D(nodes=base.nodes @ R.T, elements=base.elements,
                 thickness=th, E=E, nu=NU)
d2 = disp.reshape(-1, 6).copy()
d2[:, :3] = d2[:, :3] @ R.T
d2[:, 3:] = d2[:, 3:] @ R.T
d2 = d2.ravel()
e1 = float(d2 @ (rot.assemble() @ d2))
ok.append(verdict("strain energy under rotation", e1, e0, 1e-10))

# ---------------------------------------------------------------- F6
print("\nF6  simple cubic lattice in tension, E/Es = rho/3")
for n, tl in ((6, 0.04), (8, 0.03), (10, 0.025)):
    lat = f3.cubic_lattice(n, tl)
    r = f3.tensile_test(lat, axis=2)
    # bars parallel to the load: (n+1)^2 of them per layer, one family of three
    h = 1.0 / n
    rho_axial = (n + 1) ** 2 * (tl * h) ** 2 * 1.0
    ok.append(verdict("n=%2d  E vs axial-bar area fraction" % n,
                      r["E"], rho_axial * E, 2e-9))

print("\n%d/%d checks passed" % (sum(1 for v in ok if v), len(ok)))
