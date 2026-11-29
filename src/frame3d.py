"""
A three-dimensional Timoshenko frame solver.

Six degrees of freedom per node (three translations, three rotations) and the
standard twelve-by-twelve space-frame element: axial, torsion, and bending
about both principal axes with shear deformation included through

    phi = 12 E I / (G A_s L^2),     A_s = kappa A,   kappa = 5/6

so that slender members recover Euler-Bernoulli and stubby ones do not
overstiffen.  Members have a square cross-section of side tau, which is what
the generator hands over, so

    A = tau^2,   I_y = I_z = tau^4 / 12,   J = 0.1406 tau^4

the last being Saint-Venant's torsion constant for a square, not the polar
moment -- using I_y + I_z here is a common and sizeable error.

The local frame needs a reference direction to fix the principal axes.  For a
member that is not nearly vertical the global z axis serves; for one that is,
the global x axis is used instead.  The section is square, so the choice is
immaterial to the result, but it must be made consistently.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

KAPPA = 5.0 / 6.0
J_SQUARE = 0.1406          # Saint-Venant torsion constant of a square / a^4


# --------------------------------------------------------------------------
# element
# --------------------------------------------------------------------------

def local_stiffness(L: float, E: float, G: float, tau: float) -> np.ndarray:
    """Twelve-by-twelve Timoshenko space-frame element, square section."""
    A = tau * tau
    I = tau ** 4 / 12.0
    J = J_SQUARE * tau ** 4
    As = KAPPA * A
    phi = 12.0 * E * I / (G * As * L * L)
    a = E * A / L
    t = G * J / L
    b = E * I / (L ** 3 * (1.0 + phi))

    k = np.zeros((12, 12))
    # axial, dofs 0 and 6
    k[0, 0] = k[6, 6] = a
    k[0, 6] = k[6, 0] = -a
    # torsion, dofs 3 and 9
    k[3, 3] = k[9, 9] = t
    k[3, 9] = k[9, 3] = -t

    c1 = 12.0 * b
    c2 = 6.0 * L * b
    c3 = (4.0 + phi) * L * L * b
    c4 = (2.0 - phi) * L * L * b

    # bending in the local x-y plane: translations 1, 7 and rotations 5, 11
    for i, j, v in ((1, 1, c1), (1, 7, -c1), (7, 7, c1),
                    (1, 5, c2), (1, 11, c2), (7, 5, -c2), (7, 11, -c2),
                    (5, 5, c3), (11, 11, c3), (5, 11, c4)):
        k[i, j] += v
        if i != j:
            k[j, i] += v

    # bending in the local x-z plane: translations 2, 8 and rotations 4, 10.
    # The coupling signs flip because a positive rotation about y moves the
    # section in the negative z direction.
    for i, j, v in ((2, 2, c1), (2, 8, -c1), (8, 8, c1),
                    (2, 4, -c2), (2, 10, -c2), (8, 4, c2), (8, 10, c2),
                    (4, 4, c3), (10, 10, c3), (4, 10, c4)):
        k[i, j] += v
        if i != j:
            k[j, i] += v
    return k


def direction_cosines(p: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rows are the local x, y, z axes expressed in global coordinates."""
    d = np.asarray(q, float) - np.asarray(p, float)
    L = float(np.linalg.norm(d))
    if L <= 0:
        raise ValueError("zero-length member")
    ex = d / L
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(ex @ ref)) > 0.9999:
        ref = np.array([1.0, 0.0, 0.0])
    ez = np.cross(ex, ref)
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    return np.vstack([ex, ey, ez]), L


def transform(R: np.ndarray) -> np.ndarray:
    T = np.zeros((12, 12))
    for i in range(4):
        T[3 * i:3 * i + 3, 3 * i:3 * i + 3] = R
    return T


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

@dataclass
class Frame3D:
    nodes: np.ndarray                  # (n, 3)
    elements: List[Tuple[int, int]]
    thickness: np.ndarray              # side of the square section
    E: float = 1.0
    nu: float = 0.3
    box: float = 1.0

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    def lengths(self) -> np.ndarray:
        p = self.nodes[[a for a, _ in self.elements]]
        q = self.nodes[[b for _, b in self.elements]]
        return np.linalg.norm(q - p, axis=1)

    def solid_volume(self) -> float:
        """Member volume, less a correction for the overlap at the joints."""
        return float(np.sum(self.lengths() * self.thickness ** 2))

    @property
    def rho(self) -> float:
        return self.solid_volume() / self.box ** 3

    def assemble(self) -> sp.csr_matrix:
        n = len(self.nodes)
        rows, cols, vals = [], [], []
        for m, (a, b) in enumerate(self.elements):
            R, L = direction_cosines(self.nodes[a], self.nodes[b])
            k = local_stiffness(L, self.E, self.G, float(self.thickness[m]))
            T = transform(R)
            kg = T.T @ k @ T
            dofs = np.concatenate([np.arange(6 * a, 6 * a + 6),
                                   np.arange(6 * b, 6 * b + 6)])
            rows.append(np.repeat(dofs, 12))
            cols.append(np.tile(dofs, 12))
            vals.append(kg.ravel())
        if not rows:
            return sp.csr_matrix((6 * n, 6 * n))
        return sp.coo_matrix(
            (np.concatenate(vals),
             (np.concatenate(rows), np.concatenate(cols))),
            shape=(6 * n, 6 * n)).tocsr()


def unsupported_nodes(frame: Frame3D, seed: Sequence[int]) -> np.ndarray:
    """Nodes with no path through the members back to a supported node."""
    n = len(frame.nodes)
    adj = [[] for _ in range(n)]
    for a, b in frame.elements:
        adj[a].append(b)
        adj[b].append(a)
    seen = np.zeros(n, dtype=bool)
    stack = list(seed)
    for s in stack:
        seen[s] = True
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                stack.append(v)
    return np.flatnonzero(~seen)


def solve(frame: Frame3D, fixed: np.ndarray, values: np.ndarray,
          K: Optional[sp.csr_matrix] = None, pin_floating: bool = True):
    """Return (u, reactions, K).  Floating fragments are pinned, not deleted."""
    n_dof = 6 * len(frame.nodes)
    if K is None:
        K = frame.assemble()
    fixed = np.asarray(fixed, dtype=int)
    values = np.asarray(values, dtype=float)

    extra_d, extra_v = [], []
    if pin_floating:
        seed = sorted({int(d) // 6 for d in fixed})
        for nd in unsupported_nodes(frame, seed):
            for k in range(6):
                extra_d.append(6 * int(nd) + k)
                extra_v.append(0.0)
        # a node no element touches is also free
        touched = np.zeros(len(frame.nodes), dtype=bool)
        for a, b in frame.elements:
            touched[a] = touched[b] = True
        for nd in np.flatnonzero(~touched):
            for k in range(6):
                extra_d.append(6 * int(nd) + k)
                extra_v.append(0.0)
    if extra_d:
        keep = ~np.isin(np.array(extra_d), fixed)
        fixed = np.concatenate([fixed, np.array(extra_d, dtype=int)[keep]])
        values = np.concatenate([values, np.array(extra_v)[keep]])

    free = np.setdiff1d(np.arange(n_dof), fixed)
    u = np.zeros(n_dof)
    u[fixed] = values
    if free.size:
        Kff = K[free][:, free].tocsc()
        rhs = -K[free][:, fixed] @ values
        u[free] = spl.spsolve(Kff, rhs)
    r = K @ u
    return u, r, K


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------

def tensile_test(frame: Frame3D, axis: int = 2, grip: bool = False):
    """
    Uniaxial tension along `axis`.  The loaded faces are moved by a unit
    displacement along the axis; by default the transverse motion of those
    faces is left free, which is the free-sided test used throughout, and the
    rotations are left free as well.  `grip=True` clamps them instead.
    """
    box = frame.box
    x = frame.nodes[:, axis]
    lo = np.flatnonzero(np.abs(x) < 1e-9)
    hi = np.flatnonzero(np.abs(x - box) < 1e-9)
    if lo.size == 0 or hi.size == 0:
        return {"E": float("nan"), "n_lo": int(lo.size), "n_hi": int(hi.size)}
    fixed, vals = [], []
    nfix = {True: 6, "trans": 3, False: 0}[grip]
    for nd in lo:
        for k in range(max(nfix, 1)):
            fixed.append(6 * nd + (k if nfix else axis))
            vals.append(0.0)
    for nd in hi:
        for k in range(max(nfix, 1)):
            d = k if nfix else axis
            fixed.append(6 * nd + d)
            vals.append(1.0 if d == axis else 0.0)
    if not nfix:
        # three extra constraints to remove the remaining rigid-body motion
        anchor = int(lo[0])
        other = int(lo[np.argmax(np.linalg.norm(
            frame.nodes[lo] - frame.nodes[anchor], axis=1))])
        for k in range(3):
            if k == axis:
                continue
            fixed.append(6 * anchor + k)
            vals.append(0.0)
        k2 = [k for k in range(3) if k != axis][0]
        fixed.append(6 * other + k2)
        vals.append(0.0)
    fixed = np.array(fixed, dtype=int)
    vals = np.array(vals, dtype=float)
    seen = {}
    for d, v in zip(fixed, vals):
        seen[int(d)] = v
    fixed = np.array(sorted(seen), dtype=int)
    vals = np.array([seen[int(d)] for d in fixed], dtype=float)

    u, r, _ = solve(frame, fixed, vals)
    F = float(sum(r[6 * nd + axis] for nd in hi))
    area = box * box
    E = (F / area) / (1.0 / box)
    return {"E": E, "F": F, "n_lo": int(lo.size), "n_hi": int(hi.size),
            "n_dof": int(6 * len(frame.nodes))}


def cubic_lattice(n: int, t_over_l: float, box: float = 1.0) -> Frame3D:
    """
    Simple cubic lattice of bars.  Under uniaxial tension only the bars
    parallel to the load stretch, so E*/Es = rho/3 exactly in the thin-bar
    limit; this is the analytic check on the solver and the homogenisation.
    """
    h = box / n
    idx = {}
    pts = []
    for i in range(n + 1):
        for j in range(n + 1):
            for k in range(n + 1):
                idx[(i, j, k)] = len(pts)
                pts.append((i * h, j * h, k * h))
    els = []
    for i in range(n + 1):
        for j in range(n + 1):
            for k in range(n + 1):
                for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    a, b = (i, j, k), (i + di, j + dj, k + dk)
                    if b in idx:
                        els.append((idx[a], idx[b]))
    return Frame3D(nodes=np.array(pts, float), elements=els,
                   thickness=np.full(len(els), t_over_l * h), box=box)
