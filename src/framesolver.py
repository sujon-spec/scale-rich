"""
A 2-D Timoshenko frame solver with rigid joint offsets, and computational
homogenisation under affine boundary conditions.

Why write one instead of using Abaqus
-------------------------------------
The scale-rich design space needs thousands of homogenisations (families x
alpha x density x seed).  Abaqus meshing and licence throughput make that
impossible, and a GUI workflow is not reproducible.  This solver does one
homogenisation in well under a second.  Abaqus stays the referee on a handful
of geometries, not the workhorse.

Honest limits
-------------
Beam idealisation assumes slender members.  Scale-rich specimens sit at
relative densities of 20-75%, where tau/ell is large and the joint regions
overlap, so the frame model WILL diverge from a continuum solution as density
rises.  Rigid end offsets push that breakdown to higher density but do not
remove it.  Measure the divergence against Abaqus and report it; never quote
a frame result at high density without that comparison.

Conventions
-----------
Three degrees of freedom per node: u, v, theta.
Element section is rectangular: in-plane width tau, out-of-plane depth b.
Plane strain is the default, so the beam modulus is Es / (1 - nu**2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

KAPPA = 5.0 / 6.0  # shear correction factor, rectangular section


# --------------------------------------------------------------------------
# element
# --------------------------------------------------------------------------

def beam_stiffness_local(L: float, E: float, G: float, tau: float,
                         depth: float = 1.0) -> np.ndarray:
    """
    6x6 Timoshenko beam stiffness in local axes.
    DOF order: [u1, v1, th1, u2, v2, th2].
    """
    A = tau * depth
    I = depth * tau ** 3 / 12.0
    As = KAPPA * A
    phi = 12.0 * E * I / (G * As * L * L)

    k = np.zeros((6, 6))
    ea = E * A / L
    k[0, 0] = k[3, 3] = ea
    k[0, 3] = k[3, 0] = -ea

    c = E * I / (L ** 3 * (1.0 + phi))
    kb = c * np.array([
        [12.0,      6.0 * L,            -12.0,      6.0 * L],
        [6.0 * L,   (4.0 + phi) * L * L, -6.0 * L,  (2.0 - phi) * L * L],
        [-12.0,     -6.0 * L,            12.0,      -6.0 * L],
        [6.0 * L,   (2.0 - phi) * L * L, -6.0 * L,  (4.0 + phi) * L * L],
    ])
    idx = [1, 2, 4, 5]
    for a in range(4):
        for bb in range(4):
            k[idx[a], idx[bb]] = kb[a, bb]
    return k


def offset_transform(a: float, b: float) -> np.ndarray:
    """
    Rigid end offsets in local axes: the flexible beam starts a distance `a`
    from node 1 and ends a distance `b` short of node 2.  Maps node DOFs to
    beam-end DOFs.
    """
    T = np.eye(6)
    T[1, 2] = a     # v_beam1 = v1 + a * th1
    T[4, 5] = -b    # v_beam2 = v2 - b * th2
    return T


def rotation(cx: float, sx: float) -> np.ndarray:
    """Local-to-global rotation for a 2-node frame element."""
    R = np.zeros((6, 6))
    r = np.array([[cx, sx, 0.0], [-sx, cx, 0.0], [0.0, 0.0, 1.0]])
    R[:3, :3] = r
    R[3:, 3:] = r
    return R


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------

@dataclass
class Frame:
    nodes: np.ndarray                  # (N, 2)
    elements: List[Tuple[int, int]]    # node index pairs
    thickness: np.ndarray              # (M,) in-plane width of each element
    offset_a: Optional[np.ndarray] = None   # rigid offset at node 1
    offset_b: Optional[np.ndarray] = None   # rigid offset at node 2
    E: float = 1.0
    nu: float = 0.35
    depth: float = 1.0
    plane_strain: bool = True

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.thickness = np.asarray(self.thickness, dtype=float)
        m = len(self.elements)
        if self.offset_a is None:
            self.offset_a = np.zeros(m)
        if self.offset_b is None:
            self.offset_b = np.zeros(m)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_dof(self) -> int:
        return 3 * self.n_nodes

    @property
    def E_beam(self) -> float:
        return self.E / (1.0 - self.nu ** 2) if self.plane_strain else self.E

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    def lengths(self) -> np.ndarray:
        p = self.nodes[[e[0] for e in self.elements]]
        q = self.nodes[[e[1] for e in self.elements]]
        return np.linalg.norm(q - p, axis=1)

    def solid_area(self) -> float:
        """Material area, using the flexible span plus the offsets."""
        return float(np.sum(self.lengths() * self.thickness))

    def assemble(self) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        Eb, G = self.E_beam, self.G
        for m, (n1, n2) in enumerate(self.elements):
            p, q = self.nodes[n1], self.nodes[n2]
            d = q - p
            L = float(np.hypot(d[0], d[1]))
            if L <= 0:
                continue
            cx, sx = d[0] / L, d[1] / L
            a, b = float(self.offset_a[m]), float(self.offset_b[m])
            Lf = L - a - b
            if Lf <= 1e-12:
                # joint regions swallow the member: treat as fully rigid-ish
                Lf = 1e-3 * L
                a = b = 0.5 * (L - Lf)
            kb = beam_stiffness_local(Lf, Eb, G, self.thickness[m], self.depth)
            if a != 0.0 or b != 0.0:
                T = offset_transform(a, b)
                kb = T.T @ kb @ T
            R = rotation(cx, sx)
            kg = R.T @ kb @ R
            dofs = [3 * n1, 3 * n1 + 1, 3 * n1 + 2,
                    3 * n2, 3 * n2 + 1, 3 * n2 + 2]
            for i in range(6):
                for j in range(6):
                    rows.append(dofs[i]); cols.append(dofs[j]); vals.append(kg[i, j])
        K = sp.coo_matrix((vals, (rows, cols)),
                          shape=(self.n_dof, self.n_dof)).tocsr()
        return K


def unsupported_nodes(frame: Frame, seed_nodes: Sequence[int]) -> np.ndarray:
    """
    Nodes with no path through the elements back to a supported node.

    As elements break, pieces of the network float free.  They carry no load
    but their rigid-body modes make the stiffness matrix singular, so they
    have to be pinned rather than solved.
    """
    from collections import defaultdict, deque
    adj = defaultdict(list)
    for (a, b) in frame.elements:
        adj[a].append(b)
        adj[b].append(a)
    seen = set(int(s) for s in seed_nodes)
    dq = deque(seen)
    while dq:
        x = dq.popleft()
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                dq.append(y)
    return np.array([i for i in range(frame.n_nodes) if i not in seen], dtype=int)


def solve(frame: Frame, fixed_dofs: Sequence[int],
          fixed_values: Sequence[float],
          K: Optional[sp.csr_matrix] = None,
          f_ext: Optional[np.ndarray] = None,
          pin_floating: bool = True):
    """
    Solve with prescribed displacements and optional applied nodal loads.
    Returns (u, reactions, K); `reactions` is nonzero only on prescribed DOFs.
    """
    if K is None:
        K = frame.assemble()
    n = frame.n_dof
    fixed = np.asarray(fixed_dofs, dtype=int)
    vals = np.asarray(fixed_values, dtype=float)

    if pin_floating and fixed.size:
        extra = unsupported_nodes(frame, np.unique(fixed // 3))
        if extra.size:
            add = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in extra])
            keep = ~np.isin(add, fixed)
            add = add[keep]
            if add.size:
                fixed = np.concatenate([fixed, add])
                vals = np.concatenate([vals, np.zeros(add.size)])
                order = np.argsort(fixed)
                fixed, vals = fixed[order], vals[order]
    f = np.zeros(n) if f_ext is None else np.asarray(f_ext, dtype=float).copy()
    mask = np.ones(n, dtype=bool)
    mask[fixed] = False
    free = np.flatnonzero(mask)

    u = np.zeros(n)
    u[fixed] = vals

    Kff = K[free][:, free]
    Kfp = K[free][:, fixed]
    rhs = f[free] - Kfp @ vals
    # a free node with no stiffness (an orphan) would make Kff singular;
    # pin those DOFs at zero instead of failing.
    diag = np.asarray(Kff.diagonal()).ravel()
    dead = np.flatnonzero(diag <= 0)
    if dead.size:
        Kff = Kff.tolil()
        for d in dead:
            Kff[d, d] = 1.0
        Kff = Kff.tocsr()
        rhs[dead] = 0.0
    u[free] = spla.spsolve(Kff.tocsc(), rhs)

    r = np.zeros(n)
    r[fixed] = K[fixed] @ u - f[fixed]
    return u, r, K


# --------------------------------------------------------------------------
# homogenisation
# --------------------------------------------------------------------------

def boundary_nodes(frame: Frame, box: float = 1.0,
                   tol: float = 1e-9) -> np.ndarray:
    x, y = frame.nodes[:, 0], frame.nodes[:, 1]
    on = ((np.abs(x) < tol) | (np.abs(x - box) < tol) |
          (np.abs(y) < tol) | (np.abs(y - box) < tol))
    return np.flatnonzero(on)


def homogenize(frame: Frame, box: float = 1.0,
               fix_boundary_rotation: bool = False) -> np.ndarray:
    """
    Effective plane stiffness C (3x3, Voigt [xx, yy, xy]) under affine
    displacement boundary conditions, as used for aperiodic microstructures.

    Macroscopic stress comes from the boundary reactions,
        sigma_ij = (1/A) * sum_boundary  f_i x_j ,
    symmetrised.  For a discrete structure this is exact, and it avoids
    integrating element stresses.
    """
    bnodes = boundary_nodes(frame, box=box)
    if bnodes.size == 0:
        raise ValueError("no boundary nodes found")
    area = box * box

    cases = [
        np.array([[1.0, 0.0], [0.0, 0.0]]),   # eps_xx
        np.array([[0.0, 0.0], [0.0, 1.0]]),   # eps_yy
        np.array([[0.0, 0.5], [0.5, 0.0]]),   # eps_xy (engineering gamma = 1)
    ]

    fixed = []
    for n in bnodes:
        fixed.extend([3 * n, 3 * n + 1])
        if fix_boundary_rotation:
            fixed.append(3 * n + 2)
    fixed = np.array(sorted(set(fixed)), dtype=int)

    K = frame.assemble()
    S = np.zeros((3, 3))
    for c, eps in enumerate(cases):
        vals = []
        for n in bnodes:
            d = eps @ frame.nodes[n]
            vals.extend([d[0], d[1]])
            if fix_boundary_rotation:
                vals.append(0.0)
        _u, r, _ = solve(frame, fixed, vals, K=K)
        sig = np.zeros((2, 2))
        for n in bnodes:
            f = np.array([r[3 * n], r[3 * n + 1]])
            x = frame.nodes[n]
            sig += np.outer(f, x)
        sig = 0.5 * (sig + sig.T) / area
        S[:, c] = [sig[0, 0], sig[1, 1], sig[0, 1]]

    # columns are stresses for unit strains [exx, eyy, gamma_xy]
    C = S.copy()
    C[2, :] *= 1.0
    return 0.5 * (C + C.T)


def directional_modulus(C: np.ndarray, theta) -> np.ndarray:
    """
    1/E_d = n_d^T C^{-1} n_d  with  n_d = [cos^2 th, sin^2 th, cos th sin th],
    the definition used in the scale-rich paper.
    """
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    Sc = np.linalg.inv(C)
    n = np.stack([np.cos(theta) ** 2,
                  np.sin(theta) ** 2,
                  np.cos(theta) * np.sin(theta)], axis=0)
    inv_E = np.einsum("it,ij,jt->t", n, Sc, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / inv_E


def anisotropy(C: np.ndarray, n: int = 720) -> Tuple[float, float, float]:
    """(E_min, E_max, E_min/E_max) over all in-plane directions."""
    th = np.linspace(0.0, np.pi, n, endpoint=False)
    E = directional_modulus(C, th)
    E = E[np.isfinite(E) & (E > 0)]
    if E.size == 0:
        return (np.nan, np.nan, np.nan)
    return float(E.min()), float(E.max()), float(E.min() / E.max())


# --------------------------------------------------------------------------
# reference geometries, for validation
# --------------------------------------------------------------------------

def hex_honeycomb(nx: int, ny: int, t_over_l: float,
                  box: float = 1.0) -> Frame:
    """
    Regular hexagonal honeycomb clipped to the unit box, built from the
    standard three-bond motif.  Gibson & Ashby give E*/Es = 2.3 (t/l)^3 and
    rho*/rho_s = 1.1547 (t/l) in the thin-wall limit.
    """
    l = box / (nx * 1.5)          # wall length chosen so nx cells span the box
    h = l * np.sqrt(3.0) / 2.0
    pts = {}
    elems = []

    def nid(p):
        key = (round(p[0], 10), round(p[1], 10))
        if key not in pts:
            pts[key] = len(pts)
        return pts[key]

    for i in range(-1, nx + 2):
        for j in range(-1, ny + 2):
            cx = i * 1.5 * l
            cy = j * 2.0 * h + (i % 2) * h
            corners = [(cx + l * np.cos(a), cy + l * np.sin(a))
                       for a in np.deg2rad([0, 60, 120, 180, 240, 300])]
            for k in range(6):
                p, q = corners[k], corners[(k + 1) % 6]
                if (max(p[0], q[0]) < -1e-9 or min(p[0], q[0]) > box + 1e-9 or
                        max(p[1], q[1]) < -1e-9 or min(p[1], q[1]) > box + 1e-9):
                    continue
                a, b = nid(p), nid(q)
                if a != b:
                    elems.append(tuple(sorted((a, b))))

    elems = sorted(set(elems))
    coords = np.zeros((len(pts), 2))
    for (x, y), i in pts.items():
        coords[i] = (x, y)

    t = t_over_l * l
    return Frame(nodes=coords, elements=[tuple(e) for e in elems],
                 thickness=np.full(len(elems), t))


def square_lattice(n: int, t_over_l: float, box: float = 1.0) -> Frame:
    """
    Square grid of horizontal and vertical bars, n cells across the box.

    This is the exact test for the homogenisation operator.  Under uniaxial
    strain the square lattice deforms affinely -- only the bars parallel to
    the load stretch, the transverse bars translate rigidly -- so affine
    boundary conditions are EXACT, with
        E*/Es = t/l   and   rho = 2 t/l   (so E*/Es = rho/2).
    Any discrepancy here is a solver bug, not a boundary-condition artefact.
    """
    l = box / n
    xs = np.linspace(0.0, box, n + 1)
    nid = {}
    coords = []
    for i, x in enumerate(xs):
        for j, y in enumerate(xs):
            nid[(i, j)] = len(coords)
            coords.append((x, y))
    elems = []
    for i in range(n + 1):
        for j in range(n + 1):
            if i < n:
                elems.append((nid[(i, j)], nid[(i + 1, j)]))
            if j < n:
                elems.append((nid[(i, j)], nid[(i, j + 1)]))
    t = t_over_l * l
    return Frame(nodes=np.array(coords), elements=elems,
                 thickness=np.full(len(elems), t))


def clip_frame(frame: Frame, box: float = 1.0) -> Frame:
    """
    Trim a frame to the unit box: cut elements at the boundary, drop whatever
    lies outside, then remove nodes that no longer carry an element.
    """
    nodes = [tuple(p) for p in frame.nodes]
    elems, thick = [], []

    def inside(p):
        return (-1e-12 <= p[0] <= box + 1e-12) and (-1e-12 <= p[1] <= box + 1e-12)

    def add_node(p):
        key = (round(p[0], 12), round(p[1], 12))
        for i, q in enumerate(nodes):
            if abs(q[0] - key[0]) < 1e-12 and abs(q[1] - key[1]) < 1e-12:
                return i
        nodes.append(key)
        return len(nodes) - 1

    for m, (a, b) in enumerate(frame.elements):
        p, q = frame.nodes[a], frame.nodes[b]
        pin, qin = inside(p), inside(q)
        if pin and qin:
            elems.append((a, b)); thick.append(frame.thickness[m]); continue
        if not pin and not qin:
            continue
        # one end outside: clip the segment to the box
        d = q - p
        ts = [0.0, 1.0]
        for axis in (0, 1):
            for bound in (0.0, box):
                if abs(d[axis]) > 1e-15:
                    s = (bound - p[axis]) / d[axis]
                    if 0.0 < s < 1.0:
                        ts.append(s)
        ts = sorted(set(ts))
        for s0, s1 in zip(ts[:-1], ts[1:]):
            mid = p + 0.5 * (s0 + s1) * d
            if not inside(mid):
                continue
            n0 = add_node(p + s0 * d)
            n1 = add_node(p + s1 * d)
            if n0 != n1:
                elems.append((n0, n1)); thick.append(frame.thickness[m])

    coords = np.array(nodes, dtype=float)
    used = sorted({i for e in elems for i in e})
    remap = {old: new for new, old in enumerate(used)}
    return Frame(nodes=coords[used],
                 elements=[(remap[a], remap[b]) for a, b in elems],
                 thickness=np.array(thick),
                 E=frame.E, nu=frame.nu, depth=frame.depth,
                 plane_strain=frame.plane_strain)
