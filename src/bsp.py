"""
Scale-rich BEAM networks in two and three dimensions, from the same cut.

The question this answers is why the null-model effect survives in two
dimensions and vanishes in three.  The 3D networks tested so far are built
from plates, which are two-dimensional members; the 2D networks are built
from ligaments, which are one-dimensional.  To separate the dimension of the
SPACE from the dimension of the MEMBERS, both have to be built the same way
and differ only in the first.

Construction
------------
Recursively divide the box with zero-thickness cutting planes, choosing a cell
with probability proportional to its measure, exactly as the published
generator chooses one proportional to its area.  Step t produces a new face,
and the EDGES of that face are new edges of the cell complex.  Material is
then put on the edges: every edge created at step t becomes a beam of square
section tau_t.

In two dimensions a cut creates one new edge, the chord, so a step contributes
one ligament -- the published construction in the zero-thickness limit.  In
three dimensions a cut creates the whole boundary polygon of the new face, so
a step contributes several beams, all of the same thickness.  Either way the
members are one-dimensional and the structure is a graph of struts.

Why this is a cleaner control than the existing one
---------------------------------------------------
Because the cutting planes carry no thickness, the tessellation does not
depend on the thickness schedule at all.  The ordered network and its
permuted twin therefore have IDENTICAL geometry -- the same nodes, the same
edges, the same lengths, the same connectivity -- and differ only in which
edge is thick.  In the thickened construction the two differ slightly in
geometry as well, and the connectivity has to be matched after the fact.  Here
nothing needs matching: the control is exact by construction.

Edges are recovered from the half-space description rather than from a hull,
so there is no joggling and no tolerance on which plane an edge lies in: in
three dimensions an edge is the intersection of exactly two of the cell's
planes, clipped by the rest, and it belongs to the later of the two steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import ConvexHull

TOL = 1e-10


# --------------------------------------------------------------------------
# convex cells
# --------------------------------------------------------------------------

def _poly_area(v: np.ndarray) -> float:
    if len(v) < 3:
        return 0.0
    c = v.mean(axis=0)
    a = np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0])
    w = v[np.argsort(a)]
    x, y = w[:, 0], w[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _hull_volume(v: np.ndarray) -> float:
    if len(v) < 4:
        return 0.0
    try:
        return float(ConvexHull(v).volume)
    except Exception:
        return 0.0


def measure(v: np.ndarray, dim: int) -> float:
    return _poly_area(v) if dim == 2 else _hull_volume(v)


def clip(verts: np.ndarray, n: np.ndarray, d: float,
         dim: int) -> Optional[np.ndarray]:
    """Keep the part of a convex cell with n.x <= d, as a vertex set."""
    if verts is None or len(verts) < dim + 1:
        return None
    vals = verts @ n - d
    keep = vals <= TOL
    if not keep.any():
        return None
    if keep.all():
        return verts
    out = [verts[i] for i in range(len(verts)) if keep[i]]
    if dim == 2:
        c = verts.mean(axis=0)
        ang = np.arctan2(verts[:, 1] - c[1], verts[:, 0] - c[0])
        order = np.argsort(ang)
        pairs = [(order[i], order[(i + 1) % len(order)])
                 for i in range(len(order))]
    else:
        try:
            h = ConvexHull(verts, qhull_options="QJ")
        except Exception:
            return None
        pairs = set()
        for s in h.simplices:
            for a, b in ((0, 1), (1, 2), (0, 2)):
                i, j = int(s[a]), int(s[b])
                pairs.add((i, j) if i < j else (j, i))
    for i, j in pairs:
        vi, vj = vals[i], vals[j]
        if (vi > TOL and vj < -TOL) or (vi < -TOL and vj > TOL):
            t = vi / (vi - vj)
            out.append(verts[i] + t * (verts[j] - verts[i]))
    if len(out) < dim + 1:
        return None
    out = np.unique(np.round(np.asarray(out), 11), axis=0)
    return out if len(out) >= dim + 1 else None


def sample_in(verts: np.ndarray, rng: np.random.Generator, dim: int,
              tries: int = 80) -> np.ndarray:
    """A point inside a convex cell, by rejection in its bounding box."""
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    if dim == 2:
        c = verts.mean(axis=0)
        ang = np.arctan2(verts[:, 1] - c[1], verts[:, 0] - c[0])
        w = verts[np.argsort(ang)]
        for _ in range(tries):
            p = lo + rng.random(2) * (hi - lo)
            s = np.cross(np.roll(w, -1, axis=0) - w, p - w)
            if np.all(s >= -1e-12) or np.all(s <= 1e-12):
                return p
        return verts.mean(axis=0)
    try:
        h = ConvexHull(verts, qhull_options="QJ")
        A, b = h.equations[:, :3], h.equations[:, 3]
    except Exception:
        return verts.mean(axis=0)
    for _ in range(tries):
        p = lo + rng.random(3) * (hi - lo)
        if np.all(A @ p + b <= 1e-9):
            return p
    return verts.mean(axis=0)


# --------------------------------------------------------------------------
# edges of a convex cell, from its half-spaces
# --------------------------------------------------------------------------

def cell_edges_2d(planes: Sequence[Tuple[np.ndarray, float, int]]
                  ) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """One edge per bounding line, clipped by all the others."""
    out = []
    for i, (ni, di, si) in enumerate(planes):
        u = np.array([-ni[1], ni[0]])
        nn = float(ni @ ni)
        if nn <= 0:
            continue
        p = ni * (di / nn)
        t_lo, t_hi = -1e9, 1e9
        ok = True
        for j, (nj, dj, _) in enumerate(planes):
            if j == i:
                continue
            a = float(nj @ u)
            b = dj - float(nj @ p)
            if abs(a) < 1e-14:
                if b < -1e-10:
                    ok = False
                    break
                continue
            t = b / a
            if a > 0:
                t_hi = min(t_hi, t)
            else:
                t_lo = max(t_lo, t)
        if ok and t_hi - t_lo > 1e-9:
            out.append((p + t_lo * u, p + t_hi * u, si))
    return out


def cell_edges_3d(planes: Sequence[Tuple[np.ndarray, float, int]]
                  ) -> List[Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    An edge is the line where two of the bounding planes meet, clipped by the
    rest.  Returns the two step indices that made it, so the caller can take
    the later one.
    """
    out = []
    m = len(planes)
    for i in range(m):
        ni, di, si = planes[i]
        for j in range(i + 1, m):
            nj, dj, sj = planes[j]
            u = np.cross(ni, nj)
            un = float(np.linalg.norm(u))
            if un < 1e-10:
                continue
            u = u / un
            M = np.vstack([ni, nj, u])
            try:
                p = np.linalg.solve(M, np.array([di, dj, 0.0]))
            except np.linalg.LinAlgError:
                continue
            t_lo, t_hi = -1e9, 1e9
            ok = True
            for k in range(m):
                if k in (i, j):
                    continue
                nk, dk, _ = planes[k]
                a = float(nk @ u)
                b = dk - float(nk @ p)
                if abs(a) < 1e-13:
                    if b < -1e-9:
                        ok = False
                        break
                    continue
                t = b / a
                if a > 0:
                    t_hi = min(t_hi, t)
                else:
                    t_lo = max(t_lo, t)
                if t_hi - t_lo <= 1e-9:
                    ok = False
                    break
            if ok and t_hi - t_lo > 1e-9:
                out.append((p + t_lo * u, p + t_hi * u, si, sj))
    return out


# --------------------------------------------------------------------------
# the generator
# --------------------------------------------------------------------------

def _merge_short(pts, edges, steps, tol):
    """Union-find collapse of node pairs closer together than tol."""
    n = len(pts)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b) in edges:
        if float(np.linalg.norm(pts[a] - pts[b])) < tol:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    # a merged node sits at the centroid of what went into it
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    remap = {}
    new_pts = []
    for root, members in groups.items():
        remap[root] = len(new_pts)
        new_pts.append(pts[members].mean(axis=0))
    out_e, out_s, seen = [], [], set()
    for (a, b), st in zip(edges, steps):
        ia, ib = remap[find(a)], remap[find(b)]
        if ia == ib:
            continue
        key = (ia, ib) if ia < ib else (ib, ia)
        if key in seen:
            continue
        seen.add(key)
        out_e.append(key)
        out_s.append(st)
    return out_e, out_s, np.array(new_pts, float)


@dataclass
class Skeleton:
    dim: int
    family: str
    nodes: np.ndarray
    edges: List[Tuple[int, int]]
    step: np.ndarray             # which generative step made each edge
    thickness: np.ndarray
    box: float
    T_used: int
    n_cells: int


def schedule(T: int, alpha: float, tau0: float) -> np.ndarray:
    return tau0 * np.arange(1, T + 1, dtype=float) ** (-alpha)


def _box_planes(dim: int, box: float):
    out = []
    for ax in range(dim):
        n = np.zeros(dim)
        n[ax] = -1.0
        out.append((n.copy(), 0.0, -1))          # -x <= 0  i.e. x >= 0
        n = np.zeros(dim)
        n[ax] = 1.0
        out.append((n.copy(), box, -1))          #  x <= box
    return out


def _box_vertices(dim: int, box: float) -> np.ndarray:
    g = np.array(np.meshgrid(*([[0.0, box]] * dim), indexing="ij"))
    return g.reshape(dim, -1).T.copy()


def tessellate(dim: int, T: int, seed: int, box: float = 1.0):
    """
    The cut, with no thickness anywhere.  Returns the cells, each as
    (vertices, planes), and nothing in it depends on the thickness schedule.
    """
    rng = np.random.default_rng(seed * 7919 + 13)
    cells = [(_box_vertices(dim, box), list(_box_planes(dim, box)))]
    meas = np.array([box ** dim], dtype=float)
    used = 0
    for t in range(T):
        if not cells:
            break
        w = np.maximum(meas, 0.0)
        if w.sum() <= 0:
            break
        k = int(rng.choice(len(cells), p=w / w.sum()))
        verts, planes = cells[k]
        p = sample_in(verts, rng, dim)
        n = rng.standard_normal(dim)
        nn = float(np.linalg.norm(n))
        if nn < 1e-12:
            continue
        n = n / nn
        d0 = float(n @ p)
        lo = clip(verts, n, d0, dim)
        hi = clip(verts, -n, -d0, dim)
        m_lo = measure(lo, dim) if lo is not None else 0.0
        m_hi = measure(hi, dim) if hi is not None else 0.0
        if m_lo <= 1e-12 or m_hi <= 1e-12:
            continue
        cells.pop(k)
        meas = np.delete(meas, k)
        cells.append((lo, planes + [(n.copy(), d0, t)]))
        meas = np.append(meas, m_lo)
        cells.append((hi, planes + [(-n.copy(), -d0, t)]))
        meas = np.append(meas, m_hi)
        used = t + 1
    return cells, used


def skeleton(dim: int, T: int, alpha: float, tau0: float, seed: int,
             family: str = "ordered", c: float = 0.0, box: float = 1.0,
             cells=None, used=None) -> Skeleton:
    """
    Put beams on the edges of the tessellation.  An edge created at step t
    carries thickness tau_t; the tessellation itself is untouched by the
    schedule, so 'ordered' and 'shuffled' differ in nothing else.
    """
    if cells is None:
        cells, used = tessellate(dim, T, seed, box)
    thick = schedule(T, alpha, tau0)
    if family == "ordered":
        order = np.arange(T)
    else:
        rng = np.random.default_rng(seed * 104729 + 7)
        z = (np.arange(T) - (T - 1) / 2.0) / max((T - 1) / 2.0, 1e-12)
        key = c * z + np.sqrt(max(1.0 - c * c, 0.0)) * rng.standard_normal(T)
        order = np.argsort(key)
    thick = thick[order]

    node_of: Dict[Tuple, int] = {}
    pts: List[np.ndarray] = []

    def node(x):
        key = tuple(np.round(x, 9))
        i = node_of.get(key)
        if i is None:
            i = len(pts)
            node_of[key] = i
            pts.append(np.asarray(key, float))
        return i

    seen: Dict[Tuple[int, int], int] = {}
    edges: List[Tuple[int, int]] = []
    steps: List[int] = []
    for verts, planes in cells:
        if dim == 2:
            found = [(a, b, s) for a, b, s in cell_edges_2d(planes)]
        else:
            found = [(a, b, max(si, sj))
                     for a, b, si, sj in cell_edges_3d(planes)]
        for a, b, s in found:
            if s < 0:                       # lies only on the box, no material
                continue
            ia, ib = node(a), node(b)
            if ia == ib:
                continue
            key = (ia, ib) if ia < ib else (ib, ia)
            if key in seen:
                continue
            seen[key] = len(edges)
            edges.append(key)
            steps.append(int(s))

    # Micro-edges are an artefact of two cuts passing very close to each
    # other.  Left alone they would carry a beam shorter than it is thick, so
    # nodes closer together than tol are merged and the degenerate edges
    # dropped.  The merge is done on the tessellation, which is shared, so it
    # removes exactly the same edges from every family.
    pts_arr = np.array(pts, float) if pts else np.zeros((0, dim))
    edges, steps, pts_arr = _merge_short(pts_arr, edges, steps,
                                         tol=2e-3 * box)

    steps_arr = np.array(steps, dtype=int)
    tau = thick[np.clip(steps_arr, 0, len(thick) - 1)]
    return Skeleton(dim=dim, family=family, nodes=pts_arr,
                    edges=edges, step=steps_arr, thickness=tau, box=box,
                    T_used=used, n_cells=len(cells))
