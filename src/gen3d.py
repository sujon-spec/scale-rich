"""
Scale-rich networks in three dimensions.

The 2D generator is a recursive cell division: a ribbon of thickness tau_t
splits one convex cell into cell | ribbon | cell.  The 3D analogue is exactly
the same construction with planes instead of lines: a SLAB of thickness tau_t
splits one convex polyhedron into polyhedron | slab | polyhedron.  Cells stay
convex throughout, which makes the whole thing tractable with half-space
clipping.

At step t:
  1. pick a cell with probability proportional to its volume
  2. pick a uniform random point inside it and a uniform random plane normal
  3. cut with the pair of planes at +/- tau_t/2 about that point
  4. the middle piece becomes a ligament (a plate); the outer two become cells

The thickness schedule is the published one, tau_t = tau_0 * t**(-alpha), and
the same null models apply: permuting the thickness array destroys the
correlation between a plate's thickness and its place in the structure while
leaving the multiset of thicknesses identical.

Nothing here depends on the 2D code; the upstream generator is 2D only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import ConvexHull

_TOL = 1e-12


def _hull(verts: np.ndarray) -> Optional[ConvexHull]:
    if verts is None or len(verts) < 4:
        return None
    try:
        return ConvexHull(verts, qhull_options="QJ")
    except Exception:
        return None


def volume_of(verts: np.ndarray) -> float:
    h = _hull(verts)
    return float(h.volume) if h is not None else 0.0


def clip(verts: np.ndarray, n: np.ndarray, d: float) -> Optional[np.ndarray]:
    """
    Keep the part of a convex polyhedron with n.x <= d.
    Returns the vertex set of the clipped polyhedron, or None if empty.
    """
    if verts is None or len(verts) < 4:
        return None
    vals = verts @ n - d
    keep = vals <= _TOL
    if not keep.any():
        return None
    if keep.all():
        return verts

    h = _hull(verts)
    if h is None:
        return None
    edges = set()
    for s in h.simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            i, j = int(s[a]), int(s[b])
            edges.add((i, j) if i < j else (j, i))

    out = [verts[i] for i in range(len(verts)) if keep[i]]
    for i, j in edges:
        vi, vj = vals[i], vals[j]
        if (vi > _TOL and vj < -_TOL) or (vi < -_TOL and vj > _TOL):
            t = vi / (vi - vj)
            out.append(verts[i] + t * (verts[j] - verts[i]))
    if len(out) < 4:
        return None
    out = np.unique(np.round(np.asarray(out), 12), axis=0)
    return out if len(out) >= 4 else None


def sample_in(verts: np.ndarray, rng: np.random.Generator,
              tries: int = 60) -> Optional[np.ndarray]:
    """Uniform-ish point inside a convex polyhedron by rejection in its bbox."""
    h = _hull(verts)
    if h is None:
        return None
    A, b = h.equations[:, :3], h.equations[:, 3]
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    for _ in range(tries):
        p = lo + rng.random(3) * (hi - lo)
        if np.all(A @ p + b <= 1e-9):
            return p
    return verts.mean(axis=0)


@dataclass
class Network3D:
    family: str
    T_requested: int
    alpha: float
    tau0: float
    seed: int
    plates: List[np.ndarray] = field(default_factory=list)   # vertex sets
    thickness: np.ndarray = None
    volume: np.ndarray = None
    normal: np.ndarray = None
    centre: np.ndarray = None
    rho: float = 0.0
    box: float = 1.0

    @property
    def n_plates(self) -> int:
        return len(self.plates)

    @property
    def yield_fraction(self) -> float:
        return self.n_plates / self.T_requested


def schedule(T: int, alpha: float, tau0: float) -> np.ndarray:
    return tau0 * np.arange(1, T + 1, dtype=float) ** (-alpha)


def permutation_with_correlation(T: int, c: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """Same Gaussian-copula construction as the 2D null models."""
    c = float(np.clip(c, -1.0, 1.0))
    z = (np.arange(T) - (T - 1) / 2.0) / max((T - 1) / 2.0, 1e-12)
    key = c * z + np.sqrt(max(1.0 - c * c, 0.0)) * rng.standard_normal(T)
    return np.argsort(key)


def build(family: str = "ordered", T: int = 200, alpha: float = 0.5,
          tau0: float = 0.06, seed: int = 0, c: float = 0.0,
          box: float = 1.0, config: Optional[Tuple[np.ndarray, np.ndarray]] = None
          ) -> Network3D:
    """
    Grow a 3D scale-rich network.

    family 'ordered' uses the published schedule; 'shuffled' permutes the
    thickness array (identical multiset, correlation destroyed); any other
    value with an explicit c interpolates between them.
    """
    rng = np.random.default_rng(seed * 7919 + 13)
    thick = schedule(T, alpha, tau0)
    if family == "ordered":
        order = np.arange(T)
    else:
        order = permutation_with_correlation(T, c, rng)
    thick = thick[order]

    cube = np.array([[0, 0, 0], [box, 0, 0], [box, box, 0], [0, box, 0],
                     [0, 0, box], [box, 0, box], [box, box, box],
                     [0, box, box]], dtype=float)
    cells: List[np.ndarray] = [cube]
    cell_vol = np.array([box ** 3])

    # Null B in 3D: replay a reference run's nucleation points and plane
    # normals, changing only which plate receives which thickness. This is
    # what keeps the connectivity fixed; re-drawing the sites does not.
    cfg_pts, cfg_nrm = (config if config is not None else (None, None))

    plates, taus, vols, normals, centres = [], [], [], [], []

    for t in range(T):
        tau = float(thick[t])
        if len(cells) == 0:
            break
        w = np.maximum(cell_vol, 0.0)
        if w.sum() <= 0:
            break
        if cfg_pts is not None and t < len(cfg_pts):
            p = np.asarray(cfg_pts[t], float)
            n = np.asarray(cfg_nrm[t], float)
            # the cell that contains the replayed point
            k = None
            for ci, cv in enumerate(cells):
                hh = _hull(cv)
                if hh is None:
                    continue
                if np.all(hh.equations[:, :3] @ p + hh.equations[:, 3] <= 1e-9):
                    k = ci
                    break
            if k is None:
                continue
            cell = cells[k]
        else:
            k = int(rng.choice(len(cells), p=w / w.sum()))
            cell = cells[k]
            p = sample_in(cell, rng)
            if p is None:
                cells.pop(k); cell_vol = np.delete(cell_vol, k); continue
            n = rng.standard_normal(3)
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n = n / nn
        d0 = float(n @ p)

        lower = clip(cell, n, d0 - tau / 2.0)          # n.x <= d0 - tau/2
        upper = clip(cell, -n, -(d0 + tau / 2.0))      # n.x >= d0 + tau/2
        slab = clip(cell, n, d0 + tau / 2.0)
        if slab is not None:
            slab = clip(slab, -n, -(d0 - tau / 2.0))

        v_slab = volume_of(slab) if slab is not None else 0.0
        if slab is None or v_slab <= 1e-12:
            continue

        plates.append(slab)
        taus.append(tau)
        vols.append(v_slab)
        normals.append(n)
        centres.append(p)

        cells.pop(k)
        cell_vol = np.delete(cell_vol, k)
        for piece in (lower, upper):
            v = volume_of(piece) if piece is not None else 0.0
            if piece is not None and v > 1e-10:
                cells.append(piece)
                cell_vol = np.append(cell_vol, v)

    net = Network3D(family=family, T_requested=T, alpha=alpha, tau0=tau0,
                    seed=seed, plates=plates,
                    thickness=np.array(taus),
                    volume=np.array(vols),
                    normal=np.array(normals) if normals else np.zeros((0, 3)),
                    centre=np.array(centres) if centres else np.zeros((0, 3)),
                    box=box)
    net.rho = float(np.sum(vols)) / box ** 3
    return net


# --------------------------------------------------------------------------
# voxelisation
# --------------------------------------------------------------------------

def voxelize(net: Network3D, N: int) -> np.ndarray:
    """
    Rasterise the plates onto an N x N x N grid of voxel centres.
    Returns a boolean occupancy array.
    """
    box = net.box
    h = box / N
    centres = (np.arange(N) + 0.5) * h
    occ = np.zeros((N, N, N), dtype=bool)

    for verts in net.plates:
        hull = _hull(verts)
        if hull is None:
            continue
        A, b = hull.equations[:, :3], hull.equations[:, 3]
        lo = np.maximum(np.floor(verts.min(axis=0) / h).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(verts.max(axis=0) / h).astype(int) + 1, N)
        if np.any(hi <= lo):
            continue
        gx = centres[lo[0]:hi[0]]
        gy = centres[lo[1]:hi[1]]
        gz = centres[lo[2]:hi[2]]
        if gx.size == 0 or gy.size == 0 or gz.size == 0:
            continue
        X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        inside = np.all(P @ A.T + b <= 1e-12, axis=1)
        if inside.any():
            sub = occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            sub |= inside.reshape(X.shape)
            occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
    return occ


def resolved_fraction(net: Network3D, N: int) -> Dict[str, float]:
    """How much of the thickness distribution a grid of N voxels can resolve."""
    h = net.box / N
    tau = np.asarray(net.thickness, float)
    if tau.size == 0:
        return {}
    return {
        "voxel": h,
        "tau_min": float(tau.min()),
        "tau_max": float(tau.max()),
        "frac_plates_below_1_voxel": float((tau < h).mean()),
        "frac_plates_below_2_voxel": float((tau < 2 * h).mean()),
        "mass_frac_below_1_voxel": float(
            np.asarray(net.volume)[tau < h].sum() / max(np.sum(net.volume), 1e-300)),
    }


def voxel_labels(net: Network3D, N: int) -> np.ndarray:
    """
    Rasterise plate indices (-1 = void). Plates are disjoint, so there is no
    ambiguity; this is the same loop as voxelize but keeps the identity.
    """
    box = net.box
    h = box / N
    centres = (np.arange(N) + 0.5) * h
    lab = np.full((N, N, N), -1, dtype=np.int32)
    for p_i, verts in enumerate(net.plates):
        hull = _hull(verts)
        if hull is None:
            continue
        A, b = hull.equations[:, :3], hull.equations[:, 3]
        lo = np.maximum(np.floor(verts.min(axis=0) / h).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(verts.max(axis=0) / h).astype(int) + 1, N)
        if np.any(hi <= lo):
            continue
        X, Y, Z = np.meshgrid(centres[lo[0]:hi[0]], centres[lo[1]:hi[1]],
                              centres[lo[2]:hi[2]], indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        inside = np.all(P @ A.T + b <= 1e-12, axis=1)
        if inside.any():
            sub = lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            m = inside.reshape(X.shape)
            sub[m] = p_i
            lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
    return lab


def contact_degree(net: Network3D, N: int = 64) -> Dict[str, float]:
    """
    Mean number of distinct plates each plate touches, from face-adjacent
    voxels carrying different labels.  This is the 3D counterpart of the dual
    graph degree used in two dimensions, and it is the control quantity: the
    claim is that the ordering moves the mechanics while this does not move.
    """
    lab = voxel_labels(net, N)
    pairs = set()
    for ax in range(3):
        a = np.take(lab, np.arange(0, lab.shape[ax] - 1), axis=ax)
        b = np.take(lab, np.arange(1, lab.shape[ax]), axis=ax)
        m = (a >= 0) & (b >= 0) & (a != b)
        if m.any():
            for u, v in zip(a[m].ravel(), b[m].ravel()):
                pairs.add((u, v) if u < v else (v, u))
    from collections import defaultdict
    deg = defaultdict(int)
    for u, v in pairs:
        deg[u] += 1
        deg[v] += 1
    present = [i for i in range(net.n_plates) if (lab == i).any()]
    if not present:
        return {"Z3": float("nan")}
    d = np.array([deg.get(i, 0) for i in present], dtype=float)
    return {"Z3": float(d.mean()), "Z3_sd": float(d.std()),
            "n_contacts": len(pairs), "plates_resolved": len(present),
            "plates_total": net.n_plates}
