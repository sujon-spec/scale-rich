"""
Plane-strain continuum solver, for cross-checking the beam idealisation.

The frame model in framesolver.py represents each ligament as a Timoshenko
beam with rigid joint offsets.  That is an approximation, and scale-rich
specimens sit at relative densities of 20-75% where it is not obviously a good
one.  This module builds the SAME geometry as a two-dimensional continuum,
meshes it with six-node quadratic triangles (the element the original work
uses, Abaqus CPE6), and solves it under the identical boundary conditions, so
the two can be compared directly.

Pipeline
--------
  ligament polygons  ->  shapely union  ->  gmsh second-order triangular mesh
  ->  T6 plane-strain assembly  ->  same free-sided tensile test as the frame

Verification is in verify_continuum.py: a patch test on a solid square
reproduces a uniform strain field and the exact plane-strain stress.
"""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from shapely.geometry import Polygon as ShPolygon
from shapely.ops import unary_union

# ---------------------------------------------------------------------------
# T6 plane-strain element
# ---------------------------------------------------------------------------

# 7-point Gauss rule on the unit triangle (degree 5, ample for T6)
_W = np.array([0.225,
               0.132394152788506, 0.132394152788506, 0.132394152788506,
               0.125939180544827, 0.125939180544827, 0.125939180544827]) / 2.0
_L = np.array([
    [1 / 3, 1 / 3],
    [0.059715871789770, 0.470142064105115],
    [0.470142064105115, 0.059715871789770],
    [0.470142064105115, 0.470142064105115],
    [0.797426985353087, 0.101286507323456],
    [0.101286507323456, 0.797426985353087],
    [0.101286507323456, 0.101286507323456],
])


def _shape_derivs(xi: float, eta: float) -> np.ndarray:
    """dN/dxi, dN/deta for the 6-node triangle (corners 0-2, midsides 3-5)."""
    l1, l2, l3 = xi, eta, 1.0 - xi - eta
    dN = np.zeros((2, 6))
    # d/dxi
    dN[0, 0] = 4 * l1 - 1
    dN[0, 1] = 0.0
    dN[0, 2] = -(4 * l3 - 1)
    dN[0, 3] = 4 * l2
    dN[0, 4] = -4 * l2
    dN[0, 5] = 4 * (l3 - l1)
    # d/deta
    dN[1, 0] = 0.0
    dN[1, 1] = 4 * l2 - 1
    dN[1, 2] = -(4 * l3 - 1)
    dN[1, 3] = 4 * l1
    dN[1, 4] = 4 * (l3 - l2)
    dN[1, 5] = -4 * l1
    return dN


def plane_strain_D(E: float, nu: float) -> np.ndarray:
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return c * np.array([[1.0 - nu, nu, 0.0],
                         [nu, 1.0 - nu, 0.0],
                         [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0]])


@dataclass
class Continuum:
    nodes: np.ndarray            # (N, 2)
    elements: np.ndarray         # (M, 6) node indices, T6
    E: float = 1.0
    nu: float = 0.35

    @property
    def n_dof(self) -> int:
        return 2 * len(self.nodes)

    def area(self) -> float:
        tot = 0.0
        for el in self.elements:
            xy = self.nodes[el]
            for q, (xi, eta) in enumerate(_L):
                J = _shape_derivs(xi, eta) @ xy
                tot += _W[q] * abs(np.linalg.det(J))
        return float(tot)

    def assemble(self) -> sp.csr_matrix:
        D = plane_strain_D(self.E, self.nu)
        rows, cols, vals = [], [], []
        for el in self.elements:
            xy = self.nodes[el]
            ke = np.zeros((12, 12))
            for q, (xi, eta) in enumerate(_L):
                dN = _shape_derivs(xi, eta)
                J = dN @ xy
                detJ = np.linalg.det(J)
                if abs(detJ) < 1e-18:
                    continue
                dNxy = np.linalg.solve(J, dN)          # (2, 6)
                B = np.zeros((3, 12))
                B[0, 0::2] = dNxy[0]
                B[1, 1::2] = dNxy[1]
                B[2, 0::2] = dNxy[1]
                B[2, 1::2] = dNxy[0]
                ke += _W[q] * abs(detJ) * (B.T @ D @ B)
            dofs = np.empty(12, dtype=int)
            dofs[0::2] = 2 * el
            dofs[1::2] = 2 * el + 1
            for a in range(12):
                for b in range(12):
                    rows.append(dofs[a]); cols.append(dofs[b]); vals.append(ke[a, b])
        return sp.coo_matrix((vals, (rows, cols)),
                             shape=(self.n_dof, self.n_dof)).tocsr()


def solve(mesh: Continuum, fixed: Sequence[int], values: Sequence[float],
          K: Optional[sp.csr_matrix] = None):
    if K is None:
        K = mesh.assemble()
    n = mesh.n_dof
    fixed = np.asarray(fixed, dtype=int)
    values = np.asarray(values, dtype=float)
    mask = np.ones(n, dtype=bool)
    mask[fixed] = False
    free = np.flatnonzero(mask)
    u = np.zeros(n)
    u[fixed] = values
    Kff = K[free][:, free]
    rhs = -(K[free][:, fixed] @ values)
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
    r[fixed] = K[fixed] @ u
    return u, r, K


# ---------------------------------------------------------------------------
# meshing
# ---------------------------------------------------------------------------

def mesh_polygons(polys: List[List[Tuple[float, float]]], h: float,
                  box: float = 1.0, min_area: float = 1e-9) -> Continuum:
    """
    Union a list of ligament polygons and mesh the result with second-order
    triangles of target size h.
    """
    import gmsh

    shapes = []
    for p in polys:
        try:
            g = ShPolygon(p)
            if not g.is_valid:
                g = g.buffer(0)
            if g.is_valid and g.area > min_area:
                shapes.append(g)
        except Exception:
            continue
    if not shapes:
        raise ValueError("no valid polygons")
    dom = unary_union(shapes)
    dom = dom.intersection(ShPolygon([(0, 0), (box, 0), (box, box), (0, box)]))
    if dom.is_empty:
        raise ValueError("empty domain after clipping")
    parts = list(dom.geoms) if dom.geom_type == "MultiPolygon" else [dom]
    parts = [p for p in parts if p.area > min_area]
    if not parts:
        raise ValueError("no domain parts")

    gmsh.initialize()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.Verbosity", 0)
            gmsh.model.add("sr")
            surfaces = []
            for part in parts:
                loops = []
                for ring in [part.exterior] + list(part.interiors):
                    coords = list(ring.coords)[:-1]
                    if len(coords) < 3:
                        continue
                    pts = [gmsh.model.geo.addPoint(x, y, 0.0, h) for x, y in coords]
                    lines = [gmsh.model.geo.addLine(pts[i], pts[(i + 1) % len(pts)])
                             for i in range(len(pts))]
                    loops.append(gmsh.model.geo.addCurveLoop(lines))
                if loops:
                    surfaces.append(gmsh.model.geo.addPlaneSurface(loops))
            gmsh.model.geo.synchronize()
            gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
            gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h / 6.0)
            gmsh.option.setNumber("Mesh.Algorithm", 5)
            gmsh.model.mesh.generate(2)
            gmsh.model.mesh.setOrder(2)

            ntags, ncoords, _ = gmsh.model.mesh.getNodes()
            order = np.argsort(ntags)
            tag_index = {int(t): i for i, t in enumerate(ntags[order])}
            nodes = ncoords.reshape(-1, 3)[order][:, :2]

            etypes, etags, enodes = gmsh.model.mesh.getElements(2)
            tris = None
            for et, en in zip(etypes, enodes):
                if et == 9:                       # 6-node second-order triangle
                    tris = np.array([tag_index[int(t)] for t in en]).reshape(-1, 6)
            if tris is None:
                raise ValueError("gmsh produced no T6 elements")
        return Continuum(nodes=nodes, elements=tris)
    finally:
        gmsh.finalize()


def solid_square(h: float, box: float = 1.0) -> Continuum:
    return mesh_polygons([[(0, 0), (box, 0), (box, box), (0, box)]], h, box=box)


# ---------------------------------------------------------------------------
# the same tests as the frame model
# ---------------------------------------------------------------------------

def tensile_test(mesh: Continuum, axis: str = "y", box: float = 1.0,
                 tol: float = 1e-7) -> Dict[str, float]:
    """
    Free-sided tensile test: loaded edges gripped, lateral surfaces free.
    Identical to metrics.tensile_test for the frame model.
    """
    c = 1 if axis == "y" else 0
    coord = mesh.nodes[:, c]
    lo = np.flatnonzero(np.abs(coord) < tol)
    hi = np.flatnonzero(np.abs(coord - box) < tol)
    if lo.size == 0 or hi.size == 0:
        return {"E": np.nan}
    fixed, vals = [], []
    for n in lo:
        fixed += [2 * n, 2 * n + 1]; vals += [0.0, 0.0]
    for n in hi:
        fixed += [2 * n, 2 * n + 1]
        vals += ([0.0, 1.0] if c == 1 else [1.0, 0.0])
    u, r, _ = solve(mesh, fixed, vals)
    F = float(sum(r[2 * n + c] for n in hi))
    return {"E": F / box, "n_nodes": len(mesh.nodes),
            "n_elements": len(mesh.elements)}


def affine_test(mesh: Continuum, box: float = 1.0,
                tol: float = 1e-7) -> Dict[str, float]:
    """Affine boundary conditions, for comparison with the original protocol."""
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    on = ((np.abs(x) < tol) | (np.abs(x - box) < tol) |
          (np.abs(y) < tol) | (np.abs(y - box) < tol))
    bn = np.flatnonzero(on)
    if bn.size == 0:
        return {"C11": np.nan}
    eps = np.array([[0.0, 0.0], [0.0, 1.0]])
    fixed, vals = [], []
    for n in bn:
        d = eps @ mesh.nodes[n]
        fixed += [2 * n, 2 * n + 1]
        vals += [d[0], d[1]]
    u, r, _ = solve(mesh, fixed, vals)
    sig = np.zeros((2, 2))
    for n in bn:
        f = np.array([r[2 * n], r[2 * n + 1]])
        sig += np.outer(f, mesh.nodes[n])
    sig = 0.5 * (sig + sig.T) / (box * box)
    return {"C11": float(sig[1, 1])}
