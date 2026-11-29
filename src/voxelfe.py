"""
Matrix-free voxel finite elements in three dimensions.

Every solid voxel is an identical trilinear hexahedron, so there is exactly one
element stiffness matrix for the whole model and the global operator never has
to be assembled.  K u is evaluated by gathering the displacement at each
element's eight nodes, contracting with the single 24x24 element matrix, and
scattering the result back.  That makes a conjugate-gradient solve on a
64^3 grid cheap in plain numpy.

This is the standard approach for image-based finite elements on porous
solids, and it suits a voxelised scale-rich network exactly: no meshing step
can fail, and the geometry is whatever the rasteriser produced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

# 2-point Gauss rule per direction
_G = np.array([-1.0, 1.0]) / np.sqrt(3.0)
# node ordering of the unit cube, matching the (i, j, k) offsets below
_OFF = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=int)


def _hex8_stiffness(h: float, E: float, nu: float) -> np.ndarray:
    """24x24 stiffness of a cube of side h, isotropic linear elastic."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.array([
        [lam + 2 * mu, lam, lam, 0, 0, 0],
        [lam, lam + 2 * mu, lam, 0, 0, 0],
        [lam, lam, lam + 2 * mu, 0, 0, 0],
        [0, 0, 0, mu, 0, 0],
        [0, 0, 0, 0, mu, 0],
        [0, 0, 0, 0, 0, mu],
    ])
    sign = 2.0 * _OFF - 1.0                      # corner signs in [-1, 1]^3
    K = np.zeros((24, 24))
    for a in _G:
        for b in _G:
            for c in _G:
                xi = np.array([a, b, c])
                # dN/dxi for the trilinear cube
                dN = np.empty((3, 8))
                for n in range(8):
                    s = sign[n]
                    dN[0, n] = 0.125 * s[0] * (1 + s[1] * xi[1]) * (1 + s[2] * xi[2])
                    dN[1, n] = 0.125 * (1 + s[0] * xi[0]) * s[1] * (1 + s[2] * xi[2])
                    dN[2, n] = 0.125 * (1 + s[0] * xi[0]) * (1 + s[1] * xi[1]) * s[2]
                dNx = dN * (2.0 / h)             # Jacobian is (h/2) I
                detJ = (h / 2.0) ** 3
                B = np.zeros((6, 24))
                B[0, 0::3] = dNx[0]
                B[1, 1::3] = dNx[1]
                B[2, 2::3] = dNx[2]
                B[3, 0::3] = dNx[1]; B[3, 1::3] = dNx[0]
                B[4, 1::3] = dNx[2]; B[4, 2::3] = dNx[1]
                B[5, 0::3] = dNx[2]; B[5, 2::3] = dNx[0]
                K += detJ * (B.T @ D @ B)
    return K


@dataclass
class VoxelModel:
    occ: np.ndarray            # (N, N, N) bool
    box: float = 1.0
    E: float = 1.0
    nu: float = 0.35

    def __post_init__(self):
        self.N = int(self.occ.shape[0])
        self.h = self.box / self.N
        self.Ke = _hex8_stiffness(self.h, self.E, self.nu)
        idx = np.argwhere(self.occ)                        # (M, 3)
        self.cells = idx
        M = len(idx)
        nn = self.N + 1
        # global node id of each element's eight corners
        corners = idx[:, None, :] + _OFF[None, :, :]       # (M, 8, 3)
        gid = (corners[:, :, 0] * nn + corners[:, :, 1]) * nn + corners[:, :, 2]
        used, inv = np.unique(gid.ravel(), return_inverse=True)
        self.node_ids = used
        self.enodes = inv.reshape(M, 8)                    # local -> compact id
        self.n_nodes = len(used)
        self.n_dof = 3 * self.n_nodes
        # coordinates of the compact nodes
        k = used % nn
        j = (used // nn) % nn
        i = used // (nn * nn)
        self.coords = np.stack([i, j, k], axis=1) * self.h
        # DOF indices per element
        d = np.empty((M, 24), dtype=np.int64)
        d[:, 0::3] = 3 * self.enodes
        d[:, 1::3] = 3 * self.enodes + 1
        d[:, 2::3] = 3 * self.enodes + 2
        self.edofs = d

    def matvec(self, u: np.ndarray) -> np.ndarray:
        ue = u[self.edofs]                                  # (M, 24)
        fe = ue @ self.Ke.T                                 # (M, 24)
        out = np.bincount(self.edofs.ravel(), weights=fe.ravel(),
                          minlength=self.n_dof)
        return out

    def diagonal(self) -> np.ndarray:
        d = np.diag(self.Ke)
        return np.bincount(self.edofs.ravel(),
                           weights=np.tile(d, len(self.edofs)),
                           minlength=self.n_dof)

    def solid_fraction(self) -> float:
        return float(self.occ.mean())


def solve_cg(model: VoxelModel, fixed: np.ndarray, values: np.ndarray,
             tol: float = 3e-7, maxiter: int = 30000) -> Tuple[np.ndarray, Dict]:
    """
    Preconditioned conjugate gradients with the prescribed DOFs eliminated.
    Also pins any node that carries no stiffness, which happens wherever the
    rasteriser left an isolated voxel.
    """
    n = model.n_dof
    u = np.zeros(n)
    u[fixed] = values
    free_mask = np.ones(n, dtype=bool)
    free_mask[fixed] = False
    diag = model.diagonal()
    dead = diag <= 0
    free_mask &= ~dead
    free = np.flatnonzero(free_mask)

    b = -model.matvec(u)[free]
    M_inv = 1.0 / diag[free]

    x = np.zeros(free.size)
    r = b.copy()
    z = M_inv * r
    p = z.copy()
    rz = float(r @ z)
    b_norm = float(np.linalg.norm(b)) or 1.0
    full = np.zeros(n)
    it = 0
    for it in range(1, maxiter + 1):
        full[:] = 0.0
        full[free] = p
        Ap = model.matvec(full)[free]
        pAp = float(p @ Ap)
        if pAp <= 0:
            break
        a = rz / pAp
        x += a * p
        r -= a * Ap
        if np.linalg.norm(r) / b_norm < tol:
            break
        z = M_inv * r
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    u[free] = x
    resid = float(np.linalg.norm(r) / b_norm)
    return u, {"iterations": it, "residual": resid,
               "converged": resid < tol * 10}


def tensile_test(model: VoxelModel, axis: int = 2,
                 tol: float = 1e-9) -> Dict[str, float]:
    """
    Free-sided tensile test along `axis`: the two loaded faces are gripped,
    the lateral surfaces are free.  Identical in spirit to the 2D protocol.
    """
    c = model.coords[:, axis]
    lo = np.flatnonzero(c < tol)
    hi = np.flatnonzero(c > model.box - tol)
    if lo.size == 0 or hi.size == 0:
        return {"E": np.nan, "note": "no gripped nodes"}
    fixed, values = [], []
    for nd in lo:
        fixed += [3 * nd, 3 * nd + 1, 3 * nd + 2]
        values += [0.0, 0.0, 0.0]
    for nd in hi:
        v = [0.0, 0.0, 0.0]
        v[axis] = 1.0
        fixed += [3 * nd, 3 * nd + 1, 3 * nd + 2]
        values += v
    fixed = np.array(fixed, dtype=np.int64)
    values = np.array(values, dtype=float)
    u, info = solve_cg(model, fixed, values)
    f = model.matvec(u)
    F = float(f[3 * hi + axis].sum())
    # unit box, unit applied strain: E = F / area
    return {"E": F / (model.box ** 2), "iterations": info["iterations"],
            "residual": info["residual"], "converged": info["converged"],
            "n_dof": model.n_dof, "rho": model.solid_fraction()}
