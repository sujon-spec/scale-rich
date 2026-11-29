"""
Structural and mechanical descriptors for scale-rich networks.

The question these answer: at identical relative density, identical thickness
distribution and identical mean connectivity, why is the ordered family
several times stiffer and stronger than its decorrelated controls?

energy_partition   how much strain energy sits in stretching vs bending.
                   Deshpande, Ashby & Fleck (2001) make this THE distinction
                   in architected materials, and classical Maxwell counting
                   says connectivity decides it.  Here connectivity is held
                   fixed, so if the partition still moves, Maxwell counting
                   is not the controlling variable.
backbone_threshold the mass fraction that has to be kept, thickest ligaments
                   first, before the retained subnetwork spans the sample.
                   Unlike classical rigidity percolation this is a
                   correlated, deterministic pruning of a heavy-tailed
                   thickness distribution, and it is measured in mass rather
                   than in bond number.
pruning_curve      stiffness of the thickest-phi fraction of the material,
                   the mechanical counterpart of the above.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import framesolver as fs


# --------------------------------------------------------------------------
# energy partition
# --------------------------------------------------------------------------

def element_energies(frame: fs.Frame, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Axial and bending strain energy of every element.

    The element end forces come from the beam stiffness, so the split is
    exact for the model: axial energy is N^2 L / (2 E A), and the rest of
    the element energy is bending plus shear.
    """
    Eb, G = frame.E_beam, frame.G
    n_el = len(frame.elements)
    U_ax = np.zeros(n_el)
    U_bend = np.zeros(n_el)
    for m, (n1, n2) in enumerate(frame.elements):
        p, q = frame.nodes[n1], frame.nodes[n2]
        d = q - p
        L = float(np.hypot(d[0], d[1]))
        if L <= 0:
            continue
        cx, sx = d[0] / L, d[1] / L
        a, b = float(frame.offset_a[m]), float(frame.offset_b[m])
        Lf = L - a - b
        if Lf <= 1e-12:
            Lf = 1e-3 * L
            a = b = 0.5 * (L - Lf)
        t = frame.thickness[m]
        A = t * frame.depth

        dofs = [3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2]
        dl = fs.rotation(cx, sx) @ u[dofs]
        if a != 0.0 or b != 0.0:
            dl = fs.offset_transform(a, b) @ dl
        k = fs.beam_stiffness_local(Lf, Eb, G, t, frame.depth)
        f = k @ dl
        U_tot = 0.5 * float(dl @ f)
        N = f[3]
        U_a = 0.5 * N * N * Lf / (Eb * A)
        U_ax[m] = U_a
        U_bend[m] = max(U_tot - U_a, 0.0)
    return U_ax, U_bend


def tensile_test(frame: fs.Frame, axis: str = "y", box: float = 1.0,
                 tol: float = 1e-9) -> Dict[str, float]:
    """
    Numerical tensile test with free lateral surfaces: the two loaded edges
    are gripped, the other two are left free.

    This matters more than it looks.  Affine boundary conditions clamp every
    boundary node to a uniform field, which suppresses bending: a hexagonal
    honeycomb, the textbook bending-dominated architecture, comes out 99.5%
    stretching under them.  A free-sided specimen can deform non-affinely,
    so the bending mechanism survives and the stretching fraction means what
    it says.  It is also what a real test does.
    """
    c = 1 if axis == "y" else 0
    coord = frame.nodes[:, c]
    lo = np.flatnonzero(np.abs(coord) < tol)
    hi = np.flatnonzero(np.abs(coord - box) < tol)
    if lo.size == 0 or hi.size == 0:
        return {"E": np.nan, "stretch_frac": np.nan}
    fixed, vals = [], []
    for n in lo:
        fixed += [3 * n, 3 * n + 1]
        vals += [0.0, 0.0]
    for n in hi:
        fixed += [3 * n, 3 * n + 1]
        vals += ([0.0, 1.0] if c == 1 else [1.0, 0.0])
    fixed = np.array(fixed, dtype=int)
    vals = np.array(vals, dtype=float)
    u, r, _ = fs.solve(frame, fixed, vals)
    F = float(sum(r[3 * n + c] for n in hi))
    Ua, Ub = element_energies(frame, u)
    tot = Ua.sum() + Ub.sum()
    return {
        "E": F / box,                      # unit box, unit strain
        "stretch_frac": float(Ua.sum() / tot) if tot > 0 else np.nan,
        "U_total": float(tot),
    }


def energy_partition(frame: fs.Frame, box: float = 1.0) -> Dict[str, float]:
    """
    Stretching fraction of the strain energy, averaged over tension along x
    and along y, with free lateral surfaces.

    s = 1 is a fully stretching-dominated network, s = 0 fully bending
    dominated.  Gibson & Ashby scaling follows: E ~ rho for stretching,
    E ~ rho^3 for bending.
    """
    tx = tensile_test(frame, "x", box=box)
    ty = tensile_test(frame, "y", box=box)
    return {
        "stretch_frac": float(np.nanmean([tx["stretch_frac"], ty["stretch_frac"]])),
        "stretch_frac_x": tx["stretch_frac"],
        "stretch_frac_y": ty["stretch_frac"],
        "E_tensile_x": tx["E"],
        "E_tensile_y": ty["E"],
        "E_tensile": float(np.nanmean([tx["E"], ty["E"]])),
    }


# --------------------------------------------------------------------------
# thickness-ordered backbone
# --------------------------------------------------------------------------

class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def backbone_threshold(frame: fs.Frame, box: float = 1.0,
                       tol: float = 1e-9) -> Dict[str, float]:
    """
    Add elements thickest-first and record the mass fraction at which the
    retained subnetwork first spans the box, in y and in x.

    phi_c small  -> a few thick members already span: a coarse backbone.
    phi_c large  -> spanning needs nearly all the material: no backbone.
    """
    n_nodes = frame.n_nodes
    y = frame.nodes[:, 1]
    x = frame.nodes[:, 0]
    TOP, BOT, LEFT, RIGHT = n_nodes, n_nodes + 1, n_nodes + 2, n_nodes + 3
    dsu = _DSU(n_nodes + 4)

    lengths = frame.lengths()
    mass = lengths * frame.thickness
    total = mass.sum()
    if total <= 0:
        return {"phi_c_y": np.nan, "phi_c_x": np.nan, "phi_c": np.nan}

    order = np.argsort(-frame.thickness)
    seen_nodes = set()
    cum = 0.0
    phi_y = phi_x = np.nan
    for m in order:
        n1, n2 = frame.elements[m]
        cum += mass[m]
        dsu.union(n1, n2)
        for nd in (n1, n2):
            if nd in seen_nodes:
                continue
            seen_nodes.add(nd)
            if y[nd] > box - tol:
                dsu.union(nd, TOP)
            if y[nd] < tol:
                dsu.union(nd, BOT)
            if x[nd] > box - tol:
                dsu.union(nd, RIGHT)
            if x[nd] < tol:
                dsu.union(nd, LEFT)
        if np.isnan(phi_y) and dsu.find(TOP) == dsu.find(BOT):
            phi_y = cum / total
        if np.isnan(phi_x) and dsu.find(LEFT) == dsu.find(RIGHT):
            phi_x = cum / total
        if not np.isnan(phi_y) and not np.isnan(phi_x):
            break
    return {"phi_c_y": float(phi_y), "phi_c_x": float(phi_x),
            "phi_c": float(np.nanmean([phi_y, phi_x]))}


def pruning_curve(frame: fs.Frame, fractions: Sequence[float] = (1.0, 0.8, 0.6,
                                                                 0.45, 0.35,
                                                                 0.25, 0.18),
                  box: float = 1.0) -> List[Dict[str, float]]:
    """
    Keep only the thickest `phi` fraction of the mass and homogenise.
    The mechanical counterpart of backbone_threshold.
    """
    lengths = frame.lengths()
    mass = lengths * frame.thickness
    total = mass.sum()
    order = np.argsort(-frame.thickness)
    cum = np.cumsum(mass[order]) / total
    rows = []
    for phi in fractions:
        n_keep = int(np.searchsorted(cum, phi) + 1)
        keep = np.sort(order[:n_keep])
        sub = fs.Frame(nodes=frame.nodes,
                       elements=[frame.elements[m] for m in keep],
                       thickness=frame.thickness[keep],
                       offset_a=frame.offset_a[keep],
                       offset_b=frame.offset_b[keep],
                       E=frame.E, nu=frame.nu, depth=frame.depth,
                       plane_strain=frame.plane_strain)
        try:
            C = fs.homogenize(sub, box=box)
            Emin, Emax, _ = fs.anisotropy(C)
        except Exception:
            Emin = Emax = np.nan
        rows.append({"phi": float(cum[n_keep - 1]), "rho": float(sub.solid_area()),
                     "Emin": Emin, "Emax": Emax, "n_elements": len(keep)})
    return rows


# --------------------------------------------------------------------------
# connectivity bookkeeping
# --------------------------------------------------------------------------

def maxwell(frame: fs.Frame) -> Dict[str, float]:
    """
    Node-level connectivity of the frame, and the Maxwell count for a
    pin-jointed 2-D truss of the same topology.  Z = 4 is the isostatic
    point; below it a pin-jointed network of this topology would be floppy
    and a real one carries load by bending.
    """
    from collections import Counter
    deg = Counter()
    for (a, b) in frame.elements:
        deg[a] += 1
        deg[b] += 1
    if not deg:
        return {"Z": np.nan}
    d = np.array(list(deg.values()), dtype=float)
    n_nodes = len(deg)
    n_el = len(frame.elements)
    # discount dangling ends, which carry no load in a truss
    core = d[d >= 2]
    return {
        "Z": float(d.mean()),
        "Z_core": float(core.mean()) if core.size else np.nan,
        "frac_dangling": float((d < 2).mean()),
        "maxwell_count": float(2 * n_nodes - n_el),
    }


def all_metrics(frame: fs.Frame, box: float = 1.0,
                with_partition: bool = True) -> Dict[str, float]:
    out = {}
    out.update(maxwell(frame))
    out.update(backbone_threshold(frame, box=box))
    if with_partition:
        out.update(energy_partition(frame, box=box))
    return out
