"""
Progressive brittle failure of a frame, and the notched-specimen test.

Algorithm
---------
Everything is linear until an element breaks, so there is no need to step the
load.  Solve once at unit applied displacement, compute every element's peak
fibre stress, and scale the load by the factor that makes exactly one element
reach the failure stress.  Record that point, delete the element, re-solve.
One linear solve per broken element, and the envelope is exact.

This is the standard scheme for brittle beam and fuse networks (Alava,
Nukala, Zapperi).  It gives the quasi-static envelope; under true
displacement control the specimen jumps across any snap-back, which is what
`envelope()` reconstructs.

Stress measure
--------------
For a beam the peak fibre stress is axial plus bending, evaluated at both
ends, where the moment is extremal:
    sigma = |N| / A  +  6 |M| / (t^2 b)
Base material is uniform, so the element that breaks first is simply the one
with the largest sigma; the absolute failure stress only sets the scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import framesolver as fs


# --------------------------------------------------------------------------
# element force recovery
# --------------------------------------------------------------------------

def element_peak_stress(frame: fs.Frame, u: np.ndarray,
                        alive: np.ndarray) -> np.ndarray:
    """Peak fibre stress in every element; np.nan for dead ones."""
    Eb, G = frame.E_beam, frame.G
    out = np.full(len(frame.elements), np.nan)
    for m, (n1, n2) in enumerate(frame.elements):
        if not alive[m]:
            continue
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
        I = frame.depth * t ** 3 / 12.0

        dofs = [3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2]
        dg = u[dofs]
        dl = fs.rotation(cx, sx) @ dg
        if a != 0.0 or b != 0.0:
            dl = fs.offset_transform(a, b) @ dl
        f = fs.beam_stiffness_local(Lf, Eb, G, t, frame.depth) @ dl

        N = abs(f[3])
        M1, M2 = abs(f[2]), abs(f[5])
        sig_ax = N / A
        sig_b = 6.0 * max(M1, M2) / (t * t * frame.depth)
        out[m] = sig_ax + sig_b
    return out


# --------------------------------------------------------------------------
# test set-ups
# --------------------------------------------------------------------------

def tensile_bcs(frame: fs.Frame, box: float = 1.0, tol: float = 1e-9):
    """
    Clamped-grip uniaxial tension along y: bottom edge fully fixed, top edge
    pulled by a unit displacement with u = 0 (a real gripped specimen).
    Returns (fixed_dofs, unit_values, top_nodes).
    """
    y = frame.nodes[:, 1]
    bot = np.flatnonzero(np.abs(y) < tol)
    top = np.flatnonzero(np.abs(y - box) < tol)
    fixed, vals = [], []
    for n in bot:
        fixed += [3 * n, 3 * n + 1]
        vals += [0.0, 0.0]
    for n in top:
        fixed += [3 * n, 3 * n + 1]
        vals += [0.0, 1.0]
    return np.array(fixed, dtype=int), np.array(vals, dtype=float), top


def apply_notch(frame: fs.Frame, a_over_w: float = 0.3, y0: float = 0.5,
                box: float = 1.0, tol: float = 1e-9) -> fs.Frame:
    """
    Cut a sharp edge crack of length a_over_w * box into the left-hand side
    at height y0, WITHOUT removing material.

    A crack is a loss of connection, not a loss of mass.  Two things happen
    along the crack line for x <= a:
      * an element that crosses y0 is split in two at the crossing point, the
        two halves attaching to different copies of that point;
      * a node sitting on y0 is duplicated, and the elements that hang below
        keep the original while those above move to the copy.
    Deleting elements instead would cut the density as well as the
    connectivity, and the comparison would no longer be at matched density.
    """
    nodes = [np.asarray(p, dtype=float) for p in frame.nodes]
    elements = list(frame.elements)
    thick = list(frame.thickness)
    off_a = list(frame.offset_a)
    off_b = list(frame.offset_b)
    a = a_over_w * box

    # --- 1. split elements that cross the crack line ---------------------
    new_elements, new_thick, new_a, new_b = [], [], [], []
    for m, (n1, n2) in enumerate(elements):
        p, q = nodes[n1], nodes[n2]
        s1, s2 = p[1] - y0, q[1] - y0
        if s1 * s2 < 0:
            t = s1 / (s1 - s2)
            x = p + t * (q - p)
            if x[0] <= a:
                lo = len(nodes); nodes.append(x.copy())
                hi = len(nodes); nodes.append(x.copy())
                below_first = s1 < 0
                e1 = (n1, lo if below_first else hi)
                e2 = (hi if below_first else lo, n2)
                for e in (e1, e2):
                    new_elements.append(e)
                    new_thick.append(thick[m])
                new_a += [off_a[m], 0.0]
                new_b += [0.0, off_b[m]]
                continue
        new_elements.append((n1, n2))
        new_thick.append(thick[m])
        new_a.append(off_a[m])
        new_b.append(off_b[m])

    # --- 2. duplicate nodes that sit exactly on the crack line -----------
    on_line = [i for i, p in enumerate(nodes)
               if abs(p[1] - y0) < tol and p[0] <= a + tol]
    copy_of = {}
    for i in on_line:
        copy_of[i] = len(nodes)
        nodes.append(nodes[i].copy())

    final = []
    for (n1, n2) in new_elements:
        a1, a2 = n1, n2
        for k, other in ((0, n2), (1, n1)):
            idx = n1 if k == 0 else n2
            if idx in copy_of:
                # does this element hang above or below the crack?
                side = nodes[other][1] - y0
                if side > tol:
                    if k == 0:
                        a1 = copy_of[idx]
                    else:
                        a2 = copy_of[idx]
        final.append((a1, a2))

    coords = np.array(nodes)
    used = sorted({i for e in final for i in e})
    remap = {old: new for new, old in enumerate(used)}
    return fs.Frame(
        nodes=coords[used],
        elements=[(remap[x], remap[y]) for x, y in final],
        thickness=np.array(new_thick),
        offset_a=np.array(new_a),
        offset_b=np.array(new_b),
        E=frame.E, nu=frame.nu, depth=frame.depth,
        plane_strain=frame.plane_strain,
    )


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

@dataclass
class DamageRun:
    delta: np.ndarray            # applied displacement at each break
    force: np.ndarray            # reaction on the pulled edge at each break
    broken: np.ndarray           # element index broken at each step
    broken_xy: np.ndarray        # its midpoint
    n_elements: int
    stopped: str = ""
    sigma_hist: object = None     # (n_steps, n_el0) peak fibre stress, NaN = dead
    u_hist: object = None         # (n_steps, 3*n_nodes) nodal dof at that load
    scale: object = None          # (n_steps,) load factor applied to the unit solve

    def envelope(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Displacement-controlled response, starting from the unloaded state.
        The applied displacement only ever increases, so a snap-back is
        traversed as an instantaneous force drop at constant displacement.
        """
        d = np.concatenate([[0.0], np.maximum.accumulate(self.delta)])
        f = np.concatenate([[0.0], self.force])
        return d, f

    def summary(self) -> Dict[str, float]:
        if len(self.force) == 0:
            return {}
        d, f = self.envelope()
        trapz = getattr(np, "trapezoid", None) or np.trapz
        ip = int(np.argmax(f))
        Fmax = float(f[ip])
        tail = np.flatnonzero(f[ip:] < 0.10 * Fmax)
        end = ip + (int(tail[0]) if tail.size else len(f) - ip - 1)
        W_peak = float(trapz(f[:ip + 1], d[:ip + 1]))
        W_tot = float(trapz(f[:end + 1], d[:end + 1]))
        xy = self.broken_xy[:max(end, 1)]
        spread = float(np.std(xy[:, 1])) if len(xy) > 1 else 0.0
        return {
            "F_max": Fmax,
            "delta_at_peak": float(d[ip]),
            "stiffness": float(f[1] / d[1]) if d[1] > 0 else np.nan,
            "work_to_peak": W_peak,
            "work_total": W_tot,
            "work_post_peak": W_tot - W_peak,
            "ductility": (W_tot - W_peak) / W_peak if W_peak > 0 else 0.0,
            "n_break_at_peak": ip,
            "n_break_total": end,
            "frac_broken_at_peak": ip / self.n_elements,
            "damage_spread_y": spread,
        }


def run(frame: fs.Frame, box: float = 1.0, max_breaks: Optional[int] = None,
        stop_ratio: float = 0.04, sigma_f: float = 1.0,
        verbose: bool = False, record: bool = False) -> DamageRun:
    """
    Pull the frame to destruction, one element at a time.

    stop_ratio : stop once the force has fallen below this fraction of peak.
    """
    frame = fs.Frame(nodes=frame.nodes.copy(), elements=list(frame.elements),
                     thickness=frame.thickness.copy(),
                     offset_a=frame.offset_a.copy(),
                     offset_b=frame.offset_b.copy(),
                     E=frame.E, nu=frame.nu, depth=frame.depth,
                     plane_strain=frame.plane_strain)
    n_el0 = len(frame.elements)
    if max_breaks is None:
        max_breaks = max(50, int(0.6 * n_el0))

    alive = np.ones(n_el0, dtype=bool)
    fixed, unit_vals, top = tensile_bcs(frame, box=box)

    deltas, forces, order, order_xy = [], [], [], []
    sig_hist, u_hist, lam_hist = [], [], []
    base_thick = frame.thickness.copy()
    stopped = "max_breaks"

    for step in range(max_breaks):
        frame.thickness = np.where(alive, base_thick, 0.0)
        # a dead element must contribute nothing at all
        live_idx = np.flatnonzero(alive)
        sub = fs.Frame(nodes=frame.nodes,
                       elements=[frame.elements[m] for m in live_idx],
                       thickness=base_thick[live_idx],
                       offset_a=frame.offset_a[live_idx],
                       offset_b=frame.offset_b[live_idx],
                       E=frame.E, nu=frame.nu, depth=frame.depth,
                       plane_strain=frame.plane_strain)
        try:
            u, r, _ = fs.solve(sub, fixed, unit_vals)
        except Exception as exc:                      # singular / disconnected
            stopped = "solver: %s" % type(exc).__name__
            break

        sig = element_peak_stress(sub, u, np.ones(len(live_idx), dtype=bool))
        if not np.any(np.isfinite(sig)) or np.nanmax(sig) <= 0:
            stopped = "no stress"
            break
        j_local = int(np.nanargmax(sig))
        lam = sigma_f / sig[j_local]
        if record:
            g = np.full(n_el0, np.nan)
            g[live_idx] = sig * lam      # stress at the load that breaks one
            sig_hist.append(g)
            u_hist.append(lam * u)
            lam_hist.append(lam)

        F_unit = float(sum(r[3 * n + 1] for n in top))
        deltas.append(lam * 1.0)
        forces.append(lam * F_unit)
        m_global = int(live_idx[j_local])
        order.append(m_global)
        n1, n2 = frame.elements[m_global]
        order_xy.append(0.5 * (frame.nodes[n1] + frame.nodes[n2]))
        alive[m_global] = False

        if verbose and step % 25 == 0:
            print("    step %4d  delta=%.4g F=%.4g  broke el %d"
                  % (step, deltas[-1], forces[-1], m_global), flush=True)

        f_arr = np.array(forces)
        if len(f_arr) > 5 and f_arr[-1] < stop_ratio * f_arr.max():
            stopped = "force collapsed"
            break
        if alive.sum() < 3:
            stopped = "exhausted"
            break

    return DamageRun(delta=np.array(deltas), force=np.array(forces),
                     broken=np.array(order, dtype=int),
                     broken_xy=np.array(order_xy) if order_xy else np.zeros((0, 2)),
                     n_elements=n_el0, stopped=stopped,
                     sigma_hist=(np.array(sig_hist) if sig_hist else None),
                     u_hist=(np.array(u_hist) if u_hist else None),
                     scale=(np.array(lam_hist) if lam_hist else None))


def notch_sensitivity(frame: fs.Frame, a_over_w: float = 0.3,
                      **kw) -> Dict[str, float]:
    """Strength and work with and without an edge notch, and their ratios."""
    plain = run(frame, **kw).summary()
    notched = run(apply_notch(frame, a_over_w=a_over_w), **kw).summary()
    out = {"plain_" + k: v for k, v in plain.items()}
    out.update({"notched_" + k: v for k, v in notched.items()})
    if plain and notched and plain.get("F_max"):
        out["strength_retention"] = notched["F_max"] / plain["F_max"]
        if plain.get("work_total"):
            out["work_retention"] = notched["work_total"] / plain["work_total"]
    return out
