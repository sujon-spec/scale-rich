"""
Turn a scale-rich network into a frame model.

Geometry
--------
In the SR generator a ligament is a ribbon that splits one cell; it never
crosses anything.  The frame idealisation puts a node where two ligament
MIDLINES intersect, so every node lies exactly on both midlines and the
elements along one ligament stay collinear.  A ligament is then a chain of
elements between its contact nodes, all carrying that ligament's thickness.

Joint offsets
-------------
Where ligament b terminates on ligament a at angle phi, the physical joint
region extends along b's axis by (tau_a / 2) / sin(phi).  That length is
treated as rigid, which is what keeps a beam model usable at the high
relative densities scale-rich specimens actually occupy.  Offsets are capped
so they can never swallow a whole element.

Known approximation
-------------------
One node per ligament pair.  If two ligaments touch in two separate places
(possible for a sliver cell bounded by both sides of the same ribbon) this
merges them.  The converter counts such cases and reports them.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

import framesolver as fs

BORDERS = {"b1", "b2", "b3", "b4"}
BORDER_LINE = {           # (point on line, direction)
    "b1": ((0.0, 0.0), (1.0, 0.0)),
    "b2": ((0.0, 0.0), (0.0, 1.0)),
    "b3": ((0.0, 1.0), (1.0, 0.0)),
    "b4": ((1.0, 0.0), (0.0, 1.0)),
}


def _line_of_ligament(poly) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    ms = getattr(poly, "middle_segment", None)
    if ms is None:
        return None
    p = np.array(ms.start, dtype=float)
    q = np.array(ms.end, dtype=float)
    d = q - p
    n = np.linalg.norm(d)
    if n < 1e-14:
        return None
    return p, d / n


def _intersect(p1, d1, p2, d2) -> Optional[np.ndarray]:
    """Intersection of two infinite lines; None if near-parallel."""
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    dp = p2 - p1
    t = (dp[0] * d2[1] - dp[1] * d2[0]) / den
    return p1 + t * d1


def build_frame(net, cap: float = 0.45, use_offsets: bool = True,
                box: float = 1.0, verbose: bool = False) -> Tuple[fs.Frame, dict]:
    """
    Convert a nullmodels.Network into a framesolver.Frame.

    cap : an offset is never allowed past this fraction of its element length.
    Returns (frame, diagnostics).
    """
    polys = net._polys
    segs = net._segs

    lines: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    thick: Dict[int, float] = {}
    keys = sorted(polys)
    for pos, k in enumerate(keys):
        ln = _line_of_ligament(polys[k])
        if ln is None:
            continue
        lines[k] = ln
        thick[k] = float(net.thickness[pos])

    # ---- contacts -------------------------------------------------------
    # pair -> list of contact vertices, so multiplicity can be detected
    contacts: Dict[Tuple, List[np.ndarray]] = {}
    for seg_id, seg in segs.items():
        sid = str(seg_id)
        if "_" not in sid:
            continue
        a = int(sid.split("_")[0])
        if a not in lines:
            continue
        for nb, vert in (getattr(seg, "neighbors", {}) or {}).items():
            nb = str(nb)
            if nb in BORDERS:
                key = (a, nb)
            else:
                b = int(nb.split("_")[0])
                if b == a or b not in lines:
                    continue
                key = (a, b) if a < b else (b, a)
            try:
                contacts.setdefault(key, []).append(np.asarray(vert, dtype=float))
            except Exception:
                contacts.setdefault(key, [])

    # count pairs that genuinely touch twice
    double = 0
    for key, verts in contacts.items():
        if len(verts) < 2:
            continue
        V = np.array(verts)
        if V.ndim == 2 and np.linalg.norm(V.max(0) - V.min(0)) > 0.05:
            double += 1

    # ---- nodes ----------------------------------------------------------
    node_xy: List[np.ndarray] = []
    node_of_pair: Dict[Tuple, int] = {}
    on_ligament: Dict[int, List[Tuple[float, int, object]]] = {k: [] for k in lines}

    for key in contacts:
        a, other = key
        p1, d1 = lines[a]
        if isinstance(other, str):
            bp, bd = BORDER_LINE[other]
            p2, d2 = np.array(bp), np.array(bd)
            partner = other
        else:
            p2, d2 = lines[other]
            partner = other
        x = _intersect(p1, d1, p2, d2)
        if x is None:
            continue
        if not (-1e-9 <= x[0] <= box + 1e-9 and -1e-9 <= x[1] <= box + 1e-9):
            continue
        x = np.clip(x, 0.0, box)
        idx = len(node_xy)
        node_xy.append(x)
        node_of_pair[key] = idx
        on_ligament[a].append((float((x - p1) @ d1), idx, partner))
        if not isinstance(other, str):
            p0, d0 = lines[other]
            on_ligament[other].append((float((x - p0) @ d0), idx, a))

    if not node_xy:
        raise ValueError("no nodes built from this network")
    nodes = np.array(node_xy)

    # ---- elements -------------------------------------------------------
    elements: List[Tuple[int, int]] = []
    el_thick: List[float] = []
    off_a: List[float] = []
    off_b: List[float] = []
    el_lig: List[int] = []          # which ligament each element belongs to
    dangling = 0

    for lig, entries in on_ligament.items():
        if len(entries) < 2:
            dangling += 1
            continue
        entries.sort(key=lambda e: e[0])
        p1, d1 = lines[lig]
        tau_self = thick[lig]
        for (s0, n0, pa0), (s1, n1, pa1) in zip(entries[:-1], entries[1:]):
            if n0 == n1:
                continue
            L = float(np.linalg.norm(nodes[n1] - nodes[n0]))
            if L < 1e-10:
                continue
            a_off = b_off = 0.0
            if use_offsets:
                a_off = _offset(lig, pa0, lines, thick, d1)
                b_off = _offset(lig, pa1, lines, thick, d1)
                lim = cap * L
                a_off = min(a_off, lim)
                b_off = min(b_off, lim)
            elements.append((n0, n1))
            el_thick.append(tau_self)
            off_a.append(a_off)
            off_b.append(b_off)
            el_lig.append(lig)

    frame = fs.Frame(
        nodes=nodes,
        elements=elements,
        thickness=np.array(el_thick),
        offset_a=np.array(off_a),
        offset_b=np.array(off_b),
    )

    diag = {
        "element_ligament": np.array(el_lig, dtype=int),
        "ligament_lines": lines,
        "ligament_thickness": thick,
        "n_ligaments": len(lines),
        "n_nodes": len(nodes),
        "n_elements": len(elements),
        "dangling_ligaments": dangling,
        "double_contact_pairs": double,
        "frame_area": frame.solid_area(),
        "network_rho": net.rho,
        "area_ratio": frame.solid_area() / net.rho if net.rho else np.nan,
    }
    if verbose:
        for k, v in diag.items():
            print("   %-22s %s" % (k, v))
    return frame, diag


def _offset(lig: int, partner, lines, thick, d_self) -> float:
    """Rigid joint half-length along `lig` caused by `partner`."""
    if isinstance(partner, str):
        return 0.0                       # the box edge carries no ribbon
    if partner not in lines:
        return 0.0
    _p, d_other = lines[partner]
    sin_phi = abs(d_self[0] * d_other[1] - d_self[1] * d_other[0])
    sin_phi = max(sin_phi, 0.15)         # guard against near-parallel pairs
    return 0.5 * thick[partner] / sin_phi
