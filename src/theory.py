"""
A parameter-free relation between the density exponent and the energy split.

If a network carries load through stretching and bending compliances acting in
series, the two contribute additively to the compliance:

    1/E = A/rho + B/rho^3          (stretching ~ rho, bending ~ rho^3)

so

    E = rho^3 / (A rho^2 + B)

and the local density exponent is

    n = d log E / d log rho = 3 - 2 * A rho^2 / (A rho^2 + B).

The fraction of strain energy stored in stretching, for compliances in series,
is exactly that same ratio:

    s = (A/rho) / (A/rho + B/rho^3) = A rho^2 / (A rho^2 + B).

Therefore

    n = 3 - 2 s

with NO free parameters, interpolating between the Gibson-Ashby bending limit
n = 3 at s = 0 and the stretching limit n = 1 at s = 1.

This module measures the LOCAL exponent in narrow density windows and pairs it
with the mean stretching fraction in the same window, so the relation is
tested where it is derived rather than after averaging over a wide sweep.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

import framesolver as fs
import metrics as mt

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")


def local_exponents(rows: List[dict], key_group=("family", "alpha"),
                    window: int = 60, step: int = 30,
                    yk: str = "E_tensile") -> List[dict]:
    """
    Sliding-window fit of n against rho, paired with mean s in that window.
    """
    out = []
    groups = {}
    for r in rows:
        if not all(np.isfinite(r.get(k, np.nan)) if isinstance(r.get(k), float)
                   else True for k in (yk, "rho", "stretch_frac")):
            continue
        g = tuple(r.get(k) for k in key_group)
        groups.setdefault(g, []).append(r)

    for g, sub in groups.items():
        sub = [r for r in sub
               if np.isfinite(r.get(yk, np.nan)) and r.get(yk, 0) > 0
               and np.isfinite(r.get("rho", np.nan)) and r["rho"] > 0
               and np.isfinite(r.get("stretch_frac", np.nan))]
        if len(sub) < window:
            continue
        sub.sort(key=lambda r: r["rho"])
        for i in range(0, len(sub) - window + 1, step):
            w = sub[i:i + window]
            x = np.log([r["rho"] for r in w])
            y = np.log([r[yk] for r in w])
            if x.max() - x.min() < 0.25:
                continue
            A = np.column_stack([np.ones(len(w)), x])
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = y - A @ c
            s2 = (resid ** 2).sum() / max(len(w) - 2, 1)
            sxx = ((x - x.mean()) ** 2).sum()
            out.append({
                "group": "|".join(str(v) for v in g),
                "n": float(c[1]),
                "n_se": float(np.sqrt(s2 / sxx)),
                "s": float(np.mean([r["stretch_frac"] for r in w])),
                "s_sd": float(np.std([r["stretch_frac"] for r in w])),
                "rho_mid": float(np.exp(np.mean(x))),
                "N": len(w),
            })
    return out


def reference_lattices(densities=(0.02, 0.035, 0.05, 0.07, 0.10, 0.14, 0.19)) -> List[dict]:
    """
    The two canonical anchors measured with the identical protocol: a square
    lattice (stretching) and a hexagonal honeycomb (bending).  These extend
    the tested range of s to both endpoints.
    """
    out = []
    for name, maker, conv in (
            ("square", lambda tl: fs.square_lattice(14, tl), lambda rho: rho / 2.0),
            ("honeycomb", lambda tl: fs.clip_frame(fs.hex_honeycomb(12, 12, tl)),
             lambda rho: rho / 1.1547)):
        rows = []
        for rho_t in densities:
            tl = conv(rho_t)
            try:
                fr = maker(tl)
                ep = mt.energy_partition(fr)
                rows.append({"rho": fr.solid_area(), "E_tensile": ep["E_tensile"],
                             "stretch_frac": ep["stretch_frac"],
                             "family": name, "alpha": 0.0})
            except Exception:
                continue
        out.extend(rows)
    return out


def test_prediction(points: List[dict]) -> Dict[str, float]:
    """Compare measured n with the parameter-free prediction n = 3 - 2 s."""
    s = np.array([p["s"] for p in points])
    n = np.array([p["n"] for p in points])
    ok = np.isfinite(s) & np.isfinite(n)
    s, n = s[ok], n[ok]
    pred = 3.0 - 2.0 * s
    resid = n - pred
    ss_tot = ((n - n.mean()) ** 2).sum()
    return {
        "N": int(ok.sum()),
        "rmse": float(np.sqrt((resid ** 2).mean())),
        "mean_bias": float(resid.mean()),
        "r_pearson": float(np.corrcoef(s, n)[0, 1]),
        "r2_vs_prediction": float(1 - (resid ** 2).sum() / ss_tot),
        "s_range": [float(s.min()), float(s.max())],
        "n_range": [float(n.min()), float(n.max())],
    }
