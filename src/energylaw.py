"""
Does the paper's per-ligament energy law survive decorrelation?

Both et al. report a universal collapse

    U_i  ~  k_i^(3/2) * tau_i^(1/2) * f(theta_i)

and read it as evidence that every scale contributes to the total energy.
But in their generator k, tau and ell are all slaved to one clock, so the
law is fitted on variables that are rank-correlated at rho_s ~ 0.5-0.6.
Vazquez (arXiv:2611.16513) notes analytically that such a law "cannot
distinguish degree from length or age".  Nobody has tested it on a network
where the correlation is gone.

Here we fit

    log U_i = c + a log k_i + b log tau_i + d log ell_i

by least squares on each family.  If the exponents move once tau, k and ell
are decorrelated, the reported law describes the schedule rather than the
mechanics.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

import framesolver as fs
import metrics as mt
import network_to_frame as n2f
import nullmodels as nm


def ligament_energies(frame: fs.Frame, diag: dict, axis: str = "y",
                      box: float = 1.0) -> Dict[str, np.ndarray]:
    """
    Strain energy of each ligament under a free-sided tensile test, together
    with that ligament's degree, thickness, length and orientation.
    """
    c = 1 if axis == "y" else 0
    coord = frame.nodes[:, c]
    lo = np.flatnonzero(np.abs(coord) < 1e-9)
    hi = np.flatnonzero(np.abs(coord - box) < 1e-9)
    fixed, vals = [], []
    for n in lo:
        fixed += [3 * n, 3 * n + 1]; vals += [0.0, 0.0]
    for n in hi:
        fixed += [3 * n, 3 * n + 1]
        vals += ([0.0, 1.0] if c == 1 else [1.0, 0.0])
    u, _r, _ = fs.solve(frame, np.array(fixed, int), np.array(vals, float))
    Ua, Ub = mt.element_energies(frame, u)
    U_el = Ua + Ub

    el_lig = diag["element_ligament"]
    lines = diag["ligament_lines"]
    thick = diag["ligament_thickness"]

    ligs = sorted(set(el_lig.tolist()))
    U = np.zeros(len(ligs))
    for idx, lg in enumerate(ligs):
        U[idx] = U_el[el_lig == lg].sum()

    # degree in the dual graph: how many distinct ligaments this one touches
    from collections import defaultdict
    node_ligs = defaultdict(set)
    for m, (n1, n2) in enumerate(frame.elements):
        node_ligs[n1].add(el_lig[m])
        node_ligs[n2].add(el_lig[m])
    nbrs = defaultdict(set)
    for nd, s in node_ligs.items():
        for a in s:
            for b in s:
                if a != b:
                    nbrs[a].add(b)

    lengths = frame.lengths()
    k = np.array([len(nbrs.get(lg, ())) for lg in ligs], dtype=float)
    tau = np.array([thick.get(lg, np.nan) for lg in ligs], dtype=float)
    ell = np.array([lengths[el_lig == lg].sum() for lg in ligs], dtype=float)
    theta = np.array([abs(np.arctan2(lines[lg][1][1], lines[lg][1][0]))
                      if lg in lines else np.nan for lg in ligs])
    return {"U": U, "k": k, "tau": tau, "ell": ell, "theta": theta,
            "lig": np.array(ligs)}


def fit_exponents(data: Dict[str, np.ndarray]) -> Dict[str, float]:
    """log U = c + a log k + b log tau + d log ell, by least squares."""
    ok = (data["U"] > 0) & (data["k"] > 0) & (data["tau"] > 0) & (data["ell"] > 0)
    ok &= np.isfinite(data["U"]) & np.isfinite(data["tau"]) & np.isfinite(data["ell"])
    if ok.sum() < 30:
        return {}
    X = np.column_stack([
        np.ones(ok.sum()),
        np.log(data["k"][ok]),
        np.log(data["tau"][ok]),
        np.log(data["ell"][ok]),
    ])
    y = np.log(data["U"][ok])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    # the paper's own form, degree and thickness only
    X2 = X[:, [0, 1, 2]]
    coef2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    pred2 = X2 @ coef2
    r2_paper = 1.0 - float(((y - pred2) ** 2).sum()) / ss_tot
    return {
        "a_k": float(coef[1]), "b_tau": float(coef[2]), "d_ell": float(coef[3]),
        "r2_full": 1.0 - ss_res / ss_tot,
        "a_k_paperform": float(coef2[1]), "b_tau_paperform": float(coef2[2]),
        "r2_paperform": r2_paper,
        "n": int(ok.sum()),
    }


def run_family(fam: str, alpha: float, tau0: float, seeds=(0, 1, 2, 3, 4),
               T: int = 400, c: Optional[float] = None) -> Dict[str, object]:
    rows = []
    for seed in seeds:
        kw = dict(T=T, alpha=alpha, tau0=tau0, gen_seed=seed, angle_seed=seed)
        if fam != "ordered":
            kw["c"] = 0.0 if c is None else c
        net = nm.build("ordered" if fam == "ordered" else
                       ("nullA" if fam == "nullA" else "nullB"), **kw)
        frame, diag = n2f.build_frame(net)
        d = ligament_energies(frame, diag)
        f = fit_exponents(d)
        if f:
            f["rho"] = net.rho
            f["seed"] = seed
            rows.append(f)
    if not rows:
        return {"family": fam, "alpha": alpha, "rows": []}
    agg = {"family": fam, "alpha": alpha, "rows": rows}
    for k in ("a_k", "b_tau", "d_ell", "r2_full", "a_k_paperform",
              "b_tau_paperform", "r2_paperform", "rho"):
        agg[k] = float(np.mean([r[k] for r in rows]))
        agg[k + "_sd"] = float(np.std([r[k] for r in rows]))
    return agg
