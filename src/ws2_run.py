"""
WS2 production run.

A  convergence of the homogenised response with the number of ligaments T
   (the paper fixes T = 500 on the strength of such a study)
B  ordered vs Null A vs Null B at matched relative density
C  alpha sweep, ordered vs Null B, matched density
   -- C is also the validation that matters most: the paper reports
      anisotropy RISING with alpha.  If our independent solver does not
      reproduce that trend, something is wrong with us, not with them.

Writes results/ws2.json
"""

import json
import os
import time

import numpy as np

import framesolver as fs
import network_to_frame as n2f
import nullmodels as nm

T_MAIN = 400
RHO = 0.20
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def measure(net):
    fr, dg = n2f.build_frame(net)
    C = fs.homogenize(fr)
    Emin, Emax, ratio = fs.anisotropy(C)
    return {
        "rho": net.rho,
        "n_elements": dg["n_elements"],
        "area_ratio": dg["area_ratio"],
        "Emin": Emin,
        "Emax": Emax,
        "aniso": ratio,
        "Emin_sp": Emin / net.rho,
        "Emax_sp": Emax / net.rho,
    }


def tune_tau0(family, alpha, target, T=T_MAIN, seed=0, lo=0.002, hi=0.35,
              tol=0.008, iters=18, reference=None):
    best = None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        kw = dict(T=T, alpha=alpha, tau0=mid, gen_seed=seed, angle_seed=seed)
        if family != "ordered":
            kw["c"] = 0.0
        if family == "nullB" and reference is not None:
            kw["reference"] = reference
        net = nm.build(family, **kw)
        best = mid
        if abs(net.rho - target) < tol:
            break
        if net.rho < target:
            lo = mid
        else:
            hi = mid
    return best


res = {"T": T_MAIN, "rho_target": RHO}
t0 = time.time()

# ------------------------------------------------------------------ A
print("[A] convergence with number of ligaments", flush=True)
conv = []
for T in (100, 200, 400, 700, 1000):
    tau0 = tune_tau0("ordered", 0.5, RHO, T=T, seed=0)
    rows = []
    for seed in (0, 1, 2):
        net = nm.build("ordered", T=T, alpha=0.5, tau0=tau0,
                       gen_seed=seed, angle_seed=seed)
        rows.append(measure(net))
    row = {"T": T, "tau0": tau0}
    for k in ("rho", "Emin", "Emax", "aniso"):
        row[k] = float(np.mean([r[k] for r in rows]))
        row[k + "_sd"] = float(np.std([r[k] for r in rows]))
    conv.append(row)
    print("    T=%4d tau0=%.4f rho=%.3f  Emin=%.4g Emax=%.4g  aniso=%.3f +- %.3f"
          % (T, tau0, row["rho"], row["Emin"], row["Emax"],
             row["aniso"], row["aniso_sd"]), flush=True)
res["convergence"] = conv

# ------------------------------------------------------------------ B
print("[B] ordered vs Null A vs Null B at matched density", flush=True)
seeds = (0, 1, 2, 3, 4)
tau0s = {}
for fam in ("ordered", "nullA", "nullB"):
    tau0s[fam] = tune_tau0(fam, 0.5, RHO, seed=0)
    print("    tau0[%s] = %.4f" % (fam, tau0s[fam]), flush=True)

families = {}
for fam in ("ordered", "nullA", "nullB"):
    rows = []
    for seed in seeds:
        kw = dict(T=T_MAIN, alpha=0.5, tau0=tau0s[fam],
                  gen_seed=seed, angle_seed=seed)
        if fam != "ordered":
            kw["c"] = 0.0
        net = nm.build(fam, **kw)
        m = measure(net)
        m["seed"] = seed
        rows.append(m)
    families[fam] = rows
    g = lambda k: (float(np.mean([r[k] for r in rows])),
                   float(np.std([r[k] for r in rows])))
    print("    %-8s rho=%.3f  Emin/rho=%.4g  Emax/rho=%.4g  aniso=%.3f +- %.3f"
          % (fam, g("rho")[0], g("Emin_sp")[0], g("Emax_sp")[0],
             g("aniso")[0], g("aniso")[1]), flush=True)
res["families"] = families
res["tau0_matched"] = tau0s

# ------------------------------------------------------------------ C
print("[C] alpha sweep, ordered vs Null B, matched density", flush=True)
sweep = []
for alpha in (0.0, 0.3, 0.5, 0.7, 0.9):
    row = {"alpha": alpha}
    for fam in ("ordered", "nullB"):
        tau0 = tune_tau0(fam, alpha, RHO, seed=0)
        rows = []
        for seed in (0, 1, 2):
            kw = dict(T=T_MAIN, alpha=alpha, tau0=tau0,
                      gen_seed=seed, angle_seed=seed)
            if fam != "ordered":
                kw["c"] = 0.0
            net = nm.build(fam, **kw)
            rows.append(measure(net))
        for k in ("rho", "Emin_sp", "Emax_sp", "aniso"):
            row["%s_%s" % (fam, k)] = float(np.mean([r[k] for r in rows]))
            row["%s_%s_sd" % (fam, k)] = float(np.std([r[k] for r in rows]))
        row["%s_tau0" % fam] = tau0
    sweep.append(row)
    print("    a=%.1f  ordered: rho=%.3f aniso=%.3f Emax/rho=%.4g |"
          "  nullB: rho=%.3f aniso=%.3f Emax/rho=%.4g"
          % (alpha, row["ordered_rho"], row["ordered_aniso"], row["ordered_Emax_sp"],
             row["nullB_rho"], row["nullB_aniso"], row["nullB_Emax_sp"]), flush=True)
res["alpha_sweep"] = sweep

res["wall_seconds"] = time.time() - t0
with open(os.path.join(OUT, "ws2.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2)
print("\nwrote results/ws2.json  (%.0f s)" % res["wall_seconds"], flush=True)
