"""
WS3: brittle fracture of ordered vs decorrelated scale-rich networks.

A  specimen-size study.  Before comparing families we have to know whether a
   notch controls failure at all at this size.  Shaikeea et al. (Nat. Mater.
   2022) and Fulco et al. (arXiv:2508.21187) both warn that an undersized
   specimen measures a structure, not a material.  Measure it, do not assume.
B  family comparison at the largest affordable size
C  alpha sweep, ordered vs Null B

Writes results/ws3.json
"""

import json
import os
import time

import numpy as np

import damage as dm
import framesolver as fs
import network_to_frame as n2f
import nullmodels as nm

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
RHO = 0.20
RUN_KW = dict(max_breaks=420, stop_ratio=0.04)


def match_tau0(fam, T, alpha, target=RHO, lo=0.002, hi=0.40, it=15, seed=0):
    mid = 0.5 * (lo + hi)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        kw = dict(T=T, alpha=alpha, tau0=mid, gen_seed=seed, angle_seed=seed)
        if fam != "ordered":
            kw["c"] = 0.0
        net = nm.build(fam, **kw)
        if abs(net.rho - target) < 0.006:
            break
        lo, hi = (mid, hi) if net.rho < target else (lo, mid)
    return mid


def specimen(fam, T, alpha, tau0, seed):
    kw = dict(T=T, alpha=alpha, tau0=tau0, gen_seed=seed, angle_seed=seed)
    if fam != "ordered":
        kw["c"] = 0.0
    net = nm.build(fam, **kw)
    frame, diag = n2f.build_frame(net)
    return net, frame, diag


def test(frame, a_over_w):
    f = frame if a_over_w <= 0 else dm.apply_notch(frame, a_over_w=a_over_w)
    r = dm.run(f, **RUN_KW)
    s = r.summary()
    return r, (s if s else {})


res = {"rho_target": RHO}
t_start = time.time()

# ------------------------------------------------------------------ A
print("[A] specimen-size study: does the notch control failure?", flush=True)
size_rows = []
for T in (400, 800, 1200):
    tau0 = match_tau0("ordered", T, 0.5)
    for seed in (0, 1):
        net, frame, diag = specimen("ordered", T, 0.5, tau0, seed)
        base = None
        for aw in (0.0, 0.3, 0.5):
            r, s = test(frame, aw)
            if not s:
                continue
            if aw == 0.0:
                base = s["F_max"]
            size_rows.append({
                "T": T, "seed": seed, "a_over_w": aw, "rho": net.rho,
                "n_elements": diag["n_elements"], "F_max": s["F_max"],
                "retention": s["F_max"] / base if base else np.nan,
                "n_break_at_peak": s["n_break_at_peak"],
                "work_total": s["work_total"],
                "mean_ligament_len": float(np.nanmean(net.length)),
            })
            print("    T=%4d seed %d  a/W=%.1f  F=%.4g  retention=%.3f  n@peak=%d"
                  % (T, seed, aw, s["F_max"],
                     size_rows[-1]["retention"], s["n_break_at_peak"]), flush=True)
res["size_study"] = size_rows

# ------------------------------------------------------------------ B
T_B, AW_B = 1200, 0.5
print("[B] family comparison, T=%d, a/W=%.1f" % (T_B, AW_B), flush=True)
famrows = {}
curves = {}
for fam in ("ordered", "nullA", "nullB"):
    tau0 = match_tau0(fam, T_B, 0.5)
    print("    tau0[%s] = %.4f" % (fam, tau0), flush=True)
    rows = []
    for seed in (0, 1, 2):
        net, frame, diag = specimen(fam, T_B, 0.5, tau0, seed)
        rp, sp = test(frame, 0.0)
        rn, sn = test(frame, AW_B)
        if not sp or not sn:
            print("    %-8s seed %d DEGENERATE" % (fam, seed), flush=True)
            continue
        row = {"seed": seed, "rho": net.rho, "tau0": tau0,
               "n_elements": diag["n_elements"]}
        row.update({"plain_" + k: v for k, v in sp.items()})
        row.update({"notched_" + k: v for k, v in sn.items()})
        row["retention"] = sn["F_max"] / sp["F_max"]
        row["work_retention"] = (sn["work_total"] / sp["work_total"]
                                 if sp["work_total"] else np.nan)
        rows.append(row)
        if seed == 0:
            d, f = rn.envelope()
            curves[fam] = {
                "delta": d.tolist(), "force": f.tolist(),
                "break_xy": rn.broken_xy.tolist(),
                "n_at_peak": sn["n_break_at_peak"],
            }
        print("    %-8s seed %d  rho=%.3f F_plain=%.4g F_notch=%.4g ret=%.3f "
              "duct=%.2f n@peak=%d spread=%.3f"
              % (fam, seed, net.rho, sp["F_max"], sn["F_max"], row["retention"],
                 sn["ductility"], sn["n_break_at_peak"],
                 sn["damage_spread_y"]), flush=True)
    famrows[fam] = rows
    if rows:
        g = lambda k: float(np.nanmean([r.get(k, np.nan) for r in rows]))
        s_ = lambda k: float(np.nanstd([r.get(k, np.nan) for r in rows]))
        print("    --> %-8s retention %.3f+-%.3f  notched work %.4g  "
              "post-peak %.4g  n@peak %.0f  spread %.3f"
              % (fam, g("retention"), s_("retention"), g("notched_work_total"),
                 g("notched_work_post_peak"), g("notched_n_break_at_peak"),
                 g("notched_damage_spread_y")), flush=True)
res["families"] = famrows
res["curves"] = curves
res["T_families"] = T_B
res["a_over_w"] = AW_B

# ------------------------------------------------------------------ C
T_C = 800
print("[C] alpha sweep at T=%d, a/W=%.1f" % (T_C, AW_B), flush=True)
sweep = []
for alpha in (0.3, 0.5, 0.7):
    row = {"alpha": alpha}
    for fam in ("ordered", "nullB"):
        tau0 = match_tau0(fam, T_C, alpha)
        acc = {k: [] for k in ("ret", "work", "post", "spread", "npeak", "rho")}
        for seed in (0, 1):
            net, frame, diag = specimen(fam, T_C, alpha, tau0, seed)
            rp, sp = test(frame, 0.0)
            rn, sn = test(frame, AW_B)
            if not sp or not sn:
                continue
            acc["rho"].append(net.rho)
            acc["ret"].append(sn["F_max"] / sp["F_max"])
            acc["work"].append(sn["work_total"])
            acc["post"].append(sn["work_post_peak"])
            acc["spread"].append(sn["damage_spread_y"])
            acc["npeak"].append(sn["n_break_at_peak"])
        for k, v in acc.items():
            row["%s_%s" % (fam, k)] = float(np.nanmean(v)) if v else np.nan
            row["%s_%s_sd" % (fam, k)] = float(np.nanstd(v)) if v else np.nan
        row["%s_tau0" % fam] = tau0
    sweep.append(row)
    print("    a=%.1f  ordered ret=%.3f npeak=%.0f spread=%.3f | "
          "nullB ret=%.3f npeak=%.0f spread=%.3f"
          % (alpha, row["ordered_ret"], row["ordered_npeak"], row["ordered_spread"],
             row["nullB_ret"], row["nullB_npeak"], row["nullB_spread"]), flush=True)
res["alpha_sweep"] = sweep

res["wall_seconds"] = time.time() - t_start
with open(os.path.join(RES, "ws3.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2)
print("\nwrote results/ws3.json  (%.0f s)" % res["wall_seconds"], flush=True)
