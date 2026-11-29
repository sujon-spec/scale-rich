"""
Null-model prototype experiment.

Produces results/nullb_prototype.json with:
  1. matched-density comparison of ordered / nullA / nullB
  2. distribution drift (KS) in degree and length between families
  3. yield vs permutation band for nullB
  4. a sweep of the correlation knob c from +1 (ordered) to -1 (reversed)

Run:  python experiment.py
"""

import json
import os
import time

import numpy as np

import nullmodels as nm

T = 400
ALPHA = 0.5
TARGET_RHO = 0.20
SEEDS = [0, 1, 2]
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)


def ks(a, b):
    """Two-sample Kolmogorov-Smirnov statistic, no scipy needed."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.abs(fa - fb).max())


results = {"T": T, "alpha": ALPHA, "target_rho": TARGET_RHO, "seeds": SEEDS}
t_start = time.time()

# ---------------------------------------------------------------- 1 + 2
print("[1] matched-density comparison at rho =", TARGET_RHO, flush=True)
matched = {f: [] for f in ("ordered", "nullA", "nullB")}
tau0_used = {f: [] for f in matched}
nets_for_ks = {f: [] for f in matched}

for seed in SEEDS:
    for fam in ("ordered", "nullA", "nullB"):
        tau0, net = nm.match_density(
            fam, TARGET_RHO, T=T, alpha=ALPHA,
            gen_seed=seed, angle_seed=seed, c=0.0,
        )
        s = nm.summarise(net)
        s["tau0"] = tau0
        s["seed"] = seed
        matched[fam].append(s)
        tau0_used[fam].append(tau0)
        nets_for_ks[fam].append(net)
        print("    seed %d  %-8s tau0=%.4f rho=%.4f n=%d yield=%.2f"
              % (seed, fam, tau0, net.rho, net.n_ligaments, net.yield_fraction),
              flush=True)

results["matched"] = matched

print("[2] distribution drift vs ordered", flush=True)
drift = {}
for fam in ("nullA", "nullB"):
    kd, kl = [], []
    for i in range(len(SEEDS)):
        o = nets_for_ks["ordered"][i]
        x = nets_for_ks[fam][i]
        kd.append(ks(o.degree, x.degree))
        kl.append(ks(o.length, x.length))
    drift[fam] = {
        "ks_degree_mean": float(np.mean(kd)),
        "ks_degree_sd": float(np.std(kd)),
        "ks_length_mean": float(np.mean(kl)),
        "ks_length_sd": float(np.std(kl)),
    }
    print("    %-6s KS(degree)=%.3f  KS(length)=%.3f"
          % (fam, np.mean(kd), np.mean(kl)), flush=True)
results["drift"] = drift

# ---------------------------------------------------------------- 3
print("[3] nullB yield vs permutation band", flush=True)
bands = [None, 200, 100, 50, 20, 10]
yield_study = []
for band in bands:
    ys, sps, rhos = [], [], []
    for seed in SEEDS:
        ref = nm.build("ordered", T=T, alpha=ALPHA, tau0=0.03,
                       gen_seed=seed, angle_seed=seed)
        net = nm.build("nullB", T=T, alpha=ALPHA, tau0=0.03,
                       gen_seed=seed, angle_seed=seed, c=0.0,
                       band=band, reference=ref)
        ys.append(net.yield_fraction)
        sps.append(net.achieved_spearman)
        rhos.append(net.rho)
    row = {
        "band": band,
        "yield_mean": float(np.mean(ys)),
        "spearman_mean": float(np.mean(sps)),
        "rho_mean": float(np.mean(rhos)),
    }
    yield_study.append(row)
    print("    band=%-5s yield=%.3f  spearman=%+.3f  rho=%.4f"
          % (str(band), row["yield_mean"], row["spearman_mean"], row["rho_mean"]),
          flush=True)
results["yield_vs_band"] = yield_study

# ---------------------------------------------------------------- 4
print("[4] correlation sweep c = +1 .. -1 (nullB, fixed tau0)", flush=True)
cs = [1.0, 0.9, 0.7, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0]
sweep = []
for c in cs:
    acc = {k: [] for k in
           ("spearman", "rho", "yield", "tau_len", "tau_deg", "assort", "mean_k")}
    for seed in SEEDS:
        ref = nm.build("ordered", T=T, alpha=ALPHA, tau0=0.03,
                       gen_seed=seed, angle_seed=seed)
        net = nm.build("nullB", T=T, alpha=ALPHA, tau0=0.03,
                       gen_seed=seed, angle_seed=seed, c=c, reference=ref)
        s = nm.summarise(net)
        acc["spearman"].append(net.achieved_spearman)
        acc["rho"].append(net.rho)
        acc["yield"].append(net.yield_fraction)
        acc["tau_len"].append(s["tau_vs_length"])
        acc["tau_deg"].append(s["tau_vs_degree"])
        acc["assort"].append(s["assortativity"])
        acc["mean_k"].append(s["mean_degree"])
    row = {"c_nominal": c}
    for k, v in acc.items():
        row[k + "_mean"] = float(np.nanmean(v))
        row[k + "_sd"] = float(np.nanstd(v))
    sweep.append(row)
    print("    c=%+.2f  sp=%+.3f rho=%.4f yield=%.2f  sp(t,l)=%+.3f sp(t,k)=%+.3f <k>=%.2f"
          % (c, row["spearman_mean"], row["rho_mean"], row["yield_mean"],
             row["tau_len_mean"], row["tau_deg_mean"], row["mean_k_mean"]),
          flush=True)
results["c_sweep"] = sweep

results["wall_seconds"] = time.time() - t_start
path = os.path.join(OUT, "nullb_prototype.json")
with open(path, "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)
print("\nwrote %s  (%.0f s)" % (path, results["wall_seconds"]), flush=True)
