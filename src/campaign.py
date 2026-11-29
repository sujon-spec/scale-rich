"""
Production campaign.

For every (family, alpha, target density, seed) build the network, convert it
to a frame, and measure everything at once:

  rho            true relative density
  E_tensile      modulus from a free-sided tensile test, averaged over x, y
  stretch_frac   fraction of strain energy in stretching rather than bending
  Emin, Emax     directional moduli from affine homogenisation (for the
                 anisotropy ratio, where the affine bias largely cancels)
  phi_c          mass fraction kept, thickest first, before the retained
                 subnetwork spans the sample
  Z              node connectivity of the frame
  k_mean         ligament-level degree in the dual graph
  tau-ell, tau-k rank correlations: the confound, measured per specimen

Results stream to results/campaign.jsonl so a partial run is still usable.

Run:  python campaign.py
"""

import json
import os
import sys
import time

import numpy as np

import framesolver as fs
import metrics as mt
import network_to_frame as n2f
import nullmodels as nm

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)
OUT = os.path.join(RES, "campaign.jsonl")

T = 400
FAMILIES = [("ordered", 1.0), ("nullA", 0.0), ("nullB", 0.0), ("reversed", -1.0)]
ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
RHO_TARGETS = [0.06, 0.10, 0.15, 0.22, 0.30, 0.38, 0.46]
SEEDS = list(range(20))


def build(fam, alpha, tau0, seed):
    family = "ordered" if fam == "ordered" else "nullB" if fam != "nullA" else "nullA"
    c = dict(FAMILIES)[fam]
    kw = dict(T=T, alpha=alpha, tau0=tau0, gen_seed=seed, angle_seed=seed)
    if family != "ordered":
        kw["c"] = c
    return nm.build(family, **kw)


def calibrate(fam, alpha, seed=0):
    """rho ~ A * tau0^b from two probes, then invert for each target."""
    pts = []
    for t0 in (0.01, 0.05):
        net = build(fam, alpha, t0, seed)
        pts.append((t0, max(net.rho, 1e-4)))
    (x1, y1), (x2, y2) = pts
    b = np.log(y2 / y1) / np.log(x2 / x1)
    A = y1 / x1 ** b
    return lambda target: float(np.clip((target / A) ** (1.0 / b), 1e-3, 0.9))


def measure(net):
    frame, diag = n2f.build_frame(net)
    row = {"rho": net.rho, "n_elements": diag["n_elements"],
           "n_nodes": diag["n_nodes"], "area_ratio": diag["area_ratio"],
           "n_ligaments": net.n_ligaments, "yield": net.yield_fraction}
    row.update(mt.energy_partition(frame))
    row.update(mt.backbone_threshold(frame))
    row.update(mt.maxwell(frame))
    try:
        C = fs.homogenize(frame)
        Emin, Emax, ratio = fs.anisotropy(C)
    except Exception:
        Emin = Emax = ratio = np.nan
    row.update({"Emin_affine": Emin, "Emax_affine": Emax, "aniso": ratio})
    s = nm.summarise(net)
    for k in ("mean_degree", "mean_length", "tau_vs_length", "tau_vs_degree",
              "assortativity", "spearman_tau_age"):
        row[k] = s.get(k)
    return row


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["family"], r["alpha"], r["rho_target"], r["seed"]))
                except Exception:
                    pass
        print("resuming: %d rows already done" % len(done), flush=True)

    total = len(FAMILIES) * len(ALPHAS) * len(RHO_TARGETS) * len(SEEDS)
    t0 = time.time()
    n = 0
    with open(OUT, "a", encoding="utf-8") as fh:
        for fam, _c in FAMILIES:
            for alpha in ALPHAS:
                inv = calibrate(fam, alpha)
                for rt in RHO_TARGETS:
                    tau0 = inv(rt)
                    for seed in SEEDS:
                        n += 1
                        key = (fam, alpha, rt, seed)
                        if key in done:
                            continue
                        try:
                            net = build(fam, alpha, tau0, seed)
                            row = measure(net)
                        except Exception as exc:
                            row = {"error": "%s: %s" % (type(exc).__name__, exc)}
                        row.update({"family": fam, "alpha": alpha,
                                    "rho_target": rt, "tau0": tau0,
                                    "seed": seed, "T": T})
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        if n % 25 == 0:
                            el = time.time() - t0
                            print("  %4d/%d  %.0fs elapsed, ~%.0fs left   "
                                  "[%s a=%.1f rho=%.2f]"
                                  % (n, total, el, el / max(n, 1) * (total - n),
                                     fam, alpha, rt), flush=True)
    print("done in %.0f s -> %s" % (time.time() - t0, OUT), flush=True)


if __name__ == "__main__":
    main()
