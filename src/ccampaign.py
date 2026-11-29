"""
The ordering knob as a continuous design variable.

The main campaign compares three discrete families.  This one sweeps the
correlation c between thickness and arrival order continuously, from +1
(the paper's own schedule) through 0 (decorrelated) to -1 (thin ligaments
first), holding the thickness multiset, the nucleation sites and the
generative rule fixed.

If the density-scaling exponent n moves continuously with c, then a single
generative parameter tunes a network between the bending-dominated and
stretching-dominated limits WITHOUT changing its connectivity -- which is
not what classical Maxwell counting allows.

Streams to results/csweep.jsonl.
"""

import json
import os
import time

import numpy as np

import campaign as cp
import metrics as mt
import network_to_frame as n2f
import nullmodels as nm
import framesolver as fs

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "csweep.jsonl")

T = 400
CS = [1.0, 0.75, 0.5, 0.25, 0.0, -0.5, -1.0]
ALPHAS = [0.5, 0.7]
RHO_TARGETS = [0.08, 0.12, 0.18, 0.25, 0.33, 0.42]
SEEDS = list(range(10))


def build(alpha, tau0, seed, c):
    return nm.build("nullB", T=T, alpha=alpha, tau0=tau0,
                    gen_seed=seed, angle_seed=seed, c=c)


def calibrate(alpha, c, seed=0):
    pts = []
    for t0 in (0.01, 0.06):
        net = build(alpha, t0, seed, c)
        pts.append((t0, max(net.rho, 1e-4)))
    (x1, y1), (x2, y2) = pts
    b = np.log(y2 / y1) / np.log(x2 / x1)
    A = y1 / x1 ** b
    return lambda target: float(np.clip((target / A) ** (1.0 / b), 1e-3, 0.95))


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["c"], r["alpha"], r["rho_target"], r["seed"]))
                except Exception:
                    pass
        print("resuming: %d done" % len(done), flush=True)

    total = len(CS) * len(ALPHAS) * len(RHO_TARGETS) * len(SEEDS)
    t0 = time.time()
    n = 0
    with open(OUT, "a", encoding="utf-8") as fh:
        for c in CS:
            for alpha in ALPHAS:
                inv = calibrate(alpha, c)
                for rt in RHO_TARGETS:
                    tau0 = inv(rt)
                    for seed in SEEDS:
                        n += 1
                        if (c, alpha, rt, seed) in done:
                            continue
                        row = {"c": c, "alpha": alpha, "rho_target": rt,
                               "tau0": tau0, "seed": seed, "T": T}
                        try:
                            net = build(alpha, tau0, seed, c)
                            frame, diag = n2f.build_frame(net)
                            row["rho"] = net.rho
                            row["n_elements"] = diag["n_elements"]
                            row["spearman"] = net.achieved_spearman
                            row.update(mt.energy_partition(frame))
                            row.update(mt.backbone_threshold(frame))
                            row.update(mt.maxwell(frame))
                            C = fs.homogenize(frame)
                            emin, emax, ratio = fs.anisotropy(C)
                            row.update({"Emin_affine": emin, "Emax_affine": emax,
                                        "aniso": ratio})
                            s = nm.summarise(net)
                            for k in ("mean_degree", "tau_vs_length",
                                      "tau_vs_degree", "mean_length"):
                                row[k] = s.get(k)
                        except Exception as exc:
                            row["error"] = "%s: %s" % (type(exc).__name__, exc)
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        if n % 50 == 0:
                            el = time.time() - t0
                            print("  %4d/%d  %.0fs, ~%.0fs left  [c=%.2f a=%.1f rho=%.2f]"
                                  % (n, total, el, el / max(n, 1) * (total - n),
                                     c, alpha, rt), flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
