"""
The one 3D comparison the geometry actually supports.

At low density the two families differ too much in contact degree, and voxel
resolution truncates them differently, so no conclusion is possible. At
rho ~ 0.36 with the Null B replay, contact degree matches to 2-3% -- close to
the 1.7% achieved in two dimensions -- and the thin-plate fraction is as low as
it gets. That is the one place a matched-density stiffness comparison can be
made, so we make it there and nowhere else.

Writes results/test3d.jsonl
"""

import json
import os
import time

import numpy as np

import gen3d as g3
import voxelfe as vf

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "test3d.jsonl")

T = 150
ALPHA = 0.5
TARGET = 0.36
# 13 seeds: with a per-seed scatter near 0.032, that is the number needed
# to tell a real 8% difference at 96 cubed from noise around zero
SEEDS = list(range(13))
GRIDS = [48, 64, 96]   # 96 added to bound the voxel-truncation objection


def match(builder, target, lo=0.01, hi=0.35, it=14):
    mid = 0.5 * (lo + hi)
    net = None
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        net = builder(mid)
        if abs(net.rho - target) < 0.006:
            break
        lo, hi = (mid, hi) if net.rho < target else (lo, mid)
    return mid, net


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                    done.add((d["family"], d["seed"], d["N"]))
                except Exception:
                    pass
    t_start = time.time()
    with open(OUT, "a", encoding="utf-8") as fh:
        for seed in SEEDS:
            t0o, ordered = match(
                lambda t: g3.build("ordered", T=T, alpha=ALPHA, tau0=t, seed=seed),
                TARGET)
            cfg = (ordered.centre, ordered.normal)
            t0b, nullb = match(
                lambda t: g3.build("nullB", T=T, alpha=ALPHA, tau0=t, seed=seed,
                                   c=0.0, config=cfg),
                TARGET)
            for name, net, tau0 in (("ordered", ordered, t0o),
                                    ("nullB", nullb, t0b)):
                deg = g3.contact_degree(net, 64)
                for N in GRIDS:
                    if (name, seed, N) in done:
                        continue
                    if N == 64 and seed > 2:
                        continue                 # 64 is the midpoint only
                    row = {"family": name, "seed": seed, "N": N, "T": T,
                           "alpha": ALPHA, "tau0": tau0, "rho_true": net.rho,
                           "n_plates": net.n_plates}
                    row.update(deg)
                    row.update({("res_" + k): v
                                for k, v in g3.resolved_fraction(net, N).items()})
                    try:
                        occ = g3.voxelize(net, N)
                        model = vf.VoxelModel(occ)
                        ts = time.time()
                        r = vf.tensile_test(model)
                        r["solve_s"] = time.time() - ts
                        row.update(r)
                        row["E_over_rho"] = r["E"] / net.rho
                    except Exception as exc:
                        row["error"] = "%s: %s" % (type(exc).__name__, exc)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print("  %-8s seed %d N=%d  rho=%.4f Z3=%.2f  E=%.5f "
                          "E/rho=%.4f  thin %.0f%%  (%.0fs)"
                          % (name, seed, N, net.rho, deg.get("Z3", np.nan),
                             row.get("E", np.nan), row.get("E_over_rho", np.nan),
                             100 * row.get("res_mass_frac_below_1_voxel", np.nan),
                             row.get("solve_s", 0)), flush=True)
    print("done in %.0f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
