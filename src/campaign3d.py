"""
Does the 2D result survive in three dimensions?

Same question, same controls: hold the thickness multiset fixed and permute
which plate receives which thickness, then measure the density-scaling
exponent of the modulus.

Two caveats are handled explicitly rather than hidden.
  * Voxel resolution truncates the thickness distribution.  We record what
    fraction of the solid mass sits in plates thinner than one voxel, and we
    repeat a subset at a finer grid to check that the ORDERED/SHUFFLED ratio
    is stable even where the absolute modulus is not.
  * The 3D generator is our own (the published code is 2D only), so the
    geometry is validated separately in verify_gen3d.

Writes results/campaign3d.jsonl
"""

import json
import os
import time

import numpy as np

import gen3d as g3
import voxelfe as vf

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "campaign3d.jsonl")

T = 150
ALPHAS = [0.5]
# Low densities cannot be resolved: at rho = 0.10 roughly 74% of the
# solid mass sits in plates thinner than one voxel. Restrict to the
# range where the rasterised geometry is faithful.
RHO_TARGETS = [0.20, 0.26, 0.33, 0.40]
SEEDS = [0, 1, 2, 3]
FAMILIES = ["ordered", "shuffled"]
N_GRID = 48
CG_TOL = 3e-7


def calibrate(family, alpha, seed=0):
    pts = []
    for t0 in (0.02, 0.08):
        net = g3.build(family, T=T, alpha=alpha, tau0=t0, seed=seed, c=0.0)
        pts.append((t0, max(net.rho, 1e-4)))
    (x1, y1), (x2, y2) = pts
    b = np.log(y2 / y1) / np.log(x2 / x1)
    A = y1 / x1 ** b
    return lambda target: float(np.clip((target / A) ** (1.0 / b), 2e-3, 0.5))


def run_one(family, alpha, tau0, seed, N=N_GRID):
    net = g3.build(family, T=T, alpha=alpha, tau0=tau0, seed=seed, c=0.0)
    occ = g3.voxelize(net, N)
    rf = g3.resolved_fraction(net, N)
    model = vf.VoxelModel(occ)
    t0 = time.time()
    r = vf.tensile_test(model)
    r["solve_s"] = time.time() - t0
    r["rho_true"] = net.rho
    r["rho_voxel"] = float(occ.mean())
    r["n_plates"] = net.n_plates
    r["N"] = N
    r.update({("res_" + k): v for k, v in rf.items()})
    try:
        r.update(g3.contact_degree(net, min(N, 64)))
    except Exception:
        pass
    return r


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                    done.add((d["family"], d["alpha"], d["rho_target"],
                              d["seed"], d.get("N", N_GRID)))
                except Exception:
                    pass
        print("resuming: %d done" % len(done), flush=True)

    t_start = time.time()
    with open(OUT, "a", encoding="utf-8") as fh:
        for alpha in ALPHAS:
            cal = {f: calibrate(f, alpha) for f in FAMILIES}
            for rt in RHO_TARGETS:
                for family in FAMILIES:
                    tau0 = cal[family](rt)
                    for seed in SEEDS:
                        key = (family, alpha, rt, seed, N_GRID)
                        if key in done:
                            continue
                        row = {"family": family, "alpha": alpha,
                               "rho_target": rt, "tau0": tau0, "seed": seed,
                               "T": T}
                        try:
                            row.update(run_one(family, alpha, tau0, seed))
                        except Exception as exc:
                            row["error"] = "%s: %s" % (type(exc).__name__, exc)
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        msg = row.get("error") or (
                            "rho=%.4f E=%.5f  %d its  %.0fs  thin-mass %.0f%%"
                            % (row["rho_true"], row["E"], row["iterations"],
                               row["solve_s"],
                               100 * row.get("res_mass_frac_below_1_voxel", 0)))
                        print("  %-9s a=%.1f rho*=%.2f seed %d  %s"
                              % (family, alpha, rt, seed, msg), flush=True)

        # resolution control: repeat one density at a finer grid
        print("  --- resolution control at N=64 ---", flush=True)
        for family in FAMILIES:
            tau0 = calibrate(family, ALPHAS[0])(0.26)
            for seed in SEEDS[:2]:
                key = (family, ALPHAS[0], 0.26, seed, 64)
                if key in done:
                    continue
                row = {"family": family, "alpha": ALPHAS[0], "rho_target": 0.26,
                       "tau0": tau0, "seed": seed, "T": T}
                try:
                    row.update(run_one(family, ALPHAS[0], tau0, seed, N=64))
                except Exception as exc:
                    row["error"] = "%s: %s" % (type(exc).__name__, exc)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print("  %-9s N=64 seed %d  %s" % (
                    family, seed,
                    row.get("error") or "rho=%.4f E=%.5f (%.0fs)"
                    % (row["rho_true"], row["E"], row["solve_s"])), flush=True)

    print("done in %.0f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
