"""
Freeze the damage state of one specimen of each kind, for the damage maps.

Saves results/loc_snap_<kind>.npz holding the geometry, the stress field and
the deformed shape at each of a few fixed applied strains, plus the whole
envelope.  Strains are in units of the base material failure strain
eps_s = sigma_f / E_s, and stresses in units of sigma_f.
"""

import os

import numpy as np

import localization as lz

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

RHO = 0.16
SEED = 0
# A perfectly periodic lattice reaches the failure stress in every bar at the
# same instant, so all of its damage happens at one applied strain and fixed
# strain levels would show three identical pictures.  The comparable variable
# across specimens with very different failure strains is how far the break
# sequence has run, so the maps are taken at fixed fractions of it.
LEVELS = (0.25, 0.60, 1.00)


def main():
    for kind in ("square", "hex", "nullB", "ordered"):
        r = lz.run_one(kind, RHO, seed=SEED, record=True)
        frame, run = r["_frame"], r["_run"]
        d_app = np.maximum.accumulate(run.delta)
        n_use = len(r["L"])            # breaks before the force collapses
        steps = [max(int(round(lev * n_use)) - 1, 0) for lev in LEVELS]
        steps = [min(k, len(run.sigma_hist) - 1) for k in steps]
        np.savez_compressed(
            os.path.join(RES, "loc_snap_%s.npz" % kind),
            nodes=frame.nodes, elements=np.array(frame.elements, dtype=int),
            thickness=frame.thickness,
            broken=run.broken, broken_xy=run.broken_xy,
            sigma=run.sigma_hist[steps], u=run.u_hist[steps],
            steps=np.array(steps), levels=np.array(LEVELS),
            applied=d_app[steps],
            eps=r["eps"], sig=r["sig"], L=r["L"], Lx=r["Lx"],
            L_rand=r["L_rand"], rho=r["rho"])
        print("  %-8s rho=%.4f  %d elements, %d breaks, snapshot steps %s"
              % (kind, r["rho"], r["n_elements"], len(run.broken), steps),
              flush=True)


if __name__ == "__main__":
    main()
