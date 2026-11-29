"""
Damage campaign: does the bending/stretching state predict damage tolerance?

For every (family, alpha, density, seed) run a plain and a notched brittle
tensile test and record how much damage accumulates before peak load, then
pair it with the structural descriptors from the main campaign.

Streams to results/damage.jsonl.
"""

import json
import os
import time

import numpy as np

import campaign as cp
import damage as dm
import metrics as mt
import network_to_frame as n2f

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "damage.jsonl")

T = 400
FAMILIES = ["ordered", "nullA", "nullB", "reversed"]
ALPHAS = [0.3, 0.5, 0.7]
RHO_TARGETS = [0.15, 0.30]
SEEDS = list(range(10))
RUN_KW = dict(max_breaks=260, stop_ratio=0.04)
A_OVER_W = 0.4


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
        print("resuming: %d done" % len(done), flush=True)

    total = len(FAMILIES) * len(ALPHAS) * len(RHO_TARGETS) * len(SEEDS)
    t0 = time.time()
    n = 0
    with open(OUT, "a", encoding="utf-8") as fh:
        for fam in FAMILIES:
            for alpha in ALPHAS:
                inv = cp.calibrate(fam, alpha)
                for rt in RHO_TARGETS:
                    tau0 = inv(rt)
                    for seed in SEEDS:
                        n += 1
                        key = (fam, alpha, rt, seed)
                        if key in done:
                            continue
                        row = {"family": fam, "alpha": alpha, "rho_target": rt,
                               "tau0": tau0, "seed": seed, "T": T}
                        try:
                            net = cp.build(fam, alpha, tau0, seed)
                            frame, diag = n2f.build_frame(net)
                            row["rho"] = net.rho
                            row["n_elements"] = diag["n_elements"]
                            row.update(mt.energy_partition(frame))
                            row.update(mt.backbone_threshold(frame))
                            row.update(mt.maxwell(frame))
                            rp = dm.run(frame, **RUN_KW).summary()
                            rn = dm.run(dm.apply_notch(frame, a_over_w=A_OVER_W),
                                        **RUN_KW).summary()
                            row.update({"plain_" + k: v for k, v in rp.items()})
                            row.update({"notched_" + k: v for k, v in rn.items()})
                            if rp.get("F_max"):
                                row["retention"] = rn.get("F_max", np.nan) / rp["F_max"]
                        except Exception as exc:
                            row["error"] = "%s: %s" % (type(exc).__name__, exc)
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        if n % 20 == 0:
                            el = time.time() - t0
                            print("  %4d/%d  %.0fs elapsed, ~%.0fs left  [%s a=%.1f rho=%.2f]"
                                  % (n, total, el, el / max(n, 1) * (total - n),
                                     fam, alpha, rt), flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
