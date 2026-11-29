"""
The prediction, tested: does the scale-ordering effect come back in three
dimensions once the members are one-dimensional again?

Both dimensions are built by the same recursive cut with zero-thickness
planes, and the beams go on the edges of the resulting cell complex
(see bsp.py).  Because the cut carries no thickness, the ordered network and
its permuted twin share the SAME tessellation object: identical nodes,
identical edges, identical lengths, identical connectivity.  Nothing has to be
matched after the fact except the relative density, which is set by scaling
tau_0 for each family.

Writes results/beamtest.jsonl.
"""

import json
import os
import time

import numpy as np

import bsp
import frame3d as f3
import framesolver as fs
import metrics as mt

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "beamtest.jsonl")

T = {2: 220, 3: 150}
ALPHA = 0.5
RHOS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
SEEDS = list(range(10))
FAMILIES = ["ordered", "shuffled"]


def edge_lengths(sk):
    a = sk.nodes[[p for p, _ in sk.edges]]
    b = sk.nodes[[q for _, q in sk.edges]]
    return np.linalg.norm(b - a, axis=1)


def density(sk, L=None):
    L = edge_lengths(sk) if L is None else L
    return float(np.sum(L * sk.thickness ** (sk.dim - 1))) / sk.box ** sk.dim


def make(dim, family, tau0, alpha, seed, cells, used, Tt):
    return bsp.skeleton(dim, Tt, alpha, tau0, seed, family,
                        cells=cells, used=used)


def match_tau0(dim, family, target, alpha, seed, cells, used, Tt):
    """rho is exactly quadratic (3D) or linear (2D) in tau0, so one probe does it."""
    probe = 0.02
    sk = make(dim, family, probe, alpha, seed, cells, used, Tt)
    r = density(sk)
    if r <= 0:
        return probe, sk
    tau0 = probe * (target / r) ** (1.0 / (dim - 1))
    sk = make(dim, family, tau0, alpha, seed, cells, used, Tt)
    return tau0, sk


def stiffness(sk):
    L = edge_lengths(sk)
    if sk.dim == 2:
        frame = fs.Frame(nodes=sk.nodes, elements=sk.edges,
                         thickness=sk.thickness, depth=1.0)
        r = mt.tensile_test(frame, axis="y", box=sk.box)
        return {"E": float(r["E"]), "stretch_frac": float(r.get("stretch_frac",
                                                                np.nan))}
    frame = f3.Frame3D(nodes=sk.nodes, elements=sk.edges,
                       thickness=sk.thickness, box=sk.box)
    r = f3.tensile_test(frame, axis=2, grip="trans")
    return {"E": float(r["E"])}


def main():
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try:
                d = json.loads(line)
                done.add((d["dim"], d["family"], d["rho_target"], d["seed"]))
            except Exception:
                pass
        print("resuming: %d done" % len(done), flush=True)

    t_start = time.time()
    with open(OUT, "a", encoding="utf-8") as fh:
        for dim in (2, 3):
            Tt = T[dim]
            for seed in SEEDS:
                cells, used = bsp.tessellate(dim, Tt, seed)
                for rt in RHOS:
                    for family in FAMILIES:
                        key = (dim, family, rt, seed)
                        if key in done:
                            continue
                        row = {"dim": dim, "family": family, "rho_target": rt,
                               "seed": seed, "T": Tt, "alpha": ALPHA}
                        try:
                            tau0, sk = match_tau0(dim, family, rt, ALPHA,
                                                  seed, cells, used, Tt)
                            L = edge_lengths(sk)
                            row.update({
                                "tau0": tau0, "rho": density(sk, L),
                                "n_edges": len(sk.edges),
                                "n_nodes": len(sk.nodes),
                                "T_used": sk.T_used,
                                "len_mean": float(L.mean()),
                                "tau_over_L_mean": float((sk.thickness / L).mean()),
                                "tau_over_L_p95": float(np.percentile(
                                    sk.thickness / L, 95)),
                                "frac_tau_gt_L": float(
                                    np.mean(sk.thickness > L)),
                            })
                            t0 = time.time()
                            row.update(stiffness(sk))
                            row["solve_s"] = time.time() - t0
                            row["E_over_rho"] = row["E"] / max(row["rho"], 1e-30)
                        except Exception as exc:
                            row["error"] = "%s: %s" % (type(exc).__name__, exc)
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        print("  %dD %-9s rho*=%.2f s%d  %s"
                              % (dim, family, rt, seed,
                                 row.get("error") or
                                 "rho=%.4f E=%.4g E/rho=%.4g  tau/L p95=%.2f"
                                 " (%.0fs)"
                                 % (row["rho"], row["E"], row["E_over_rho"],
                                    row["tau_over_L_p95"], row["solve_s"])),
                              flush=True)
    print("done in %.0f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
