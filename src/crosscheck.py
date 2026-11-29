"""
Cross-check: beam idealisation against a plane-strain continuum.

Abaqus is not available on this machine, so the continuum reference is built
here instead: the same ligament polygons, unioned and meshed with six-node
quadratic triangles (the element the original work uses), solved under the
identical free-sided tensile boundary conditions.

Two questions:
  1. how far does the frame model sit from the continuum, and does the gap
     depend on relative density?
  2. does the continuum reproduce the paper's conclusion -- that the ordered
     family has a lower density-scaling exponent than its decorrelated
     control?

Writes results/crosscheck.jsonl
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

import continuum as ct
import metrics as mt
import network_to_frame as n2f
import nullmodels as nm

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "crosscheck.jsonl")

T = 200
ALPHA = 0.5
RHO_TARGETS = [0.08, 0.11, 0.15, 0.21, 0.29, 0.40]
SEEDS = [0, 1, 2, 3, 4]
FAMILIES = ["ordered", "nullA"]


def calibrate(fam, alpha, seed=0):
    pts = []
    for t0 in (0.01, 0.06):
        kw = dict(T=T, alpha=alpha, tau0=t0, gen_seed=seed, angle_seed=seed)
        if fam != "ordered":
            kw["c"] = 0.0
        net = nm.build(fam, **kw)
        pts.append((t0, max(net.rho, 1e-4)))
    (x1, y1), (x2, y2) = pts
    b = np.log(y2 / y1) / np.log(x2 / x1)
    A = y1 / x1 ** b
    return lambda target: float(np.clip((target / A) ** (1.0 / b), 1e-3, 0.95))


def mesh_size(net):
    """Resolve the thin ligaments without exploding the element count."""
    tau = np.asarray(net.thickness, float)
    tau = tau[np.isfinite(tau) & (tau > 0)]
    if tau.size == 0:
        return 0.012
    return float(np.clip(1.6 * np.median(tau), 0.005, 0.022))


# A single pathological union can put gmsh into a mesh generation that never
# returns -- one case on this campaign ran for 10.6 CPU-hours while a typical
# one takes twelve seconds.  gmsh holds the GIL inside its C library, so no
# signal or thread can interrupt it; the only reliable watchdog is a separate
# process that can be killed.  The computation itself is unchanged, so rows
# produced before and after this guard are directly comparable.
CASE_TIMEOUT = 420


def run_case(fam, rt, seed, tau0):
    """One specimen: build it, test it as a frame, test it as a continuum."""
    row = {"family": fam, "alpha": ALPHA, "rho_target": rt,
           "tau0": tau0, "seed": seed, "T": T}
    try:
        kw = dict(T=T, alpha=ALPHA, tau0=tau0,
                  gen_seed=seed, angle_seed=seed)
        if fam != "ordered":
            kw["c"] = 0.0
        net = nm.build(fam, **kw)
        row["rho"] = net.rho

        frame, diag = n2f.build_frame(net)
        tf = mt.tensile_test(frame)
        row["E_frame"] = tf["E"]
        row["stretch_frac_frame"] = tf["stretch_frac"]
        row["frame_area"] = diag["frame_area"]

        h = mesh_size(net)
        row["h"] = h
        polys = [list(p.vertices) for p in net._polys.values()]
        m = ct.mesh_polygons(polys, h)
        tc = ct.tensile_test(m)
        row["E_cont"] = tc["E"]
        row["cont_nodes"] = tc["n_nodes"]
        row["cont_elements"] = tc["n_elements"]
        row["cont_area"] = m.area()
        # Validity guard: gmsh occasionally meshes only part of
        # a union.  The integrated element area must match the
        # network's true relative density, or the run is void.
        fid = m.area() / net.rho if net.rho else np.nan
        row["area_fidelity"] = fid
        if not np.isfinite(fid) or abs(fid - 1.0) > 0.02:
            raise ValueError(
                "mesh captured %.4f of the solid area" % fid)
        if not np.isfinite(tc["E"]) or tc["E"] <= 0:
            raise ValueError("continuum solve returned E=%r" % tc["E"])
        row["ratio"] = tf["E"] / tc["E"]
    except Exception as exc:
        row["error"] = "%s: %s" % (type(exc).__name__, exc)
    return row


def case_in_child(fam, rt, seed, tau0, timeout=CASE_TIMEOUT):
    """run_case in a child process, so a mesher that never returns costs one
    case rather than the campaign."""
    stub = {"family": fam, "alpha": ALPHA, "rho_target": rt, "tau0": tau0,
            "seed": seed, "T": T}
    cmd = [sys.executable, os.path.abspath(__file__), "--case",
           fam, "%.17g" % rt, str(seed), "%.17g" % tau0]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        stub["error"] = "Timeout: killed after %ds" % timeout
        stub["wall_s"] = time.time() - t0
        return stub
    for line in p.stdout.splitlines():
        if line.startswith("JSONROW "):
            row = json.loads(line[len("JSONROW "):])
            row["wall_s"] = time.time() - t0
            return row
    stub["error"] = "WorkerFailed: exit %d, %s" % (
        p.returncode, (p.stderr or "").strip()[-200:] or "no output")
    stub["wall_s"] = time.time() - t0
    return stub


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    done.add((r["family"], r["rho_target"], r["seed"]))
                except Exception:
                    pass
        print("resuming: %d done" % len(done), flush=True)

    t_start = time.time()
    with open(OUT, "a", encoding="utf-8") as fh:
        for fam in FAMILIES:
            inv = calibrate(fam, ALPHA)
            for rt in RHO_TARGETS:
                tau0 = inv(rt)
                for seed in SEEDS:
                    if (fam, rt, seed) in done:
                        continue
                    row = case_in_child(fam, rt, seed, tau0)
                    fh.write(json.dumps(row, default=float) + "\n")
                    fh.flush()
                    msg = row.get("error") or (
                        "rho=%.3f  E_frame=%.5f  E_cont=%.5f  ratio=%.3f  "
                        "(%d elems, h=%.4f)"
                        % (row["rho"], row["E_frame"], row["E_cont"],
                           row["ratio"], row["cont_elements"], row["h"]))
                    print("  %-8s rho*=%.2f seed %d  %6.0fs  %s"
                          % (fam, rt, seed, row.get("wall_s", 0), msg),
                          flush=True)
    print("done in %.0f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--case":
        _row = run_case(sys.argv[2], float(sys.argv[3]),
                        int(sys.argv[4]), float(sys.argv[5]))
        print("JSONROW " + json.dumps(_row, default=float), flush=True)
    else:
        main()
