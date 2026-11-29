"""
Which correlation does the mechanics actually want?

Null B destroys the thickness-age coupling at random.  This asks the
constructive question instead: replay the same nucleation configuration, but
assign the same multiset of thicknesses so that thickness tracks a CHOSEN
geometric property of the reference network.

  by_length   thickest material on the longest ligaments
  by_degree   thickest on the most connected ligaments
  by_age      the paper's own rule (thickest first)   [reference]
  random      Null B
  anti_length thickest on the SHORTEST ligaments

If by_length pushes the network further toward stretching than the paper's
own schedule does, the design rule is simply: put the mass on the spans.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np

import framesolver as fs
import metrics as mt
import network_to_frame as n2f
import nullmodels as nm

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(RES, "targeted.jsonl")

T = 400
RULES = ["by_age", "random", "by_length", "anti_length", "by_degree",
         "anti_degree"]
ALPHAS = [0.5, 0.7]
RHO_TARGETS = [0.08, 0.12, 0.18, 0.25, 0.33, 0.42]
SEEDS = list(range(8))


def assign(rule: str, thick_sorted_desc: np.ndarray, ref: nm.Network,
           rng: np.random.Generator) -> np.ndarray:
    """
    Place the (fixed) multiset of thicknesses onto the reference network's
    ligament slots according to `rule`.  Slot j of the returned array is the
    thickness handed to the ligament nucleated at step j.
    """
    n = len(thick_sorted_desc)
    ref_len = np.asarray(ref.length, float)[:n]
    ref_deg = np.asarray(ref.degree, float)[:n]
    if len(ref_len) < n:
        pad = n - len(ref_len)
        ref_len = np.concatenate([ref_len, np.full(pad, np.nan)])
        ref_deg = np.concatenate([ref_deg, np.full(pad, np.nan)])
    ref_len = np.nan_to_num(ref_len, nan=np.nanmin(ref_len) if np.any(np.isfinite(ref_len)) else 0.0)
    ref_deg = np.nan_to_num(ref_deg, nan=0.0)

    if rule == "by_age":
        key = -np.arange(n, dtype=float)          # earliest first
    elif rule == "random":
        key = rng.standard_normal(n)
    elif rule == "by_length":
        key = ref_len
    elif rule == "anti_length":
        key = -ref_len
    elif rule == "by_degree":
        key = ref_deg + 1e-9 * rng.standard_normal(n)
    elif rule == "anti_degree":
        key = -ref_deg + 1e-9 * rng.standard_normal(n)
    else:
        raise ValueError(rule)

    slots = np.argsort(-key)                      # best slot first
    out = np.empty(n)
    out[slots] = thick_sorted_desc
    return out


def build_targeted(rule, alpha, tau0, seed, ref=None):
    if ref is None:
        ref = nm.build("ordered", T=T, alpha=alpha, tau0=tau0,
                       gen_seed=seed, angle_seed=seed)
    thick = np.sort(nm.schedule(T, alpha, tau0))[::-1]
    rng = np.random.default_rng(seed * 7919 + 13)
    arr = assign(rule, thick, ref, rng)
    angles = np.random.default_rng(seed * 100003 + seed).uniform(-np.pi, np.pi, T)
    out = nm._quiet_generate(T, arr, angles, ref.config, seed)
    segs, _pa, seg_thick, gen_cfg = out
    keys = sorted(seg_thick)
    polys = [seg_thick[k] for k in keys]
    areas = np.array([p.area() for p in polys])
    lengths = np.array([p.middle_segment.length() if p.middle_segment is not None
                        else np.nan for p in polys])
    with np.errstate(divide="ignore", invalid="ignore"):
        tau_real = areas / lengths
    net = nm.Network(family=rule, T_requested=T, alpha=alpha, tau0=tau0,
                     gen_seed=seed, thickness=tau_real, length=lengths,
                     degree=nm._dual_graph_degrees(segs, len(keys)),
                     rho=float(areas.sum()), config=gen_cfg,
                     _polys=seg_thick, _segs=segs)
    return net, ref


def calibrate(rule, alpha, seed=0):
    pts = []
    for t0 in (0.01, 0.06):
        net, _ = build_targeted(rule, alpha, t0, seed)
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
                    done.add((r["rule"], r["alpha"], r["rho_target"], r["seed"]))
                except Exception:
                    pass
        print("resuming: %d done" % len(done), flush=True)
    total = len(RULES) * len(ALPHAS) * len(RHO_TARGETS) * len(SEEDS)
    t0 = time.time(); n = 0
    with open(OUT, "a", encoding="utf-8") as fh:
        for rule in RULES:
            for alpha in ALPHAS:
                inv = calibrate(rule, alpha)
                for rt in RHO_TARGETS:
                    tau0 = inv(rt)
                    for seed in SEEDS:
                        n += 1
                        if (rule, alpha, rt, seed) in done:
                            continue
                        row = {"rule": rule, "alpha": alpha, "rho_target": rt,
                               "tau0": tau0, "seed": seed, "T": T}
                        try:
                            net, _ref = build_targeted(rule, alpha, tau0, seed)
                            frame, diag = n2f.build_frame(net)
                            row["rho"] = net.rho
                            row["n_elements"] = diag["n_elements"]
                            row.update(mt.energy_partition(frame))
                            row.update(mt.backbone_threshold(frame))
                            row.update(mt.maxwell(frame))
                            s = nm.summarise(net)
                            for k in ("mean_degree", "tau_vs_length",
                                      "tau_vs_degree", "mean_length"):
                                row[k] = s.get(k)
                            C = fs.homogenize(frame)
                            emin, emax, ratio = fs.anisotropy(C)
                            row.update({"Emin_affine": emin, "Emax_affine": emax,
                                        "aniso": ratio})
                        except Exception as exc:
                            row["error"] = "%s: %s" % (type(exc).__name__, exc)
                        fh.write(json.dumps(row) + "\n"); fh.flush()
                        if n % 40 == 0:
                            el = time.time() - t0
                            print("  %4d/%d  %.0fs, ~%.0fs left  [%s a=%.1f rho=%.2f]"
                                  % (n, total, el, el / max(n, 1) * (total - n),
                                     rule, alpha, rt), flush=True)
    print("done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
