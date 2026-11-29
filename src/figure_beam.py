"""
The prediction tested: one-dimensional members in three dimensions.
Writes results/beam.png.

(a) the four structures, drawn with line width proportional to thickness
(b) paired specific stiffness, one line per seed
(c) the ratio against relative density, with the plate result for scale
(d) the ratio distribution, on a log axis, against the plate network
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

import bsp

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
    "axes.linewidth": 0.9, "axes.labelsize": 8.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9,
})

C_ORD, C_SHF = "#b0202f", "#1b6ca8"
C_2D, C_3D, C_PLATE = "#0d6b63", "#8e44ad", "#1b6ca8"
PLATE_RATIO = 1.002          # the measured plate result, Fig. 5

rows = [json.loads(l) for l in open(os.path.join(RES, "beamtest.jsonl"),
                                    encoding="utf-8") if l.strip()]
rows = [r for r in rows if "error" not in r and np.isfinite(r.get("E", np.nan))
        and r.get("E", 0) > 0]


def paired(dim):
    sh = {(r["rho_target"], r["seed"]): r for r in rows
          if r["dim"] == dim and r["family"] == "shuffled"}
    out = []
    for r in rows:
        if r["dim"] != dim or r["family"] != "ordered":
            continue
        k = (r["rho_target"], r["seed"])
        if k in sh and sh[k]["E_over_rho"] > 0:
            out.append((r, sh[k]))
    return out


def backbone(sk, frac=0.10):
    """Largest connected piece of the thickest `frac` of members, and how far
    it reaches along the loading direction."""
    import collections
    a = np.array([p for p, _ in sk.edges])
    b = np.array([q for _, q in sk.edges])
    sel = sk.thickness >= np.percentile(sk.thickness, 100 * (1 - frac))
    adj = collections.defaultdict(list)
    for i in np.flatnonzero(sel):
        adj[a[i]].append(b[i])
        adj[b[i]].append(a[i])
    seen, best = set(), set()
    for s0 in list(adj):
        if s0 in seen:
            continue
        comp, stack = {s0}, [s0]
        seen.add(s0)
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in comp:
                    comp.add(v)
                    seen.add(v)
                    stack.append(v)
        if len(comp) > len(best):
            best = comp
    if not best:
        return 0.0, 0.0, 0
    nodes = np.array(sorted(best), dtype=int)
    y = sk.nodes[nodes][:, sk.dim - 1]
    return len(best) / len(adj), float((y.max() - y.min()) / sk.box), len(best)


fig = plt.figure(figsize=(7.2, 4.60))
gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.04], hspace=0.42,
                      wspace=0.46, top=0.775, bottom=0.105,
                      left=0.085, right=0.985)

# ---------------------------------------------------------------- (a)
def iso(p):
    """Isometric projection of a 3D point cloud."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    return np.column_stack([(x - y) * np.cos(np.radians(30)),
                            z + (x + y) * np.sin(np.radians(30))])


for col, (dim, T, tau0) in enumerate(((2, 220, 0.0060), (3, 150, 0.0130))):
    cells, used = bsp.tessellate(dim, T, seed=1)
    for k, fam in enumerate(("ordered", "shuffled")):
        sk = bsp.skeleton(dim, T, 0.5, tau0, 1, fam, cells=cells, used=used)
        ax = fig.add_subplot(gs[0, 2 * col + k])
        P = sk.nodes if dim == 2 else iso(sk.nodes)
        thr = np.percentile(sk.thickness, 90)
        thick = sk.thickness >= thr
        lw = sk.thickness / sk.thickness.max() * 3.2 + 0.18
        pale = [[P[a], P[b]] for (a, b), m in zip(sk.edges, thick) if not m]
        bold = [[P[a], P[b]] for (a, b), m in zip(sk.edges, thick) if m]
        ax.add_collection(LineCollection(pale, colors="#c9d2d8",
                                         linewidths=lw[~thick]))
        ax.add_collection(LineCollection(bold, colors="#b0202f",
                                         linewidths=lw[thick] * 1.15,
                                         zorder=4))
        f_comp, extent, _ = backbone(sk)
        ax.text(0.5, 0.012,
                "biggest piece %.0f%%"
                "\nspans %.2f of the box"
                % (100 * f_comp, extent), transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7.6, color="#444",
                linespacing=1.3, zorder=8,
                bbox=dict(fc="white", ec="none", alpha=1.0, pad=1.2))
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(C_ORD if fam == "ordered" else C_SHF)
            sp.set_linewidth(1.4)
        ax.set_title("%dD  %s" % (dim, fam), fontsize=9,
                     color=C_ORD if fam == "ordered" else C_SHF, pad=5)
        # the (a) heading is written once, at figure level, below

# ---------------------------------------------------------------- (b)
ax = fig.add_subplot(gs[1, 0])
for i, (dim, col) in enumerate(((2, C_2D), (3, C_3D))):
    pr = [(a, b) for a, b in paired(dim) if abs(a["rho_target"] - 0.03) < 1e-9]
    xo, xs = 2 * i, 2 * i + 1
    for a, b in pr:
        ax.plot([xo, xs], [a["E_over_rho"], b["E_over_rho"]], "-",
                color=col, lw=1.0, alpha=0.55, zorder=2)
    ax.scatter([xo] * len(pr), [a["E_over_rho"] for a, _ in pr], s=34,
               color=C_ORD, zorder=4, edgecolors="none")
    ax.scatter([xs] * len(pr), [b["E_over_rho"] for _, b in pr], s=34,
               color=C_SHF, zorder=4, edgecolors="none")
ax.set_yscale("log")
ax.set_xticks([0, 1, 2, 3])
ax.set_xticklabels(["ord.", "shuf.", "ord.", "shuf."], fontsize=7.8)
ax.set_xlim(-0.6, 3.6)
ax.set_ylim(top=ax.get_ylim()[1] * 15)   # headroom for the group labels
for i, (lab, col) in enumerate((("2D beams", C_2D), ("3D beams", C_3D))):
    ax.text(2 * i + 0.5, 0.985, lab, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=col)
ax.set_ylabel(r"$E/\bar\rho$")
ax.set_title("(b)  paired by seed", fontsize=10, loc="left")
ax.grid(axis="y", which="both", color="#f1f1f1", lw=0.7)
ax.set_axisbelow(True)

# ---------------------------------------------------------------- (c)
ax = fig.add_subplot(gs[1, 1])
for dim, col, lab in ((2, C_2D, "2D beams"), (3, C_3D, "3D beams")):
    pr = paired(dim)
    rts = sorted(set(a["rho_target"] for a, _ in pr))
    med, q1, q3 = [], [], []
    for rt in rts:
        v = np.array([a["E_over_rho"] / b["E_over_rho"]
                      for a, b in pr if abs(a["rho_target"] - rt) < 1e-9])
        med.append(np.median(v))
        q1.append(np.percentile(v, 25))
        q3.append(np.percentile(v, 75))
    ax.plot(rts, med, "o-", color=col, lw=1.9, ms=5, label=lab, zorder=4)
    ax.fill_between(rts, q1, q3, color=col, alpha=0.16, lw=0, zorder=2)
ax.axhline(PLATE_RATIO, color=C_PLATE, lw=1.8, ls="--", zorder=3,
           label="3D plates (1.18)")
ax.axhline(1.0, color="#bbb", lw=0.9, ls=":", zorder=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"relative density  $\bar\rho$")
ax.set_ylabel("ordered / shuffled")
ax.set_title("(c)  against density", fontsize=10, loc="left")
ax.grid(which="both", color="#f1f1f1", lw=0.7)
ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=7.4, handlelength=1.3,
          borderaxespad=0.3)

# ---------------------------------------------------------------- (d)
ax = fig.add_subplot(gs[1, 2])
groups = [("3D\nplates", np.array([PLATE_RATIO]), C_PLATE),
          ("2D\nbeams", np.array([a["E_over_rho"] / b["E_over_rho"]
                                  for a, b in paired(2)]), C_2D),
          ("3D\nbeams", np.array([a["E_over_rho"] / b["E_over_rho"]
                                  for a, b in paired(3)]), C_3D)]
rng = np.random.default_rng(0)
for i, (lab, v, col) in enumerate(groups):
    if len(v) > 1:
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.17, 0.17, len(v)), v,
                   s=20, color=col, alpha=0.45, zorder=3, edgecolors="none")
    m = float(np.median(v))
    ax.plot([i - 0.28, i + 0.28], [m, m], color=col, lw=2.6, zorder=5)
    if len(v) == 1:
        ax.text(i, m * 1.75, "%.2f" % m, ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.0),
                fontsize=10, color=col, zorder=6)
    else:
        ax.text(i - 0.33, m, "%.2f" % m, ha="right", va="center",
                fontsize=10, color=col, zorder=6)
    if len(v) > 1:
        ax.plot([i, i], [np.percentile(v, 25), np.percentile(v, 75)],
                color=col, lw=1.3, zorder=4)
ax.axhline(1.0, color="#999", lw=1.1, ls="--", zorder=1)
ax.set_yscale("log")
ax.set_xlim(-0.75, len(groups) - 0.45)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([g[0] for g in groups], fontsize=8)
ax.set_ylabel("ratio")
ax.set_title("(d)  member dimension", fontsize=10, loc="left")
ax.grid(axis="y", which="both", color="#f1f1f1", lw=0.7)
ax.set_axisbelow(True)

# ---------------------------------------------------------------- (e)
ax = fig.add_subplot(gs[1, 3])
for dim, col, lab in ((2, C_2D, "2D beams"), (3, C_3D, "3D beams")):
    pr = paired(dim)
    x = np.array([a["tau_over_L_p95"] for a, _ in pr])
    y = np.array([a["E_over_rho"] / b["E_over_rho"] for a, b in pr])
    ax.scatter(x, y, s=20, color=col, alpha=0.45, edgecolors="none",
               label=lab, zorder=3)
ax.axhline(1.0, color="#999", lw=1.1, ls="--", zorder=1)
ax.set_yscale("log")
ax.set_xlabel(r"95th pct of  $\tau/\ell$")
ax.set_ylabel("ratio")
ax.set_title("(e)  slenderness", fontsize=10,
             loc="left")
ax.grid(which="both", color="#f1f1f1", lw=0.7)
ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=7.4, handlelength=1.3,
          borderaxespad=0.3, frameon=True, framealpha=0.9,
          edgecolor="none", facecolor="white")

fig.text(0.5, 0.995,
    "Beam-based scale-rich networks in two and three dimensions.  The cut\n"
    "carries no thickness, so the ordered network and its permuted twin have\n"
    "identical geometry and connectivity and differ only in which member is "
    "thick.",
    fontsize=8.5, ha="center", va="top")
fig.text(0.085, 0.845,
    "(a)  one cut, the thickness placed two ways;  the thickest tenth in red",
    fontsize=9, ha="left", va="baseline")
out = os.path.join(RES, "beam.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
print("wrote", out)
for dim in (2, 3):
    v = np.array([a["E_over_rho"] / b["E_over_rho"] for a, b in paired(dim)])
    print("  %dD  N=%3d  median %.2f  IQR [%.2f, %.2f]  min %.2f  "
          "all above 1: %s"
          % (dim, len(v), np.median(v), np.percentile(v, 25),
             np.percentile(v, 75), v.min(), bool((v > 1).all())))
