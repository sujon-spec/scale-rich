"""3D extension figure. Writes results/threed.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
    "axes.linewidth": 0.9, "axes.labelsize": 8.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 8.5,
})

C = {"ordered": "#0d6b63", "nullB": "#1b6ca8"}
L = {"ordered": "ordered", "nullB": "Null B"}

rows = []
with open(os.path.join(RES, "test3d.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" not in r and np.isfinite(r.get("E", np.nan)):
            rows.append(r)

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))

# ---- (a) specific stiffness by family and grid -----------------------
ax = axes[0]
pos = 0
ticks, labels = [], []
for N in (48, 64):
    for f in ("ordered", "nullB"):
        v = np.array([r["E_over_rho"] for r in rows
                      if r["N"] == N and r["family"] == f])
        if not v.size:
            continue
        ax.scatter(np.full(v.size, pos) + np.linspace(-0.12, 0.12, v.size), v,
                   s=40, color=C[f], zorder=3, alpha=0.85)
        ax.errorbar(pos, v.mean(), yerr=v.std(), fmt="_", color=C[f], ms=26,
                    lw=2.2, capsize=5, zorder=4)
        ticks.append(pos)
        labels.append("%s\n%d" % (L[f], N))
        pos += 1
    pos += 0.5
ax.set_xticks(ticks)
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_xlabel(r"family, voxel grid $N$", fontsize=9)
ax.set_ylabel(r"specific stiffness  $E/\bar\rho$")
ax.set_title(r"(a)  3D, matched $\bar\rho\simeq0.36$", fontsize=10.5, loc="left")
ax.grid(axis="y", color="#eee", lw=0.8)
ax.set_axisbelow(True)
o48 = np.mean([r["E_over_rho"] for r in rows if r["N"] == 48 and r["family"] == "ordered"])
b48 = np.mean([r["E_over_rho"] for r in rows if r["N"] == 48 and r["family"] == "nullB"])
ax.text(0.5, 0.035, "ratio %.3f" % (o48 / b48), transform=ax.transAxes,
        ha="center", fontsize=9, color="#333",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85))

# ---- (b) the connectivity control ------------------------------------
ax = axes[1]
for i, f in enumerate(("ordered", "nullB")):
    v = np.array([r["Z3"] for r in rows if r["family"] == f and r["N"] == 48])
    ax.scatter(np.full(v.size, i) + np.linspace(-0.12, 0.12, v.size), v,
               s=40, color=C[f], zorder=3, alpha=0.85)
    ax.errorbar(i, v.mean(), yerr=v.std(), fmt="_", color=C[f], ms=26, lw=2.2,
                capsize=5, zorder=4)
ax.set_xticks([0, 1])
ax.set_xticklabels([L["ordered"], L["nullB"]])
ax.set_ylabel(r"contact degree  $Z_3$")
ax.set_ylim(6.0, 7.6)
ax.set_title("(b)  the control holds here", fontsize=10.5, loc="left")
ax.grid(axis="y", color="#eee", lw=0.8)
ax.set_axisbelow(True)
zo = np.mean([r["Z3"] for r in rows if r["family"] == "ordered" and r["N"] == 48])
zb = np.mean([r["Z3"] for r in rows if r["family"] == "nullB" and r["N"] == 48])
ax.text(0.5, 0.05, "gap %.1f%%" % (100 * abs(zo - zb) / ((zo + zb) / 2)),
        transform=ax.transAxes, ha="center", fontsize=9, color="#333")

# ---- (c) 2D against 3D -----------------------------------------------
ax = axes[2]
bars = [("2D\nligaments", 3.17, "#0d6b63"), ("3D\nplates", o48 / b48, "#8e44ad")]
for i, (lab, val, col) in enumerate(bars):
    ax.bar(i, val, 0.55, color=col)
    ax.text(i, val + 0.08, "%.2f" % val, ha="center", fontsize=11, color=col)
ax.axhline(1.0, color="#111", lw=1.4, ls="--")
ax.text(-0.45, 4.85, "dashed line: no effect", fontsize=8,
        color="#555", ha="left")
ax.set_xticks([0, 1])
ax.set_xticklabels([b[0] for b in bars])
ax.set_ylabel("ordered / control")
ax.set_ylim(0, 5.3)
ax.set_title("(c)  2D against 3D", fontsize=10.5, loc="left")
# the reason -- a strut is the whole of its link, a plate can route load
# around a weak patch of itself -- is in the caption, where it has room

fig.suptitle(
    "Extending the null-model experiment to three dimensions\n"
    r"($T=150$ plates, $\alpha=0.5$, voxel finite elements)",
    fontsize=9.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = os.path.join(RES, "threed.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
print("wrote", out)
print("  N=48 ratio %.4f   N=64 ratio %.4f"
      % (o48 / b48,
         np.mean([r["E_over_rho"] for r in rows if r["N"] == 64 and r["family"] == "ordered"]) /
         np.mean([r["E_over_rho"] for r in rows if r["N"] == 64 and r["family"] == "nullB"])))
