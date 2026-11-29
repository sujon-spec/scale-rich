"""Figure for the WS3 fracture run. Writes results/ws3.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
d = json.load(open(os.path.join(RES, "ws3.json"), encoding="utf-8"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 10,
    "axes.linewidth": 0.9,
    "axes.labelsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
})

C_ORD, C_A, C_B = "#0d6b63", "#b4530b", "#1b6ca8"
fams = ["ordered", "nullA", "nullB"]
labels = ["ordered", "Null A", "Null B"]
cols = [C_ORD, C_A, C_B]

fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.4))

# ---- (a) damage before peak ------------------------------------------
ax = axes[0, 0]
for i, fam in enumerate(fams):
    v = np.array([r["notched_n_break_at_peak"] for r in d["families"][fam]])
    ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v,
               s=42, color=cols[i], zorder=3)
    ax.errorbar(i, v.mean(), yerr=v.std(), fmt="_", color=cols[i], ms=28,
                lw=2.2, capsize=5, zorder=4)
ax.set_xticks(range(3)); ax.set_xticklabels(labels)
ax.set_ylabel("elements broken before peak load")
ax.set_title("(a)  diffuse damage, or none", fontsize=10.5, loc="left")
ax.set_yscale("log"); ax.set_ylim(0.6, 60)
ax.grid(axis="y", color="#eee", lw=0.8); ax.set_axisbelow(True)
ax.text(0.5, 0.93, "no overlap between families", transform=ax.transAxes,
        ha="center", fontsize=8.5, color="#666")

# ---- (b) strength ----------------------------------------------------
ax = axes[0, 1]
for i, fam in enumerate(fams):
    v = np.array([r["plain_F_max"] for r in d["families"][fam]])
    ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v,
               s=42, color=cols[i], zorder=3)
    ax.errorbar(i, v.mean(), yerr=v.std(), fmt="_", color=cols[i], ms=28,
                lw=2.2, capsize=5, zorder=4)
ax.set_xticks(range(3)); ax.set_xticklabels(labels)
ax.set_ylabel(r"peak force, unnotched  ($E_s$ = 1)")
ax.set_title(r"(b)  strength at matched $\bar\rho\simeq0.20$", fontsize=10.5, loc="left")
ax.grid(axis="y", color="#eee", lw=0.8); ax.set_axisbelow(True)
ax.text(0.5, 0.93, r"ordered is $3.8\times$ / $5.3\times$ stronger",
        transform=ax.transAxes, ha="center", fontsize=8.5, color="#666")

# ---- (c) alpha sweep -------------------------------------------------
ax = axes[0, 2]
sw = d["alpha_sweep"]
al = np.array([r["alpha"] for r in sw])
for fam, col, lab, mk in (("ordered", C_ORD, "ordered", "o-"),
                          ("nullB", C_B, "Null B", "s--")):
    y = np.array([r["%s_npeak" % fam] for r in sw])
    e = np.array([r["%s_npeak_sd" % fam] for r in sw])
    ax.errorbar(al, y, yerr=e, fmt=mk, color=col, ms=5.5, lw=1.5, capsize=3,
                label=lab)
ax.set_xlabel(r"decay exponent  $\alpha$")
ax.set_ylabel("elements broken before peak")
ax.set_title(r"(c)  the $\alpha$ knob again", fontsize=10.5, loc="left")
ax.legend(loc="upper left")
ax.grid(color="#eee", lw=0.8); ax.set_axisbelow(True)

# ---- (d, e) damage maps ----------------------------------------------
for k, (fam, lab, col) in enumerate((("ordered", "ordered", C_ORD),
                                     ("nullB", "Null B", C_B))):
    ax = axes[1, k]
    cu = d["curves"][fam]
    xy = np.array(cu["break_xy"])
    npk = cu["n_at_peak"]
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="#bbb", lw=1.0))
    ax.plot([0, d["a_over_w"]], [0.5, 0.5], color="#444", lw=2.4,
            solid_capstyle="butt")
    if len(xy):
        n = len(xy)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=np.arange(n), cmap="inferno",
                        s=26, zorder=3, edgecolors="none")
        if npk > 0:
            ax.scatter(xy[:npk, 0], xy[:npk, 1], facecolors="none",
                       edgecolors=col, s=74, lw=1.4, zorder=4,
                       label="broken before peak (%d)" % npk)
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("break order", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(%s)  %s, notched" % ("de"[k], lab), fontsize=10.5, loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.13))

# ---- (f) the negative result -----------------------------------------
ax = axes[1, 2]
ss = d["size_study"]
for aw, mk, c in ((0.3, "o", "#8e44ad"), (0.5, "s", "#c0392b")):
    xs = [r["T"] for r in ss if r["a_over_w"] == aw]
    ys = [r["retention"] for r in ss if r["a_over_w"] == aw]
    ax.scatter(xs, ys, marker=mk, s=46, color=c, label="a/W = %.1f" % aw, zorder=3)
ax.axhline(1.0, color="#444", lw=1.0, ls="--")
ax.text(1215, 1.01, "notched stronger\nthan unnotched", fontsize=8, color="#c0392b",
        ha="right", va="bottom")
ax.set_xlabel("ligaments per specimen, $T$")
ax.set_ylabel("strength retention  $F_{\\rm notched}/F_{\\rm plain}$")
ax.set_title("(f)  what we could NOT measure", fontsize=10.5, loc="left")
ax.set_xticks([400, 800, 1200])
ax.set_ylim(0.5, 1.18)
ax.legend(loc="lower left")
ax.grid(color="#eee", lw=0.8); ax.set_axisbelow(True)

fig.suptitle(
    "Brittle progressive failure of scale-rich networks "
    r"($T=%d$, $\alpha=0.5$, edge crack $a/W=%.1f$, matched $\bar\rho\simeq0.20$, 3 seeds)"
    % (d["T_families"], d["a_over_w"]), fontsize=10, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = os.path.join(RES, "ws3.png")
fig.savefig(out, dpi=175, bbox_inches="tight", facecolor="white")
print("wrote", out)
