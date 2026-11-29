"""Figure for the WS2 frame-solver run. Writes results/ws2.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
d = json.load(open(os.path.join(RES, "ws2.json"), encoding="utf-8"))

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

C_ORD = "#0d6b63"
C_A = "#b4530b"
C_B = "#1b6ca8"
C_AUX = "#8e44ad"

fig, axes = plt.subplots(1, 4, figsize=(14.6, 3.9))

# ---- (a) convergence ------------------------------------------------
ax = axes[0]
cv = d["convergence"]
T = np.array([r["T"] for r in cv], dtype=float)
an = np.array([r["aniso"] for r in cv])
an_sd = np.array([r["aniso_sd"] for r in cv])
ax.errorbar(T, an, yerr=an_sd, fmt="o-", color=C_ORD, ms=5, lw=1.5, capsize=3,
            label=r"ordered, $\alpha=0.5$")
ax.set_xscale("log")
ax.set_xlabel("ligaments per sample, $T$")
ax.set_ylabel(r"anisotropy  $E_{\min}/E_{\max}$")
ax.set_title("(a)  not converged at $T=500$", fontsize=10.5, loc="left")
ax.axvline(500, color="#b4530b", ls=":", lw=1.3)
ax.text(530, 0.09, "paper's $T=500$", fontsize=8, color="#b4530b",
        rotation=90, va="bottom")
ax.set_ylim(0.0, 0.32)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)

# ---- (b) matched-density families: specific stiffness ----------------
ax = axes[1]
fam_order = ["ordered", "nullA", "nullB"]
labels = ["ordered", "Null A", "Null B"]
colors = [C_ORD, C_A, C_B]
x = np.arange(3)
for i, fam in enumerate(fam_order):
    rows = d["families"][fam]
    v = np.array([r["Emax_sp"] for r in rows])
    ax.scatter(np.full(len(v), x[i]) + np.linspace(-0.13, 0.13, len(v)), v,
               s=28, color=colors[i], zorder=3, alpha=0.85)
    ax.errorbar(x[i], v.mean(), yerr=v.std(), fmt="_", color=colors[i],
                ms=28, lw=2.2, capsize=5, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel(r"specific stiffness  $E_{\max}/\bar\rho$")
ax.set_title(r"(b)  matched $\bar\rho\simeq0.20$: $3\times$",
             fontsize=10.5, loc="left")
ax.grid(axis="y", color="#eee", lw=0.8)
ax.set_axisbelow(True)
ax.set_ylim(0, 0.46)
ax.text(0.97, 0.93, "identical $P(\\tau)$,\nidentical density", transform=ax.transAxes,
        fontsize=8.5, color="#666", ha="right", va="top")

# ---- (c) alpha sweep: anisotropy -------------------------------------
sw = d["alpha_sweep"]
al = np.array([r["alpha"] for r in sw])
ax = axes[2]
for fam, col, lab, mk in (("ordered", C_ORD, "ordered", "o-"),
                          ("nullB", C_B, "Null B", "s--")):
    y = np.array([r["%s_aniso" % fam] for r in sw])
    e = np.array([r["%s_aniso_sd" % fam] for r in sw])
    ax.errorbar(al, y, yerr=e, fmt=mk, color=col, ms=5, lw=1.5, capsize=3,
                label=lab)
ax.set_xlabel(r"decay exponent  $\alpha$")
ax.set_ylabel(r"anisotropy  $E_{\min}/E_{\max}$")
ax.set_title(r"(c)  the paper's trend, reproduced", fontsize=10.5, loc="left")
ax.invert_yaxis()
ax.annotate("", xy=(0.06, 0.10), xytext=(0.06, 0.26),
            arrowprops=dict(arrowstyle="->", color="#777", lw=1.1))
ax.text(0.11, 0.18, "more\nanisotropic", fontsize=8, color="#777",
        ha="left", va="center")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)

# ---- (d) alpha sweep: specific stiffness ------------------------------
ax = axes[3]
for fam, col, lab, mk in (("ordered", C_ORD, "ordered", "o-"),
                          ("nullB", C_B, "Null B", "s--")):
    y = np.array([r["%s_Emax_sp" % fam] for r in sw])
    e = np.array([r["%s_Emax_sp_sd" % fam] for r in sw])
    ax.errorbar(al, y, yerr=e, fmt=mk, color=col, ms=5, lw=1.5, capsize=3,
                label=lab)
ax.set_xlabel(r"decay exponent  $\alpha$")
ax.set_ylabel(r"specific stiffness  $E_{\max}/\bar\rho$")
ax.set_title(r"(d)  the $\alpha$ knob needs the ordering", fontsize=10.5, loc="left")
ax.set_ylim(0, 0.68)
ax.scatter([0.0], [sw[0]["ordered_Emax_sp"]], s=130, facecolors="none",
           edgecolors="#555", lw=1.2, zorder=5)
ax.text(0.05, sw[0]["ordered_Emax_sp"] + 0.05,
        r"$\alpha=0$: all $\tau$ equal," + "\n" + r"so the families coincide",
        fontsize=8, color="#555")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)

fig.suptitle(
    r"In-house Timoshenko frame solver with rigid joint offsets  "
    r"($T=%d$, affine BCs, plane strain, $\nu=0.35$; (a) 3 seeds, (b) 5 seeds, (c,d) 3 seeds)"
    % d["T"], fontsize=9.5, y=1.02)
fig.tight_layout(rect=[0, 0.06, 1, 0.96])
out = os.path.join(RES, "ws2.png")
fig.savefig(out, dpi=185, bbox_inches="tight", facecolor="white")
print("wrote", out)
