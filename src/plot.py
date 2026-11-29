"""Figure for the Null B prototype. Writes results/nullb_prototype.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
d = json.load(open(os.path.join(RES, "nullb_prototype.json"), encoding="utf-8"))
sw = d["c_sweep"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 10,
    "axes.linewidth": 0.9,
    "axes.labelsize": 10.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
})

C_RHO = "#1b6ca8"
C_K = "#c2560a"
C_LEN = "#0d6b63"
C_DEG = "#8e44ad"
C_AS = "#7f8c8d"

c_nom = np.array([r["c_nominal"] for r in sw])
sp = np.array([r["spearman_mean"] for r in sw])
rho = np.array([r["rho_mean"] for r in sw])
rho_sd = np.array([r["rho_sd"] for r in sw])
mk = np.array([r["mean_k_mean"] for r in sw])
mk_sd = np.array([r["mean_k_sd"] for r in sw])
tl = np.array([r["tau_len_mean"] for r in sw])
tl_sd = np.array([r["tau_len_sd"] for r in sw])
td = np.array([r["tau_deg_mean"] for r in sw])
td_sd = np.array([r["tau_deg_sd"] for r in sw])
asr = np.array([r["assort_mean"] for r in sw])
asr_sd = np.array([r["assort_sd"] for r in sw])

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.9))

# (a) the knob
ax = axes[0]
ax.plot(c_nom, sp, "o-", color="#222", ms=4.5, lw=1.4, label="achieved")
ax.plot([-1, 1], [-1, 1], ":", color="#999", lw=1.1, label="nominal $c$")
ax.set_xlabel("nominal correlation $c$")
ax.set_ylabel(r"achieved Spearman  $\rho_s(\tau,\ \mathrm{age})$")
ax.set_title("(a)  the ordering knob", fontsize=10.5, loc="left")
ax.axhline(0, color="#ddd", lw=0.8, zorder=0)
ax.set_xlim(-1.08, 1.08)
ax.set_ylim(-1.15, 1.15)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

# (b) density moves, mean degree does not
ax = axes[1]
ax.errorbar(sp, rho, yerr=rho_sd, fmt="s-", color=C_RHO, ms=4.5, lw=1.4,
            capsize=2.5, label=r"relative density $\bar\rho$")
ax.set_xlabel(r"$\rho_s(\tau,\ \mathrm{age})$")
ax.set_ylabel(r"relative density  $\bar\rho$", color=C_RHO)
ax.tick_params(axis="y", colors=C_RHO)
ax.set_ylim(0.06, 0.245)
ax.set_title("(b)  density moves, connectivity does not", fontsize=10.5, loc="left")
ax2 = ax.twinx()
ax2.errorbar(sp, mk, yerr=mk_sd, fmt="^--", color=C_K, ms=4.5, lw=1.4,
             capsize=2.5, label=r"mean degree $\langle k\rangle$")
ax2.set_ylabel(r"mean degree  $\langle k\rangle$", color=C_K)
ax2.tick_params(axis="y", colors=C_K)
ax2.set_ylim(0, 6)
ax2.axhline(4, color=C_K, lw=0.8, ls=":", alpha=0.6)
ax2.text(0.97, 4.12, r"$\langle n\rangle=4$", color=C_K, fontsize=8,
         ha="right", alpha=0.85)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

# (c) what actually carries the arrangement
ax = axes[2]
ax.errorbar(sp, tl, yerr=tl_sd, fmt="o-", color=C_LEN, ms=4.5, lw=1.4,
            capsize=2.5, label=r"$\rho_s(\tau,\ \ell)$")
ax.errorbar(sp, td, yerr=td_sd, fmt="s-", color=C_DEG, ms=4.5, lw=1.4,
            capsize=2.5, label=r"$\rho_s(\tau,\ k)$")
ax.errorbar(sp, asr, yerr=asr_sd, fmt="d--", color=C_AS, ms=4.5, lw=1.2,
            capsize=2.5, label="scale assortativity")
ax.axhline(0, color="#ddd", lw=0.8, zorder=0)
ax.set_xlabel(r"$\rho_s(\tau,\ \mathrm{age})$")
ax.set_ylabel("rank correlation")
ax.set_ylim(-0.75, 0.82)
ax.set_title("(c)  the confound, and what is not it", fontsize=10.5, loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

fig.suptitle(
    r"Null B: same thickness multiset, same nucleation sites, permuted assignment "
    r"($T=400$, $\alpha=0.5$, $\tau_0=0.03$, 3 seeds)",
    fontsize=10, y=1.0)
fig.tight_layout(rect=[0, 0.1, 1, 0.95])
out = os.path.join(RES, "nullb_prototype.png")
fig.savefig(out, dpi=190, bbox_inches="tight", facecolor="white")
print("wrote", out)
