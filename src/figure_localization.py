"""
Where the damage goes.  Writes two figures:

  results/localization.png   (a) brittle tensile envelopes
                             (b) toughness against relative density
                             (c) excess localization against damage progress
                             (d) excess localization at failure
  results/damagemaps.png     the damage maps themselves, four specimens by
                             three stages of the break sequence

The published nonlinear-behaviour figure carries all of this on one page, but
that page is a two-column spread in a large-format journal.  Reproduced at the
width of a single-column preprint the axis labels would land near three points,
which is below what any printer resolves, so the panels are split across two
figures and each is drawn at the size it is actually printed.

The specimen set is the point of the comparison.  Instead of four
microstructures that differ in several ways at once, rows (iii) and (iv) carry
an identical multiset of ligament thicknesses on networks of matched density
and matched connectivity, so the only thing that separates them is which
ligament is thick.  The two periodic lattices are kept as reference points.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

import localization as lz

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

# Sizes are in points on a canvas drawn close to the printed width, so what is
# set here is very nearly what the reader sees.
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
    "axes.linewidth": 0.9, "axes.labelsize": 10,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9,
})

KINDS = ["square", "hex", "nullB", "ordered"]
C = {"square": "#1b6ca8", "hex": "#0d6b63",
     "nullB": "#8e44ad", "ordered": "#b0202f"}
LAB = {"square": "square lattice", "hex": "hexagonal lattice",
       "nullB": "scale-rich, decorrelated (Null B)",
       "ordered": "scale-rich, ordered"}
SHORT = {"square": "square", "hex": "hexagonal",
         "nullB": "Null B", "ordered": "ordered"}
ROMAN = ["(i)", "(ii)", "(iii)", "(iv)"]
RHO_SHOW = 0.16

# light -> blue -> plum -> crimson, monotone in lightness so it survives a
# greyscale print, and no orange anywhere
CMAP = LinearSegmentedColormap.from_list(
    "stress", ["#e9eef1", "#5aa0c8", "#1b6ca8", "#8e44ad", "#b0202f"])
# Most ligaments in a scale-rich network sit far below the failure stress, so
# a linear scale renders the picture blank.  The square root keeps the loaded
# paths visible without exaggerating them.
NORM = PowerNorm(0.5, vmin=0.0, vmax=1.0)


def load_rows():
    p = os.path.join(RES, "localization.jsonl")
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        # the comparison is only meaningful between specimens that really
        # carry the same amount of material, so drop any whose matched
        # density missed its target by more than 2%
        if (r.get("rho_target") and
                abs(r["rho"] - r["rho_target"]) / r["rho_target"] > 0.02):
            continue
        if "error" not in r and r.get("n_breaks", 0) > 2:
            # Recompute the toughness from the stored envelope.  A periodic
            # lattice holds its first break until past the cut-off strain, so
            # the value written during the sweep was zero for those.
            r["W_0.8"] = lz.toughness_at(np.asarray(r["eps"], float),
                                         np.asarray(r["sig"], float), 0.8)
            out.append(r)
    return out


def snap(kind):
    p = os.path.join(RES, "loc_snap_%s.npz" % kind)
    return np.load(p) if os.path.exists(p) else None


def at_rho(rows, kind, rho=RHO_SHOW):
    return [r for r in rows
            if r["kind"] == kind and abs(r["rho_target"] - rho) < 1e-9]


rows = load_rows()
snaps = {k: snap(k) for k in KINDS}

# ================================================================== figure 1
# Four line panels on a 2x2 grid, one shared legend underneath.  The axes
# rectangles are placed by hand so that the gaps are known rather than
# negotiated, which is what keeps the labels apart.
W1, H1 = 7.2, 6.0
fig = plt.figure(figsize=(W1, H1))
ax_a = fig.add_axes([0.095, 0.610, 0.355, 0.300])
ax_b = fig.add_axes([0.595, 0.610, 0.355, 0.300])
ax_c = fig.add_axes([0.095, 0.205, 0.355, 0.300])
ax_d = fig.add_axes([0.595, 0.205, 0.355, 0.300])

# ---------------------------------------------------------------- (a)
ax = ax_a
for kind in KINDS:
    sel = at_rho(rows, kind)
    if not sel and snaps[kind] is not None:
        s = snaps[kind]
        sel = [{"eps": s["eps"], "sig": s["sig"]}]
    for i, r in enumerate(sel):
        e, g = np.asarray(r["eps"], float), np.asarray(r["sig"], float)
        ax.plot(e, g * 1e3, color=C[kind], lw=1.6 if i == 0 else 0.6,
                alpha=1.0 if i == 0 else 0.20,
                label=LAB[kind] if i == 0 else None,
                zorder=3 if i == 0 else 2)
ax.set_xlabel(r"strain  $\varepsilon/\varepsilon_s$")
ax.set_ylabel(r"$\sigma/\sigma_f$  ($\times 10^{-3}$)")
ax.set_title(r"(a)  tensile envelopes,  $\bar\rho=%.2f$" % RHO_SHOW,
             fontsize=10.5, loc="left")
ax.set_yscale("log")
ax.set_xlim(0, 3.6)
ax.set_ylim(1e-2, 2e2)
ax.grid(color="#eee", lw=0.8)
ax.set_axisbelow(True)
handles, labels = ax.get_legend_handles_labels()

# ---------------------------------------------------------------- (b)
ax = ax_b
for n, kind in enumerate(KINDS):
    sel = [r for r in rows if r["kind"] == kind and "W_0.8" in r]
    if not sel:
        continue
    rho = np.array([r["rho"] for r in sel])
    Wk = np.array([r["W_0.8"] for r in sel]) * 1e3
    ax.scatter(rho, Wk, s=16, color=C[kind], alpha=0.45, zorder=3,
               edgecolors="none")
    keys = sorted(set(np.round(rho, 2)))
    mu = [np.mean(Wk[np.abs(np.round(rho, 2) - k) < 1e-9]) for k in keys]
    ax.plot(keys, mu, color=C[kind], lw=1.6, zorder=4)
    m = (rho > 0) & (Wk > 0)
    if m.sum() > 3 and len(keys) > 2 and np.ptp(np.log(rho[m])) > 0.2:
        sl = np.polyfit(np.log(rho[m]), np.log(Wk[m]), 1)[0]
        ax.text(0.97, 0.05 + 0.118 * n,
                r"$\bar\rho^{\,%.2f}$" % sl, transform=ax.transAxes,
                ha="right", fontsize=7.5, color=C[kind],
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0,
                          alpha=0.85))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"relative density  $\bar\rho$")
ax.set_ylabel(r"$W/\sigma_f$  ($\times 10^{-3}$)")
ax.set_title(r"(b)  work to $\varepsilon=0.8\,\varepsilon_s$",
             fontsize=10.5, loc="left")
ax.grid(which="both", color="#f0f0f0", lw=0.7)
ax.set_axisbelow(True)

# ---------------------------------------------------------------- (c)
ax = ax_c
grid = np.linspace(0.12, 1.0, 50)
for kind in KINDS:
    sel = at_rho(rows, kind)
    if not sel and snaps[kind] is not None:
        sel = [{"Lx": snaps[kind]["Lx"]}]
    curves = []
    for r in sel:
        L = np.asarray(r["Lx"], float)
        if len(L) < 5:
            continue
        x = (np.arange(len(L)) + 1.0) / len(L)
        curves.append(np.interp(grid, x, L))
    if not curves:
        continue
    A = np.array(curves)
    mu, sd = A.mean(axis=0), A.std(axis=0)
    ax.plot(grid, mu, color=C[kind], lw=1.7, zorder=3)
    if len(curves) > 1:
        ax.fill_between(grid, mu - sd, mu + sd, color=C[kind], alpha=0.15,
                        lw=0, zorder=2)
ax.axhline(0.0, color="#999", lw=1.0, ls="--", zorder=1)
ax.set_xlabel("fraction of the break sequence")
ax.set_ylabel(r"excess localization  $L^{*}$")
ax.set_xlim(0.1, 1.0)
ax.set_ylim(-0.19, 0.80)
ax.text(0.98, -0.170, "no more concentrated than chance",
        fontsize=8.0, color="#777", va="bottom", ha="right")
ax.set_title("(c)  how concentrated the damage is", fontsize=10.5, loc="left")
ax.grid(color="#eee", lw=0.8)
ax.set_axisbelow(True)

# ---------------------------------------------------------------- (d)
ax = ax_d
xs, hs, es, nb = [], [], [], []
for i, kind in enumerate(KINDS):
    sel = at_rho(rows, kind)
    if sel:
        vals = [r["Lx"][-1] for r in sel]
        brk = [r["n_breaks"] for r in sel]
    elif snaps[kind] is not None:
        vals = [float(np.asarray(snaps[kind]["Lx"])[-1])]
        brk = [len(np.asarray(snaps[kind]["Lx"]))]
    else:
        continue
    xs.append(i)
    hs.append(float(np.mean(vals)))
    es.append(float(np.std(vals)))
    nb.append(float(np.mean(brk)))
    ax.scatter(np.full(len(vals), i) + np.linspace(-0.14, 0.14, len(vals)),
               vals, s=14, color="#222", alpha=0.40, zorder=5,
               edgecolors="none")
if hs:
    ax.bar(xs, hs, 0.58, yerr=es, color=[C[KINDS[i]] for i in xs], alpha=0.85,
           capsize=3, error_kw=dict(lw=1.0, ecolor="#444"), zorder=3)
    top = max(h + e for h, e in zip(hs, es))
    ax.set_ylim(0, top * 1.16)
ax.axhline(0.0, color="#999", lw=1.0, ls="--", zorder=1)
ax.set_xticks(xs)
# the break count goes under the name rather than over the bar, where it
# would land on an error bar or a seed point
ax.set_xticklabels(["%s\n(%.0f)" % (SHORT[KINDS[i]], n)
                    for i, n in zip(xs, nb)], fontsize=9)
ax.set_ylabel(r"$L^{*}$ at failure")
ax.set_title("(d)  excess localization at failure", fontsize=10.5,
             loc="left")
ax.grid(axis="y", color="#eee", lw=0.8)
ax.set_axisbelow(True)

fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.005),
           ncol=2, handlelength=1.8, columnspacing=1.6)

out = os.path.join(RES, "localization.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
plt.close(fig)
print("wrote", out)

# ================================================================== figure 2
# The damage maps.  Four specimens down the page, three stages of the break
# sequence across it, every cell square and tightly packed.
W2, H2 = 6.4, 7.45
CELL = 1.62
PAD = 0.05
blk_w = 3 * CELL + 2 * PAD
x0 = 0.42 / W2
y_top = (H2 - 0.62) / H2

fig = plt.figure(figsize=(W2, H2))
# one heading for the three columns: spelled out over each one it would be
# wider than the cell and the three would run together
fig.text(x0 + blk_w / (2.0 * W2), (H2 - 0.17) / H2,
         "fraction of the break sequence completed",
         ha="center", va="top", fontsize=10)
for i, kind in enumerate(KINDS):
    s = snaps[kind]
    if s is None:
        continue
    nodes, els, th = s["nodes"], s["elements"], s["thickness"]
    broken, sig, U = s["broken"], s["sigma"], s["u"]
    steps, levels = s["steps"], s["levels"]
    lw_scale = 2.4 / max(float(th.max()), 1e-12)
    for j in range(3):
        rect = [x0 + j * (CELL + PAD) / W2,
                y_top - (i + 1) * CELL / H2 - i * PAD / H2,
                CELL / W2, CELL / H2]
        axc = fig.add_axes(rect)
        k = int(steps[j])
        u = U[j].reshape(-1, 3)[:, :2]
        amp = 0.065 / max(float(np.abs(u[:, 1]).max()), 1e-12)
        pos = nodes + amp * u
        sg = sig[j]
        dead = set(int(b) for b in broken[:k + 1])
        segs, cols, lws, dxy, dlw = [], [], [], [], []
        for m, (a, b) in enumerate(els):
            if m in dead:
                dxy.append(0.5 * (pos[a] + pos[b]))
                dlw.append(max(float(th[m]) * lw_scale, 0.4))
            else:
                segs.append([pos[a], pos[b]])
                cols.append(CMAP(NORM(float(np.nan_to_num(sg[m], nan=0.0)))))
                lws.append(max(float(th[m]) * lw_scale, 0.3))
        axc.add_collection(LineCollection(segs, colors=cols, linewidths=lws))
        if dxy:
            d = np.array(dxy)
            axc.scatter(d[:, 0], d[:, 1], s=[14 + 8 * w for w in dlw],
                        facecolors="none", edgecolors="#b0202f",
                        linewidths=1.0, zorder=6)
        axc.set_xlim(-0.05, 1.05)
        axc.set_ylim(-0.05, 1.16)
        axc.set_aspect("equal")
        axc.set_xticks([])
        axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_edgecolor(C[kind])
            sp.set_linewidth(1.2)
        if i == 0:
            axc.set_title("%d%%" % round(100 * float(levels[j])),
                          fontsize=10, pad=5)
        if j == 0:
            axc.text(-0.055, 0.5, "%s  %s" % (ROMAN[i], SHORT[kind]),
                     transform=axc.transAxes, rotation=90, va="center",
                     ha="center", fontsize=9.5, color=C[kind])
        axc.text(0.035, 0.965, "%d broken" % (k + 1), transform=axc.transAxes,
                 ha="left", va="top", fontsize=8.0, color="#444")

cax = fig.add_axes([x0 + blk_w / W2 + 0.026, y_top - 0.52, 0.016, 0.30])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax)
cb.set_label(r"$\sigma/\sigma_f$  of a surviving ligament", fontsize=9.5)
cb.ax.tick_params(labelsize=8.5)

out = os.path.join(RES, "damagemaps.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
plt.close(fig)
print("wrote", out)

for kind in KINDS:
    sel = at_rho(rows, kind)
    if sel:
        print("  %-8s n=%2d  L*=%.3f +/- %.3f   raw L=%.3f   breaks=%.1f"
              % (kind, len(sel), np.mean([r["Lx"][-1] for r in sel]),
                 np.std([r["Lx"][-1] for r in sel]),
                 np.mean([r["L"][-1] for r in sel]),
                 np.mean([r["n_breaks"] for r in sel])))
