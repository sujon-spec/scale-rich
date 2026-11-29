"""Master-curve figure. Writes results/theory.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import theory as th

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
    "axes.linewidth": 0.9, "axes.labelsize": 8.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 8.5,
})

SRC = {
    "ordered":   ("#0d6b63", "o", "scale-rich, ordered"),
    "nullA":     ("#b0202f", "o", "scale-rich, Null A"),
    "nullB":     ("#1b6ca8", "o", "scale-rich, Null B"),
    "reversed":  ("#8e44ad", "o", "scale-rich, reversed"),
    "by_length": ("#117a65", "D", "targeted: by length"),
    "by_degree": ("#16a085", "D", "targeted: by degree"),
    "by_age":    ("#0e6655", "D", "targeted: by age"),
    "random":    ("#7f8c8d", "D", "targeted: random"),
    "anti_degree": ("#6c3483", "D", "targeted: anti-degree"),
    "anti_length": ("#4a235a", "D", "targeted: anti-length"),
    "square":    ("#1a1a1a", "*", "square lattice (anchor)"),
    "honeycomb": ("#2c3e50", "*", "hex honeycomb (anchor)"),
    "cknob":     ("#34495e", "^", "ordering knob sweep"),
}


def load_all():
    rows = []
    for name in ("campaign.jsonl", "targeted.jsonl", "csweep.jsonl"):
        p = os.path.join(RES, name)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "error" in r:
                    continue
                if "rule" in r:
                    r["family"] = r["rule"]
                    r["alpha"] = "pooled"      # pool rules across alpha
                elif "c" in r and "family" not in r:
                    r["family"] = "cknob"
                    r["alpha"] = "c%.2f" % r["c"]
                rows.append(r)
    return rows


rows = load_all()
refs = th.reference_lattices()
WINDOW = 60
pts = th.local_exponents(rows, window=WINDOW, step=30)
refpts = th.local_exponents(refs, window=4, step=2)
allpts = pts + refpts
# sensitivity of the headline numbers to the window size
for w in (40, 60, 80):
    p2 = th.local_exponents(rows, window=w, step=max(w // 2, 10)) + refpts
    if len(p2) > 8:
        r2 = th.test_prediction(p2)
        s2 = np.array([p["s"] for p in p2]); n2 = np.array([p["n"] for p in p2])
        c2, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(s2)), s2]), n2,
                                 rcond=None)
        print("  window %3d: N=%3d  free fit n = %.3f %+.3f s   RMSE %.3f"
              % (w, r2["N"], c2[0], c2[1], r2["rmse"]))
res = th.test_prediction(allpts)

fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.15))

# ---- (a) the master curve -------------------------------------------
ax = axes[0]
xs = np.linspace(0, 1, 50)
ax.plot(xs, 3 - 2 * xs, color="#111", lw=2.0, zorder=2,
        label=r"prediction  $n = 3 - 2s$  (no free parameters)")
ax.fill_between(xs, 3 - 2 * xs - res["rmse"], 3 - 2 * xs + res["rmse"],
                color="#111", alpha=0.08, zorder=1, lw=0)

seen = set()
for p in allpts:
    src = p["group"].split("|")[0]
    if src not in SRC:
        continue
    col, mk, lab = SRC[src]
    ax.errorbar(p["s"], p["n"], yerr=p["n_se"], fmt=mk, color=col,
                ms=11 if mk == "*" else 6, capsize=2,
                zorder=4 if mk == "*" else 3,
                label=lab if src not in seen else None, alpha=0.9)
    seen.add(src)

ax.set_xlabel(r"stretching fraction  $s$")
ax.set_ylabel(r"exponent  $n$")
ax.set_xlim(-0.04, 1.04)
ax.set_ylim(0.62, 3.3)
ax.set_title("(a)  one curve, two limits",
             fontsize=10, loc="left")
ax.annotate("bending\nlimit", xy=(0.02, 2.96), xytext=(0.10, 2.58),
            fontsize=7, color="#555",
            arrowprops=dict(arrowstyle="->", color="#bbb", lw=0.9))
ax.annotate("stretching\nlimit", xy=(0.98, 1.02), xytext=(0.70, 0.85),
            fontsize=7, color="#555", ha="center",
            arrowprops=dict(arrowstyle="->", color="#bbb", lw=0.9))
ax.text(0.02, 0.72, "ordering moves\na material\nalong this line",
        fontsize=7, color="#555", va="bottom")
KEY_H, KEY_L = ax.get_legend_handles_labels()

# ---- (b) residuals ---------------------------------------------------
ax = axes[1]
for p in allpts:
    src = p["group"].split("|")[0]
    if src not in SRC:
        continue
    col, mk, lab = SRC[src]
    ax.scatter(p["s"], p["n"] - (3 - 2 * p["s"]), marker=mk,
               s=120 if mk == "*" else 34, color=col,
               zorder=4 if mk == "*" else 3, alpha=0.9)
ax.axhline(0, color="#111", lw=1.6)
ax.axhspan(-res["rmse"], res["rmse"], color="#111", alpha=0.08, lw=0)
ax.set_xlabel(r"stretching fraction,  $s$")
ax.set_ylabel(r"$n-(3-2s)$")
ax.set_xlim(-0.04, 1.04)
ax.set_ylim(-0.9, 0.9)
ax.set_title("(b)  residuals", fontsize=10, loc="left")
free = None
s = np.array([p["s"] for p in allpts]); n = np.array([p["n"] for p in allpts])
A = np.column_stack([np.ones(len(s)), s])
c, *_ = np.linalg.lstsq(A, n, rcond=None)
ax.text(0.5, -0.84,
        "free fit  $n = %.2f %+.2f\\,s$\n"
        "RMSE $= %.3f$, %d windows"
        % (c[0], c[1], res["rmse"], res["N"]),
        fontsize=6.8, ha="center", va="bottom", color="#222")

# ---- (c) the failed second prediction --------------------------------
ax = axes[2]
mdl = r"$s/(1-s)=(A/B)\,\bar\rho^{\,2}$"


def slope_of(sub):
    xx = np.log([r["rho"] for r in sub])
    ss = np.array([r["stretch_frac"] for r in sub])
    yy = np.log(ss / (1 - ss))
    AA = np.column_stack([np.ones(len(xx)), xx])
    cc, *_ = np.linalg.lstsq(AA, yy, rcond=None)
    return xx, yy, float(cc[1]), cc


hc = [r for r in refs if r["family"] == "honeycomb"
      and 0.001 < r["stretch_frac"] < 0.999]
if len(hc) > 3:
    xh, yh, sl, ch = slope_of(hc)
    ax.scatter(np.exp(xh), np.exp(yh), s=90, marker="*", color="#2c3e50",
               zorder=4)
    xg2 = np.linspace(xh.min(), xh.max(), 20)
    ax.plot(np.exp(xg2), np.exp(ch[0] + ch[1] * xg2), color="#2c3e50", lw=1.5)
    ax.text(np.exp(xg2[-1]), np.exp(ch[0] + ch[1] * xg2[-1]) * 0.30,
            "honeycomb  %.2f" % sl, color="#2c3e50", fontsize=7.2,
            ha="right", va="top", zorder=7,
            bbox=dict(fc="white", ec="none", alpha=1.0, pad=1.0))

SLOPE_OFF = {"ordered": (2.4, "bottom"), "nullA": (0.40, "top")}
SLOPE_LAB = {"ordered": "ordered", "nullA": "Null A"}
for fam, col in (("ordered", "#0d6b63"), ("nullA", "#b0202f")):
    sub = [r for r in rows if r.get("family") == fam and r.get("alpha") == 0.5
           and np.isfinite(r.get("stretch_frac", np.nan))
           and 0.02 < r["stretch_frac"] < 0.98 and r.get("rho", 0) > 0]
    if len(sub) < 30:
        continue
    xf, yf, sl, cf = slope_of(sub)
    ax.scatter(np.exp(xf), np.exp(yf), s=11, color=col, alpha=0.4,
               edgecolors="none")
    xg3 = np.linspace(xf.min(), xf.max(), 20)
    ax.plot(np.exp(xg3), np.exp(cf[0] + cf[1] * xg3), color=col, lw=1.8)
    mul, va = SLOPE_OFF[fam]
    ax.text(np.exp(xg3[-1]), np.exp(cf[0] + cf[1] * xg3[-1]) * mul,
            "%s  %.2f" % (SLOPE_LAB[fam], sl), color=col, fontsize=7.2,
            ha="right", va=va)

xg = np.array([0.02, 0.5])
ax.plot(xg, 0.9 * (xg / 0.02) ** 2 * 0.02, color="#111", ls="--", lw=1.4,
        label="model slope 2")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"relative density  $\bar\rho$")
ax.set_ylabel(r"$s/(1-s)$")
ax.set_title("(c)  where it fails", fontsize=10, loc="left")
ax.legend(loc="lower right", fontsize=6.8, handlelength=1.4,
          borderaxespad=0.3)

fig.suptitle(
    "Stretching and bending compliances in series give "
    r"$n = 3 - 2s$;"
    "\nthe relation holds, the lumped form does not",
    fontsize=9.5, y=0.995)
fig.legend(KEY_H, KEY_L, loc="lower center", ncol=3, fontsize=7.5,
           handletextpad=0.5, columnspacing=1.6, labelspacing=0.4,
           bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=[0, 0.255, 1, 0.93])
out = os.path.join(RES, "theory.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
print("wrote", out)
print("  windows: %d   RMSE vs prediction: %.3f   free fit: %.3f %+.3f s"
      % (res["N"], res["rmse"], c[0], c[1]))
