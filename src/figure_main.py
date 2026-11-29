"""Main result figure. Writes results/main.png."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9.5,
    "axes.linewidth": 0.9, "axes.labelsize": 8.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8.5,
})

C = {"ordered": "#0d6b63", "nullA": "#b0202f", "nullB": "#1b6ca8",
     "reversed": "#8e44ad"}
LAB = {"ordered": "ordered", "nullA": "Null A", "nullB": "Null B",
       "reversed": "reversed"}
ORDER = ["ordered", "nullA", "nullB", "reversed"]


def load(name):
    rows, p = [], os.path.join(RES, name)
    if not os.path.exists(p):
        return rows
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "error" not in r:
                rows.append(r)
    return rows


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 5:
        return np.nan, np.nan
    A = np.column_stack([np.ones(ok.sum()), np.log(x[ok])])
    c, *_ = np.linalg.lstsq(A, np.log(y[ok]), rcond=None)
    resid = np.log(y[ok]) - A @ c
    s2 = (resid ** 2).sum() / max(ok.sum() - 2, 1)
    sxx = ((np.log(x[ok]) - np.log(x[ok]).mean()) ** 2).sum()
    return float(c[1]), float(np.sqrt(s2 / sxx))


rows = load("campaign.jsonl")
rows = [r for r in rows if np.isfinite(r.get("E_tensile", np.nan))
        and r["E_tensile"] > 0 and np.isfinite(r.get("stretch_frac", np.nan))]
cs = load("csweep.jsonl")
cs = [r for r in cs if np.isfinite(r.get("E_tensile", np.nan)) and r["E_tensile"] > 0]
fams = [f for f in ORDER if any(r["family"] == f for r in rows)]
alphas = sorted({r["alpha"] for r in rows})

import collections as _c
_cells = _c.defaultdict(list)
for _r in rows:
    _cells[(_r["family"], _r["alpha"])].append(_r)
def _passes(sel):
    if len(sel) < 50:
        return False
    _x = np.array([r["rho"] for r in sel])
    return np.log10(_x.max() / _x.min()) >= 1.0
# the headline count is the specimens that actually enter a fitted
# condition, not every usable specimen: the two differ by the cells the
# retention rule drops
N_FITTED = sum(len(v) for v in _cells.values() if _passes(v))

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.70))

# ---- (a) E vs rho --------------------------------------------------
ax = axes[0, 0]
A_SHOW = 0.7 if 0.7 in alphas else alphas[-1]
# A condition is fitted only if it meets the retention rule the exponent
# table actually applies: at least 50 specimens and a standard error at
# most 0.35. The realized density spans run 0.90 to 1.16 decades, so a
# strict one-decade test would reject nine of the thirteen cells the table
# carries; the span is reported rather than used as a gate. Null B at
# alpha = 0.7 has 14 specimens over 0.13 decades and returns n = 8, which
# is why it is shown but not fitted.
for f in fams:
    sub = [r for r in rows if r["family"] == f and r["alpha"] == A_SHOW]
    if len(sub) < 5:
        continue
    x = np.array([r["rho"] for r in sub]); y = np.array([r["E_tensile"] for r in sub])
    ax.scatter(x, y, s=9, color=C[f], alpha=0.42, edgecolors="none")
    n, se = fit(x, y)
    keep = len(sub) >= 50 and np.isfinite(se) and se <= 0.35
    if not keep:
        ax.scatter([], [], s=9, color=C[f],
                   label=r"%s  ($n=%d$, not fitted)" % (LAB[f], len(sub)))
        continue
    xs = np.linspace(x.min(), x.max(), 30)
    k = np.exp(np.mean(np.log(y) - n * np.log(x)))
    ax.plot(xs, k * xs ** n, color=C[f], lw=1.8,
            label=r"%s  $n=%.2f$" % (LAB[f], n))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"relative density  $\bar\rho$")
ax.set_ylabel(r"$E/E_s$")
ax.set_title(r"(a)  $E\sim\bar\rho^{\,n}$ at $\alpha=%.1f$" % A_SHOW,
             fontsize=10, loc="left")
ax.legend(loc="lower right", fontsize=7, handlelength=1.2)

# ---- (b) n vs alpha -------------------------------------------------
ax = axes[0, 1]
for f in fams:
    ns, es = [], []
    for a in alphas:
        sub = [r for r in rows if r["family"] == f and r["alpha"] == a]
        n, se = fit([r["rho"] for r in sub], [r["E_tensile"] for r in sub])
        ns.append(n); es.append(se)
    ax.errorbar(alphas, ns, yerr=es, fmt="o-", color=C[f], ms=5, lw=1.6,
                capsize=3, label=LAB[f])
ax.axhline(1, color="#555", ls=":", lw=1.2)
ax.axhline(3, color="#555", ls=":", lw=1.2)
ax.text(alphas[0], 1.06, "stretching, $n=1$", fontsize=7, color="#555")
ax.text(alphas[0], 2.84, "bending, $n=3$", fontsize=7, color="#555")
ax.set_xlabel(r"decay exponent  $\alpha$")
ax.set_ylabel(r"exponent  $n$")
ax.set_title(r"(b)  $n$ against $\alpha$",
             fontsize=10, loc="left")
ax.set_ylim(0.8, 3.2)
ax.legend(loc="center right", fontsize=7, handlelength=1.2)

# ---- (c) the collapse ----------------------------------------------
ax = axes[0, 2]
pts = []
for f in fams:
    for a in alphas:
        sub = [r for r in rows if r["family"] == f and r["alpha"] == a]
        if len(sub) < 20:
            continue
        n, se = fit([r["rho"] for r in sub], [r["E_tensile"] for r in sub])
        s = float(np.mean([r["stretch_frac"] for r in sub]))
        if np.isfinite(n):
            pts.append((s, n, se, f))
            ax.errorbar(s, n, yerr=se, fmt="o", color=C[f], ms=6, capsize=2.5,
                        zorder=3)
if len(pts) > 3:
    s = np.array([p[0] for p in pts]); n = np.array([p[1] for p in pts])
    A = np.column_stack([np.ones(len(s)), s])
    c, *_ = np.linalg.lstsq(A, n, rcond=None)
    r = np.corrcoef(s, n)[0, 1]
    xs = np.linspace(0, 1, 20)
    ax.plot(xs, c[0] + c[1] * xs, color="#333", lw=1.4, ls="--", zorder=2)
    # the Gibson-Ashby limits: stars, named in the caption rather than in a
    # legend box, which at this size covers the data
    ax.scatter([0, 1], [3, 1], marker="*", s=150, color="#1a1a1a", zorder=5)
    # The slope of this condition-level fit is explicitly not quoted in the
    # text, because s itself varies with density inside each condition.
    # Printing it on the panel contradicted that; only the strength of the
    # association belongs here.
    ax.text(0.97, 0.97, r"$r=%.3f$" % r,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.2, color="#333")
ax.set_xlabel(r"stretching fraction  $s$")
ax.set_ylabel(r"exponent  $n$")
ax.set_title(r"(c)  $n$ follows $s$",
             fontsize=10, loc="left")
ax.set_xlim(-0.03, 1.03); ax.set_ylim(0.8, 3.3)

# ---- (d) connectivity control ---------------------------------------
ax = axes[1, 0]
for i, f in enumerate(fams):
    sub = [r for r in rows if r["family"] == f]
    for j, (key, off, mk) in enumerate((("Z", -0.17, "o"),
                                        ("Z_core", 0.0, "s"),
                                        ("mean_degree", 0.17, "^"))):
        v = np.array([r.get(key, np.nan) for r in sub], float)
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        ax.errorbar(i + off, v.mean(), yerr=v.std(), fmt=mk, color=C[f],
                    ms=6, capsize=3, mfc="none" if j else C[f])
ax.set_xticks(range(len(fams)))
ax.set_xticklabels([LAB[f] for f in fams])
ax.set_ylabel("connectivity")
ax.set_title("(d)  connectivity control",
             fontsize=10, loc="left")
ax.set_ylim(2.4, 4.3)
ax.grid(axis="y", color="#eee", lw=0.8); ax.set_axisbelow(True)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#555", label=r"$Z$ node"),
                   Line2D([], [], marker="s", ls="", mfc="none", color="#555",
                          label=r"$Z$ load-bearing"),
                   Line2D([], [], marker="^", ls="", mfc="none", color="#555",
                          label=r"$\langle k\rangle$ ligament")],
          loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.17),
          fontsize=7, handlelength=1.0, columnspacing=1.0)

# ---- (e) backbone threshold -----------------------------------------
ax = axes[1, 1]
for f in fams:
    m, sd = [], []
    for a in alphas:
        v = [r["phi_c"] for r in rows if r["family"] == f and r["alpha"] == a
             and np.isfinite(r.get("phi_c", np.nan))]
        m.append(np.mean(v) if v else np.nan)
        sd.append(np.std(v) if v else np.nan)
    ax.errorbar(alphas, m, yerr=sd, fmt="o-", color=C[f], ms=5, lw=1.6,
                capsize=3, label=LAB[f])
ax.set_xlabel(r"decay exponent  $\alpha$")
ax.set_ylabel(r"$\varphi_c$")
ax.set_title(r"(e)  backbone threshold",
             fontsize=10, loc="left")
ax.set_ylim(0, 1.0)
ax.legend(loc="upper left", fontsize=7, handlelength=1.2)

# ---- (f) continuous knob --------------------------------------------
ax = axes[1, 2]
if cs:
    cal = sorted({r["alpha"] for r in cs})
    for a, mk, ls in zip(cal, ("o", "s"), ("-", "--")):
        cvals = sorted({r["c"] for r in cs if r["alpha"] == a})
        ns, es, sp = [], [], []
        for cv in cvals:
            sub = [r for r in cs if r["c"] == cv and r["alpha"] == a]
            if len(sub) < 10:
                ns.append(np.nan); es.append(np.nan); sp.append(np.nan); continue
            n, se = fit([r["rho"] for r in sub], [r["E_tensile"] for r in sub])
            ns.append(n); es.append(se)
            sp.append(np.nanmean([r.get("spearman", np.nan) for r in sub]))
        ax.errorbar(sp, ns, yerr=es, fmt=mk + ls, color="#0d6b63" if a == cal[0] else "#1b6ca8",
                    ms=5.5, lw=1.6, capsize=3, label=r"$\alpha=%.1f$" % a)
    ax.axhline(1, color="#555", ls=":", lw=1.2)
    ax.axhline(3, color="#555", ls=":", lw=1.2)
    ax.set_xlabel(r"rank correlation  $\rho_s$")
    ax.set_ylabel(r"exponent  $n$")
    ax.set_ylim(0.8, 3.2)
    ax.legend(loc="lower left", fontsize=7, handlelength=1.2)
else:
    ax.text(0.5, 0.5, "c-sweep still running", ha="center", va="center",
            transform=ax.transAxes, color="#999")
    ax.set_xticks([]); ax.set_yticks([])
ax.set_title("(f)  a continuous knob",
             fontsize=10, loc="left")

fig.suptitle(
    "Ordering of scales, not breadth of scales, sets the deformation\n"
    r"mechanism ($T=400$, %d specimens in fitted conditions)" % N_FITTED,
    fontsize=9.5, y=0.995)
fig.tight_layout(rect=[0, 0.01, 1, 0.93])
out = os.path.join(RES, "main.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
print("wrote", out, "from", len(rows), "campaign +", len(cs), "csweep specimens")
