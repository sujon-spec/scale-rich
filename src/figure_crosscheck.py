"""Frame vs continuum cross-check figure. Writes results/crosscheck.png."""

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

C = {"ordered": "#0d6b63", "nullA": "#b0202f"}
L = {"ordered": "ordered", "nullA": "Null A"}

rows = []
p = os.path.join(RES, "crosscheck.jsonl")
with open(p, encoding="utf-8") as fh:
    for line in fh:
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" in r:
            continue
        if not (np.isfinite(r.get("E_frame", np.nan)) and np.isfinite(r.get("E_cont", np.nan))):
            continue
        if r["E_cont"] <= 0 or r["E_frame"] <= 0:
            continue
        # validity: the meshed area must equal the network's true density
        fid = r.get("area_fidelity", r.get("cont_area", np.nan) / max(r.get("rho", 1), 1e-12))
        if not np.isfinite(fid) or abs(fid - 1.0) > 0.02:
            continue
        rows.append(r)
print("usable cross-check specimens: %d" % len(rows))


def fit(sub, key):
    x = np.array([r["rho"] for r in sub], float)
    y = np.array([r[key] for r in sub], float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 5:
        return np.nan, np.nan
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.column_stack([np.ones(ok.sum()), lx])
    c, *_ = np.linalg.lstsq(A, ly, rcond=None)
    res = ly - A @ c
    s2 = (res ** 2).sum() / max(ok.sum() - 2, 1)
    sxx = ((lx - lx.mean()) ** 2).sum()
    return float(c[1]), float(np.sqrt(s2 / sxx))


fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.80))

# ---- (a) parity ------------------------------------------------------
ax = axes[0]
for f in C:
    sub = [r for r in rows if r["family"] == f]
    if not sub:
        continue
    ax.scatter([r["E_cont"] for r in sub], [r["E_frame"] for r in sub],
               s=42, color=C[f], alpha=0.85, edgecolors="none", label=L[f])
if rows:
    allv = [r["E_cont"] for r in rows] + [r["E_frame"] for r in rows]
    lo, hi = min(allv) * 0.6, max(allv) * 1.6
    ax.plot([lo, hi], [lo, hi], color="#111", lw=1.4, label="1:1")
    ax.plot([lo, hi], [0.85 * lo, 0.85 * hi], color="#888", lw=1.0, ls="--",
            label=r"$\pm15\%$")
    ax.plot([lo, hi], [1.15 * lo, 1.15 * hi], color="#888", lw=1.0, ls="--")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$E/E_s$, continuum (T6)")
ax.set_ylabel(r"$E/E_s$, frame")
ax.set_title("(a)  parity", fontsize=10, loc="left")
ax.legend(loc="upper left", fontsize=7, handlelength=1.4)

# ---- (b) ratio vs density -------------------------------------------
ax = axes[1]
for f in C:
    sub = [r for r in rows if r["family"] == f]
    if not sub:
        continue
    ax.scatter([r["rho"] for r in sub], [r["ratio"] for r in sub],
               s=42, color=C[f], alpha=0.85, edgecolors="none", label=L[f])
ax.axhline(1.0, color="#111", lw=1.3)
if rows:
    rr = np.array([r["ratio"] for r in rows])
    ax.axhspan(rr.mean() - rr.std(), rr.mean() + rr.std(), color="#888",
               alpha=0.15, lw=0)
    ax.text(0.97, 0.04,
            r"median $%.3f$, sd $%.3f$, $n=%d$"
            % (np.median(rr), rr.std(), rr.size),
            transform=ax.transAxes, ha="right", fontsize=6.8,
            color="#333",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0,
                      alpha=0.85))
ax.set_xlabel(r"relative density  $\bar\rho$")
ax.set_ylabel("frame / continuum")
ax.set_ylim(0.55, 1.65)
for r in rows:
    if r["ratio"] > 1.6:
        ax.annotate(r"$%.1f\times$ at $\bar\rho=%.3f$"
                    % (r["ratio"], r["rho"]),
                    xy=(r["rho"], 1.60), xytext=(r["rho"] + 0.03, 1.42),
                    fontsize=7, color="#2c3e50",
                    arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.0))
ax.set_title("(b)  ratio against density", fontsize=10, loc="left")
ax.legend(loc="upper right", fontsize=7, handlelength=1.4,
          borderaxespad=0.3)

# ---- (c) does the conclusion survive? --------------------------------
ax = axes[2]
width = 0.34
labels, fvals, ferr, cvals, cerr = [], [], [], [], []
for f in C:
    sub = [r for r in rows if r["family"] == f]
    nf, sf = fit(sub, "E_frame")
    nc, sc = fit(sub, "E_cont")
    if not np.isfinite(nf):
        continue
    labels.append(L[f]); fvals.append(nf); ferr.append(sf)
    cvals.append(nc); cerr.append(sc)
x = np.arange(len(labels))
ax.bar(x - width / 2, fvals, width, yerr=ferr, capsize=4, color="#5d6d7e",
       label="frame")
ax.bar(x + width / 2, cvals, width, yerr=cerr, capsize=4, color="#117a65",
       label="continuum")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.axhline(1, color="#555", ls=":", lw=1.1)
ax.axhline(3, color="#555", ls=":", lw=1.1)
ax.set_ylabel(r"exponent  $n$")
ax.set_ylim(0, 3.2)
ax.set_title("(c)  no bias", fontsize=10, loc="left")
ax.set_ylim(0, 4.3)   # headroom for the key and the paired bound
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02),
          fontsize=7, handlelength=1.2, columnspacing=1.2)
if fvals:
    d = [abs(a - b) for a, b in zip(fvals, cvals)]
    lr = np.log([r["E_frame"] / r["E_cont"] for r in rows])
    lx = np.log([r["rho"] for r in rows])
    A = np.column_stack([np.ones(len(lx)), lx])
    cc, *_ = np.linalg.lstsq(A, lr, rcond=None)
    res = lr - A @ cc
    s2 = float(res @ res) / max(len(lx) - 2, 1)
    se = float(np.sqrt((s2 * np.linalg.inv(A.T @ A))[1, 1]))
    ax.text(0.5, 0.74,
            r"paired: $\Delta n = %+.2f \pm %.2f$" % (cc[1], se),
            transform=ax.transAxes, ha="center", fontsize=6.8,
            color="#555",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0,
                      alpha=0.9))

fig.suptitle(
    "Beam idealisation against a plane-strain continuum\n"
    r"of the identical geometry ($T=200$, $\alpha=0.5$, six-node triangles)",
    fontsize=9.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.90])
out = os.path.join(RES, "crosscheck.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
print("wrote", out)
if rows:
    rr = np.array([r["ratio"] for r in rows])
    q1, q3 = np.percentile(rr, [25, 75])
    print("  ratio: median %.4f  mean %.4f  sd %.4f  IQR [%.3f, %.3f]  n=%d"
          % (np.median(rr), rr.mean(), rr.std(), q1, q3, rr.size))
    fid = np.array([r.get("area_fidelity",
                          r["cont_area"] / r["rho"]) for r in rows])
    print("  area fidelity: min %.6f  max %.6f" % (fid.min(), fid.max()))
    for f in C:
        sub = [r for r in rows if r["family"] == f]
        if len(sub) < 5:
            continue
        nf, sf = fit(sub, "E_frame"); nc, sc = fit(sub, "E_cont")
        print("  %-8s n_frame = %.2f +- %.2f   n_continuum = %.2f +- %.2f"
              % (f, nf, sf, nc, sc))
