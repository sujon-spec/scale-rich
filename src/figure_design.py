"""Mechanism and design figure. Writes results/design.png."""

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
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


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


def fit(sub, yk="E_tensile"):
    x = np.array([r.get("rho", np.nan) for r in sub], float)
    y = np.array([r.get(yk, np.nan) for r in sub], float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 40:
        return np.nan, np.nan
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.column_stack([np.ones(ok.sum()), lx])
    c, *_ = np.linalg.lstsq(A, ly, rcond=None)
    res = ly - A @ c
    s2 = (res ** 2).sum() / max(ok.sum() - 2, 1)
    sxx = ((lx - lx.mean()) ** 2).sum()
    return float(c[1]), float(np.sqrt(s2 / sxx))


tg = load("targeted.jsonl")
dmg = load("damage.jsonl")

RULES = ["by_length", "by_degree", "by_age", "random", "anti_degree", "anti_length"]
RLAB = {"by_age": "by age", "by_length": "by length",
        "by_degree": "by degree", "random": "random",
        "anti_length": "anti-length", "anti_degree": "anti-degree"}
AOFF = {"anti_degree": (0, 12), "anti_length": (0, -14),
        "random": (0, 12), "by_length": (12, -13),
        "by_degree": (0, 12), "by_age": (-14, -13)}
RCOL = {"by_age": "#0d6b63", "by_length": "#117a65", "by_degree": "#16a085",
        "random": "#7f8c8d", "anti_degree": "#6c3483", "anti_length": "#4a235a"}

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.80))

# ---- (a) targeted rules: n -----------------------------------------
ax = axes[0]
alphas = sorted({r["alpha"] for r in tg}) if tg else []
A_SHOW = None          # rules are pooled across alpha
present = []
for i, rule in enumerate(RULES):
    sub = [r for r in tg if r.get("rule") == rule]
    if len(sub) < 40:
        continue
    n, se = fit(sub)
    if not np.isfinite(n):
        continue
    present.append((i, rule, n, se))
    ax.errorbar(i, n, yerr=se, fmt="o", color=RCOL[rule], ms=8, capsize=4, zorder=3)
if present:
    ax.set_xticks([p[0] for p in present])
    ax.set_xticklabels([RLAB[p[1]] for p in present], fontsize=7,
                       rotation=38, ha="right",
                       rotation_mode="anchor")
    ax.axhline(1, color="#555", ls=":", lw=1.1)
    ax.axhline(3, color="#555", ls=":", lw=1.1)
    ax.text(len(present) - 0.4, 1.05, "stretching", fontsize=7, color="#555", ha="right")
    ax.text(len(present) - 0.4, 2.86, "bending", fontsize=7, color="#555", ha="right")
    ax.set_ylim(0.8, 3.2)
else:
    ax.text(0.5, 0.5, "targeted campaign still running", ha="center",
            va="center", transform=ax.transAxes, color="#999")
ax.set_ylabel(r"exponent  $n$")
ax.set_title("(a)  where the material goes", fontsize=10, loc="left")
ax.grid(axis="y", color="#eee", lw=0.8)
ax.set_axisbelow(True)

# ---- (b) imposed correlation vs mechanism --------------------------
ax = axes[1]
pts = []
for rule in RULES:
    sub = [r for r in tg if r.get("rule") == rule]
    if len(sub) < 40:
        continue
    n, se = fit(sub)
    tl = np.nanmean([r.get("tau_vs_length", np.nan) for r in sub])
    s = np.nanmean([r.get("stretch_frac", np.nan) for r in sub])
    if np.isfinite(n) and np.isfinite(tl):
        pts.append((tl, n, se, s, rule))
        ax.errorbar(tl, n, yerr=se, fmt="o", color=RCOL[rule], ms=9,
                    capsize=3, zorder=3)
        dx, dy = AOFF.get(rule, (0, 11))
        ax.annotate(RLAB[rule].split(chr(10))[0], (tl, n),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=7, ha="center",
                    va="bottom" if dy > 0 else "top",
                    color=RCOL[rule])
if len(pts) > 3:
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    A = np.column_stack([np.ones(len(x)), x])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = np.corrcoef(x, y)[0, 1]
    xs = np.linspace(-1, 1, 20)
    ax.plot(xs, c[0] + c[1] * xs, color="#333", lw=1.3, ls="--", zorder=2)
    # a legend box anywhere in this panel lands on one of the six rule
    # labels, so the correlation goes in the one empty corner
    ax.text(0.97, 0.88, r"$r=%.3f$" % r, transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color="#333")
    ax.set_xlim(-1.1, 1.1)
ax.axhline(1, color="#555", ls=":", lw=1.1)
ax.axhline(3, color="#555", ls=":", lw=1.1)
ax.set_xlabel(r"imposed correlation  $\rho_s(\tau,\ \ell)$")
ax.set_ylabel(r"exponent  $n$")
ax.set_title("(b)  an intervention", fontsize=10, loc="left")
ax.set_ylim(0.8, 3.2)

# ---- (c) damage vs mechanism ---------------------------------------
ax = axes[2]
FC = {"ordered": "#0d6b63", "nullA": "#b0202f", "nullB": "#1b6ca8",
      "reversed": "#8e44ad"}
FL = {"ordered": "ordered", "nullA": "Null A", "nullB": "Null B",
      "reversed": "reversed"}
got = False
conds = {}
for r in dmg:
    if not (np.isfinite(r.get("plain_n_break_at_peak", np.nan))
            and np.isfinite(r.get("stretch_frac", np.nan))):
        continue
    k = (r.get("family"), r.get("alpha"), r.get("rho_target"))
    conds.setdefault(k, []).append(r)
xs_all, ys_all = [], []
for f in ("ordered", "nullA", "nullB", "reversed"):
    px, py, pe = [], [], []
    for (fam, a, rt), sub in conds.items():
        if fam != f or len(sub) < 5:
            continue
        nb = np.array([max(r["plain_n_break_at_peak"], 1) for r in sub], float)
        px.append(float(np.mean([r["stretch_frac"] for r in sub])))
        py.append(float(nb.mean()))
        pe.append(float(nb.std() / np.sqrt(len(nb))))
    if not px:
        continue
    got = True
    ax.errorbar(px, py, yerr=pe, fmt="o", color=FC[f], ms=8, capsize=3,
                label=FL[f], zorder=3)
    xs_all += px
    ys_all += py
if got:
    xa = np.array(xs_all); ya = np.array(ys_all)
    rr = np.corrcoef(xa, np.log(ya))[0, 1]
    A = np.column_stack([np.ones(xa.size), xa])
    c, *_ = np.linalg.lstsq(A, np.log(ya), rcond=None)
    gx = np.linspace(xa.min(), xa.max(), 20)
    ax.plot(gx, np.exp(c[0] + c[1] * gx), color="#333", lw=1.4, ls="--",
            label=r"$r=%.3f$" % rr, zorder=2)
    ax.set_yscale("log")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5, handlelength=1.1,
              columnspacing=1.0, borderaxespad=0.3)
else:
    ax.text(0.5, 0.5, "damage campaign still running", ha="center",
            va="center", transform=ax.transAxes, color="#999")
ax.set_xlabel(r"stretching fraction  $s$")
ax.set_ylabel("elements broken")
ax.set_title("(c)  damage follows too", fontsize=10, loc="left")

fig.suptitle("Mechanism and design rule: thickness must track the spans",
             fontsize=9.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.92])
out = os.path.join(RES, "design.png")
fig.savefig(out, dpi=400, facecolor="white")
# vector copy for the journal package; the raster one stays for previews
fig.savefig(out[:-4] + ".pdf", facecolor="white")
print("wrote", out, "| targeted %d, damage %d" % (len(tg), len(dmg)))
