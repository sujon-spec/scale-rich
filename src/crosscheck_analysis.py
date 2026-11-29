"""
Every number quoted in the cross-check section, recomputed from
results/crosscheck.jsonl.

The exponent comparison is done two ways.  Fitting log E against log rho
separately for each model gives two exponents whose standard errors are large
enough to hide a bias the size of the effect the paper reports.  But the two
models see the *same* specimens, so the paired statistic is available and is
far sharper: writing

    log E_frame = log E_cont + log(ratio),

a least-squares fit of log(ratio) on log(rho) has slope exactly
n_frame - n_cont.  The specimen-to-specimen scatter in modulus, which is what
inflates the separate fits, cancels in the ratio.
"""

import json
import os

import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")


def load():
    out = []
    for line in open(os.path.join(RES, "crosscheck.jsonl"), encoding="utf-8"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" in r:
            continue
        if not all(np.isfinite(r.get(k, np.nan)) and r[k] > 0
                   for k in ("E_frame", "E_cont", "rho")):
            continue
        out.append(r)
    return out


def fit(x, y):
    """slope, standard error of slope."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    A = np.column_stack([np.ones(n), x])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ c
    s2 = float(resid @ resid) / max(n - 2, 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    return float(c[1]), float(np.sqrt(cov[1, 1]))


rows = load()
ratio = np.array([r["E_frame"] / r["E_cont"] for r in rows])
rho = np.array([r["rho"] for r in rows])
Ef = np.array([r["E_frame"] for r in rows])

print("usable paired specimens : %d" % len(rows))
print("density range           : %.3f to %.3f" % (rho.min(), rho.max()))
print("modulus range (frame)   : %.2e to %.2e  (%.1f decades)"
      % (Ef.min(), Ef.max(), np.log10(Ef.max() / Ef.min())))
print()
print("ratio E_frame / E_continuum")
print("  median %.3f   IQR [%.3f, %.3f]"
      % (np.median(ratio), np.percentile(ratio, 25), np.percentile(ratio, 75)))
print("  mean   %.3f +/- %.3f (sd)" % (ratio.mean(), ratio.std(ddof=1)))
within15 = np.mean(np.abs(np.log(ratio)) <= np.log(1.15))
print("  within +/-15%%          : %.0f%% of specimens" % (100 * within15))

# the worst outlier, and the same statistics without it
iw = int(np.argmax(np.abs(np.log(ratio))))
print("  largest departure      : %.2fx at rho=%.3f (%s, seed %d)"
      % (ratio[iw], rho[iw], rows[iw]["family"], rows[iw]["seed"]))
keep = np.ones(len(rows), bool)
keep[iw] = False
print("  excluding it           : mean %.3f +/- %.3f over %d specimens"
      % (ratio[keep].mean(), ratio[keep].std(ddof=1), keep.sum()))

r_disagree = np.corrcoef(np.abs(np.log(ratio)), np.log(Ef))[0, 1]
print("  r(|log ratio|, log E)  : %+.2f" % r_disagree)

print("\nexponent bias, paired within specimen")
print("  (slope of log(ratio) against log(rho) = n_frame - n_cont)")
for fam in ("ordered", "nullA", None):
    sel = [i for i, r in enumerate(rows) if fam is None or r["family"] == fam]
    if len(sel) < 5:
        continue
    b, se = fit(np.log(rho[sel]), np.log(ratio[sel]))
    name = fam if fam else "both"
    print("  %-8s n=%2d   dn = %+.3f +/- %.3f   (|dn| < %.2f at 95%%)"
          % (name, len(sel), b, se, abs(b) + 1.96 * se))

print("\nexponent fitted separately on each model (the weaker comparison)")
for fam in ("ordered", "nullA"):
    sel = [i for i, r in enumerate(rows) if r["family"] == fam]
    if len(sel) < 5:
        continue
    nf, sf = fit(np.log(rho[sel]), np.log(Ef[sel]))
    Ec = np.array([rows[i]["E_cont"] for i in sel])
    nc, sc = fit(np.log(rho[sel]), np.log(Ec))
    print("  %-8s n=%2d   frame %.2f +/- %.2f   continuum %.2f +/- %.2f"
          % (fam, len(sel), nf, sf, nc, sc))

print("\nmesh fidelity")
fid = np.array([r.get("area_fidelity", np.nan) for r in rows], float)
fid = fid[np.isfinite(fid)]
print("  accepted meshes reproduce the solid area to within %.2e"
      % np.max(np.abs(fid - 1.0)))

# failures, for the honest sentence in the paper
allrows = [json.loads(l) for l in open(os.path.join(RES, "crosscheck.jsonl"),
                                       encoding="utf-8") if l.strip()]
err = [r for r in allrows if "error" in r]
to = [r for r in err if r["error"].startswith("Timeout")]
print("\nattempted %d, usable %d, failed %d (%d gmsh timeouts, %d void mesh)"
      % (len(allrows), len(rows), len(err), len(to), len(err) - len(to)))
