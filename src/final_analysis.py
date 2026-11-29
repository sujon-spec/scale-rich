"""
Paper-ready numbers from all four campaigns.

  campaign.jsonl   families x alpha x density x seed
  csweep.jsonl     the ordering knob swept continuously
  targeted.jsonl   thickness assigned by a chosen geometric rule
  damage.jsonl     brittle progressive failure

Writes results/final.json and prints every number the paper would quote.
"""

import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")


def load(name, require=("E_tensile",)):
    rows, p = [], os.path.join(RES, name)
    if not os.path.exists(p):
        return rows
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "error" in r:
                continue
            if all(np.isfinite(r.get(k, np.nan)) for k in require):
                rows.append(r)
    return rows


MIN_N = 50          # specimens per condition
MIN_SPAN = 1.0      # required span in log(rho); a narrow sweep cannot fix n
MAX_SE = 0.35       # reject exponents that are not actually determined


def fit_n(sub, xk="rho", yk="E_tensile"):
    """Fit n, returning NaN unless the condition is actually well sampled."""
    x = np.array([r.get(xk, np.nan) for r in sub], float)
    y = np.array([r.get(yk, np.nan) for r in sub], float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < MIN_N:
        return np.nan, np.nan, np.nan
    if np.log(x[ok]).max() - np.log(x[ok]).min() < MIN_SPAN:
        return np.nan, np.nan, np.nan
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.column_stack([np.ones(ok.sum()), lx])
    c, *_ = np.linalg.lstsq(A, ly, rcond=None)
    resid = ly - A @ c
    s2 = (resid ** 2).sum() / max(ok.sum() - 2, 1)
    sxx = ((lx - lx.mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
    se = float(np.sqrt(s2 / sxx))
    if not np.isfinite(se) or se > MAX_SE:
        return np.nan, np.nan, np.nan
    return float(c[1]), se, float(r2)


def sect(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


out = {}

# ------------------------------------------------------------------ 1
camp = load("campaign.jsonl")
sect("1.  FAMILIES:  density exponent n, stretching fraction s, backbone phi_c")
print("  specimens: %d" % len(camp))
fams = [f for f in ("ordered", "nullA", "nullB", "reversed")
        if any(r["family"] == f for r in camp)]
alphas = sorted({r["alpha"] for r in camp})
print("  %-10s %-6s %-7s %-16s %-14s %-14s %s"
      % ("family", "alpha", "N", "n (density exp)", "s (stretch)", "phi_c", "Z"))
fam_tab = []
for f in fams:
    for a in alphas:
        sub = [r for r in camp if r["family"] == f and r["alpha"] == a]
        if len(sub) < 10:
            continue
        n, se, r2 = fit_n(sub)
        if not np.isfinite(n):
            continue
        g = lambda k: (np.nanmean([r.get(k, np.nan) for r in sub]),
                       np.nanstd([r.get(k, np.nan) for r in sub]))
        s_m, s_s = g("stretch_frac"); p_m, p_s = g("phi_c"); z_m, _ = g("Z")
        fam_tab.append({"family": f, "alpha": a, "N": len(sub), "n": n, "n_se": se,
                        "r2": r2, "s": s_m, "s_sd": s_s, "phi_c": p_m,
                        "phi_c_sd": p_s, "Z": z_m})
        print("  %-10s %-6.1f %-7d %.2f +- %-9.2f %.3f +- %-6.3f %.3f +- %-6.3f %.3f"
              % (f, a, len(sub), n, se, s_m, s_s, p_m, p_s, z_m))
out["families"] = fam_tab

if fam_tab:
    zs = np.array([t["Z"] for t in fam_tab])
    print("\n  CONNECTIVITY SPREAD across every condition: Z = %.3f to %.3f "
          "(range %.1f%% of the mean)"
          % (zs.min(), zs.max(), 100 * (zs.max() - zs.min()) / zs.mean()))
    ns = np.array([t["n"] for t in fam_tab])
    print("  EXPONENT SPREAD over the same conditions:  n = %.2f to %.2f "
          "(range %.0f%% of the mean)"
          % (np.nanmin(ns), np.nanmax(ns),
             100 * (np.nanmax(ns) - np.nanmin(ns)) / np.nanmean(ns)))

# ------------------------------------------------------------------ 2
sect("2.  THE COLLAPSE:  n against s, and against phi_c")
if len(fam_tab) > 4:
    s = np.array([t["s"] for t in fam_tab]); n = np.array([t["n"] for t in fam_tab])
    p = np.array([t["phi_c"] for t in fam_tab])
    ok = np.isfinite(s) & np.isfinite(n)
    A = np.column_stack([np.ones(ok.sum()), s[ok]])
    c, *_ = np.linalg.lstsq(A, n[ok], rcond=None)
    print("  n = %.3f %+.3f s        Pearson r = %+.3f   (%d conditions)"
          % (c[0], c[1], np.corrcoef(s[ok], n[ok])[0, 1], ok.sum()))
    print("     s -> 0 gives n = %.2f   (Gibson & Ashby bending limit: 3)" % c[0])
    print("     s -> 1 gives n = %.2f   (Gibson & Ashby stretching limit: 1)"
          % (c[0] + c[1]))
    print("  corr(n, phi_c) = %+.3f" % np.corrcoef(p[ok], n[ok])[0, 1])
    out["collapse"] = {"intercept": float(c[0]), "slope": float(c[1]),
                       "r": float(np.corrcoef(s[ok], n[ok])[0, 1])}

    # mean ligament length is an outcome of the ordering too, and it tracks n.
    # Check whether s still carries the signal once it is controlled for.
    ml = []
    for t in fam_tab:
        sub = [r for r in camp if r["family"] == t["family"]
               and r["alpha"] == t["alpha"]]
        ml.append(np.nanmean([r.get("mean_length", np.nan) for r in sub]))
    ml = np.array(ml)
    ok2 = ok & np.isfinite(ml)
    if ok2.sum() > 5:
        print("\n  COLLINEARITY CHECK (mean ligament length also tracks n):")
        print("    corr(n, mean ligament length) = %+.3f"
              % np.corrcoef(ml[ok2], n[ok2])[0, 1])
        X = np.column_stack([np.ones(ok2.sum()), s[ok2], ml[ok2]])
        coef, *_ = np.linalg.lstsq(X, n[ok2], rcond=None)
        pred = X @ coef
        r2 = 1 - ((n[ok2] - pred) ** 2).sum() / ((n[ok2] - n[ok2].mean()) ** 2).sum()
        resid = n[ok2] - pred
        s2 = (resid ** 2).sum() / max(ok2.sum() - 3, 1)
        try:
            se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        except np.linalg.LinAlgError:
            se = np.full(3, np.nan)
        print("    n = %.2f %+.2f*s %+.2f*len     R2 = %.3f"
              % (coef[0], coef[1], coef[2], r2))
        print("      s coefficient   %+.3f +- %.3f  (t = %.1f)"
              % (coef[1], se[1], coef[1] / se[1] if se[1] else np.nan))
        print("      len coefficient %+.3f +- %.3f  (t = %.1f)"
              % (coef[2], se[2], coef[2] / se[2] if se[2] else np.nan))
        print("    NOTE: mean length is an OUTCOME of the ordering, not a nuisance")
        print("    variable. The targeted campaign below is the causal test.")

# ------------------------------------------------------------------ 3
cs = load("csweep.jsonl")
sect("3.  THE ORDERING KNOB, SWEPT CONTINUOUSLY")
print("  specimens: %d" % len(cs))
csw = []
if cs:
    print("  %-7s %-7s %-7s %-16s %-13s %-13s %s"
          % ("alpha", "c", "N", "n", "spearman", "s", "phi_c"))
    for a in sorted({r["alpha"] for r in cs}):
        for cv in sorted({r["c"] for r in cs if r["alpha"] == a}, reverse=True):
            sub = [r for r in cs if r["alpha"] == a and r["c"] == cv]
            if len(sub) < 10:
                continue
            n, se, r2 = fit_n(sub)
            g = lambda k: np.nanmean([r.get(k, np.nan) for r in sub])
            row = {"alpha": a, "c": cv, "N": len(sub), "n": n, "n_se": se,
                   "spearman": g("spearman"), "s": g("stretch_frac"),
                   "phi_c": g("phi_c"), "Z": g("Z")}
            csw.append(row)
            print("  %-7.1f %-7.2f %-7d %.2f +- %-9.2f %+.3f        %.3f         %.3f"
                  % (a, cv, len(sub), n, se, row["spearman"], row["s"], row["phi_c"]))
    if csw:
        zz = np.array([r["Z"] for r in csw])
        print("\n  Z across the whole knob sweep: %.3f to %.3f (%.1f%% spread)"
              % (zz.min(), zz.max(), 100 * (zz.max() - zz.min()) / zz.mean()))
out["csweep"] = csw

# ------------------------------------------------------------------ 4
tg = load("targeted.jsonl")
sect("4.  TARGETED ASSIGNMENT:  which correlation does the mechanics want?")
print("  specimens: %d" % len(tg))
tgt = []
if tg:
    print("  %-13s %-6s %-6s %-15s %-12s %-12s %s"
          % ("rule", "alpha", "N", "n", "s", "phi_c", "sp(tau,len)"))
    for rule in ("by_age", "by_length", "by_degree", "random", "anti_degree",
                 "anti_length"):
        for a in sorted({r["alpha"] for r in tg}):
            sub = [r for r in tg if r["rule"] == rule and r["alpha"] == a]
            if len(sub) < 10:
                continue
            n, se, r2 = fit_n(sub)
            g = lambda k: np.nanmean([r.get(k, np.nan) for r in sub])
            row = {"rule": rule, "alpha": a, "N": len(sub), "n": n, "n_se": se,
                   "s": g("stretch_frac"), "phi_c": g("phi_c"),
                   "tau_len": g("tau_vs_length"), "Z": g("Z")}
            tgt.append(row)
            print("  %-13s %-6.1f %-6d %.2f +- %-8.2f %.3f        %.3f        %+.3f"
                  % (rule, a, len(sub), n, se, row["s"], row["phi_c"], row["tau_len"]))
out["targeted"] = tgt

# ------------------------------------------------------------------ 5
dmg = load("damage.jsonl", require=("rho",))
sect("5.  DAMAGE:  how much breaks before peak load")
print("  specimens: %d" % len(dmg))
dm_tab = []
if dmg:
    print("  %-10s %-6s %-6s %-18s %-16s %-10s %s"
          % ("family", "alpha", "N", "breaks before peak", "F_max", "s", "phi_c"))
    for f in ("ordered", "nullA", "nullB", "reversed"):
        for a in sorted({r["alpha"] for r in dmg}):
            sub = [r for r in dmg if r["family"] == f and r["alpha"] == a
                   and np.isfinite(r.get("plain_n_break_at_peak", np.nan))]
            if len(sub) < 4:
                continue
            nb = np.array([r["plain_n_break_at_peak"] for r in sub], float)
            fm = np.array([r.get("plain_F_max", np.nan) for r in sub], float)
            g = lambda k: np.nanmean([r.get(k, np.nan) for r in sub])
            row = {"family": f, "alpha": a, "N": len(sub),
                   "n_break": float(nb.mean()), "n_break_sd": float(nb.std()),
                   "F_max": float(np.nanmean(fm)), "s": g("stretch_frac"),
                   "phi_c": g("phi_c")}
            dm_tab.append(row)
            print("  %-10s %-6.1f %-6d %6.1f +- %-9.1f %-16.4g %-10.3f %.3f"
                  % (f, a, len(sub), row["n_break"], row["n_break_sd"],
                     row["F_max"], row["s"], row["phi_c"]))
    if len(dm_tab) > 3:
        s = np.array([r["s"] for r in dm_tab]); nb = np.array([r["n_break"] for r in dm_tab])
        ok = np.isfinite(s) & np.isfinite(nb) & (nb > 0)
        if ok.sum() > 3:
            print("\n  corr(log breaks-before-peak, s) = %+.3f  over %d conditions"
                  % (np.corrcoef(s[ok], np.log(nb[ok]))[0, 1], ok.sum()))
out["damage"] = dm_tab

json.dump(out, open(os.path.join(RES, "final.json"), "w"), indent=2)
print("\nwrote results/final.json")
