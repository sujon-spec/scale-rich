"""
Analysis of the production campaign.

Headline question: at matched relative density, matched thickness
distribution and matched connectivity, does the ORDER in which the scales
are laid down move a scale-rich network between the bending-dominated and
stretching-dominated limits?

Gibson & Ashby: E ~ rho^1 for stretching, E ~ rho^3 for bending.  Classical
Maxwell counting says connectivity decides which.  Here connectivity is held
fixed by construction, so if n moves, connectivity is not the control
variable.
"""

import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

FAM_ORDER = ["ordered", "nullA", "nullB", "reversed"]
FAM_LABEL = {"ordered": "ordered", "nullA": "Null A", "nullB": "Null B",
             "reversed": "reversed"}


def load(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "error" in r:
                continue
            rows.append(r)
    return rows


def fit_exponent(rho, E):
    rho = np.asarray(rho, float)
    E = np.asarray(E, float)
    ok = np.isfinite(rho) & np.isfinite(E) & (rho > 0) & (E > 0)
    if ok.sum() < 6:
        return np.nan, np.nan, np.nan
    lr, le = np.log(rho[ok]), np.log(E[ok])
    A = np.column_stack([np.ones(ok.sum()), lr])
    coef, *_ = np.linalg.lstsq(A, le, rcond=None)
    pred = A @ coef
    r2 = 1 - ((le - pred) ** 2).sum() / ((le - le.mean()) ** 2).sum()
    # standard error on the slope
    resid = le - pred
    s2 = (resid ** 2).sum() / max(ok.sum() - 2, 1)
    sxx = ((lr - lr.mean()) ** 2).sum()
    se = np.sqrt(s2 / sxx) if sxx > 0 else np.nan
    return float(coef[1]), float(se), float(r2)


def main():
    rows = load(os.path.join(RES, "campaign.jsonl"))
    print("campaign rows: %d" % len(rows))
    if not rows:
        return

    alphas = sorted({r["alpha"] for r in rows})

    # ---------------------------------------------------------------- 1
    print("\n" + "=" * 78)
    print("1.  DENSITY-SCALING EXPONENT   E ~ rho^n")
    print("    Gibson & Ashby: n = 1 stretching-dominated, n = 3 bending-dominated")
    print("=" * 78)
    hdr = "%-10s" % "family" + "".join("   alpha=%.1f      " % a for a in alphas)
    print(hdr)
    table = {}
    for fam in FAM_ORDER:
        line = "%-10s" % FAM_LABEL[fam]
        for a in alphas:
            sub = [r for r in rows if r["family"] == fam and r["alpha"] == a]
            n, se, r2 = fit_exponent([r["rho"] for r in sub],
                                     [r["E_tensile"] for r in sub])
            table[(fam, a)] = (n, se, r2)
            line += "  %.2f+-%.2f(%.2f)" % (n, se, r2)
        print(line)

    # ---------------------------------------------------------------- 2
    print("\n" + "=" * 78)
    print("2.  STRETCHING FRACTION OF THE STRAIN ENERGY  (free-sided tension)")
    print("    s = 1 fully stretching, s = 0 fully bending")
    print("=" * 78)
    print("%-10s" % "family" + "".join("   alpha=%.1f  " % a for a in alphas))
    for fam in FAM_ORDER:
        line = "%-10s" % FAM_LABEL[fam]
        for a in alphas:
            sub = [r["stretch_frac"] for r in rows
                   if r["family"] == fam and r["alpha"] == a
                   and np.isfinite(r.get("stretch_frac", np.nan))]
            line += "   %.3f+-%.3f" % (np.mean(sub), np.std(sub)) if sub else "      --    "
        print(line)

    # ---------------------------------------------------------------- 3
    print("\n" + "=" * 78)
    print("3.  CONNECTIVITY  --  is it really held fixed?")
    print("=" * 78)
    print("%-10s %-16s %-16s %-16s" % ("family", "Z (frame node)", "Z_core",
                                       "k_mean (ligament)"))
    for fam in FAM_ORDER:
        sub = [r for r in rows if r["family"] == fam]
        g = lambda k: (np.nanmean([r.get(k, np.nan) for r in sub]),
                       np.nanstd([r.get(k, np.nan) for r in sub]))
        print("%-10s %6.3f +- %-6.3f %6.3f +- %-6.3f %6.3f +- %-6.3f"
              % ((FAM_LABEL[fam],) + g("Z") + g("Z_core") + g("mean_degree")))

    # ---------------------------------------------------------------- 4
    print("\n" + "=" * 78)
    print("4.  BACKBONE THRESHOLD phi_c  --  mass kept, thickest first,")
    print("    before the retained subnetwork spans the sample")
    print("=" * 78)
    print("%-10s" % "family" + "".join("   alpha=%.1f  " % a for a in alphas))
    for fam in FAM_ORDER:
        line = "%-10s" % FAM_LABEL[fam]
        for a in alphas:
            sub = [r["phi_c"] for r in rows
                   if r["family"] == fam and r["alpha"] == a
                   and np.isfinite(r.get("phi_c", np.nan))]
            line += "   %.3f+-%.3f" % (np.mean(sub), np.std(sub)) if sub else "      --    "
        print(line)

    # ---------------------------------------------------------------- 5
    print("\n" + "=" * 78)
    print("5.  THE COLLAPSE  --  does the stretching fraction predict n?")
    print("=" * 78)
    pts = []
    for fam in FAM_ORDER:
        for a in alphas:
            n, se, r2 = table[(fam, a)]
            sub = [r["stretch_frac"] for r in rows
                   if r["family"] == fam and r["alpha"] == a
                   and np.isfinite(r.get("stretch_frac", np.nan))]
            if sub and np.isfinite(n):
                pts.append((float(np.mean(sub)), n, fam, a))
    if len(pts) > 3:
        s = np.array([p[0] for p in pts])
        nn = np.array([p[1] for p in pts])
        rr = np.corrcoef(s, nn)[0, 1]
        A = np.column_stack([np.ones(len(s)), s])
        coef, *_ = np.linalg.lstsq(A, nn, rcond=None)
        print("  n = %.2f %+.2f * s      Pearson r = %.3f   (n points = %d)"
              % (coef[0], coef[1], rr, len(s)))
        print("  extrapolated: s=0 -> n = %.2f (bending limit 3)   "
              "s=1 -> n = %.2f (stretching limit 1)"
              % (coef[0], coef[0] + coef[1]))
        print("\n  %-10s %-7s %-9s %s" % ("family", "alpha", "s", "n"))
        for sv, nv, fam, a in sorted(pts):
            print("  %-10s %-7.1f %-9.3f %.2f" % (FAM_LABEL[fam], a, sv, nv))

    # ---------------------------------------------------------------- 6
    print("\n" + "=" * 78)
    print("6.  MATCHED-DENSITY COMPARISON  (nearest target rho)")
    print("=" * 78)
    for rt in (0.15, 0.30):
        print("  rho ~ %.2f" % rt)
        print("    %-10s %-7s %-12s %-12s %-10s %-10s %s"
              % ("family", "alpha", "rho", "E", "E/rho", "s", "phi_c"))
        for fam in FAM_ORDER:
            for a in alphas:
                sub = [r for r in rows if r["family"] == fam and r["alpha"] == a
                       and abs(r["rho_target"] - rt) < 1e-9]
                if not sub:
                    continue
                g = lambda k: np.nanmean([r.get(k, np.nan) for r in sub])
                print("    %-10s %-7.1f %-12.4f %-12.5g %-10.4g %-10.3f %.3f"
                      % (FAM_LABEL[fam], a, g("rho"), g("E_tensile"),
                         g("E_tensile") / g("rho"), g("stretch_frac"), g("phi_c")))
        print()

    json.dump({"exponents": {"%s|%.1f" % k: v for k, v in table.items()}},
              open(os.path.join(RES, "analysis.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
