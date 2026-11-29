"""
Which descriptor explains the family effect?

The families differ in stiffness by a factor of several at matched density,
matched thickness distribution and matched connectivity.  Something
structural must account for it.  Candidates:

  s      stretching fraction of the strain energy  (a mechanical read-out)
  phi_c  mass fraction kept, thickest first, before the retained subnetwork
         spans the sample  (a purely geometric read-out, no FE needed)
  Z      connectivity  (the classical answer -- held fixed here by design)

The test: fit log E against log rho plus a descriptor plus family dummies.
If a descriptor absorbs the family effect, the dummies collapse to zero.
A descriptor that does that, and needs no finite-element solve, is a design
rule.
"""

import json
import os
from itertools import combinations

import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
FAMS = ["ordered", "nullA", "nullB", "reversed"]


def load(name):
    rows = []
    p = os.path.join(RES, name)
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
            rows.append(r)
    return rows


def ols(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    n, p = X.shape
    r2 = 1 - ss_res / ss_tot
    adj = 1 - (1 - r2) * (n - 1) / max(n - p, 1)
    s2 = ss_res / max(n - p, 1)
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    return coef, se, r2, adj, np.sqrt(s2)


def main():
    rows = [r for r in load("campaign.jsonl")
            if np.isfinite(r.get("E_tensile", np.nan))
            and r["E_tensile"] > 0 and r.get("rho", 0) > 0
            and np.isfinite(r.get("phi_c", np.nan))
            and np.isfinite(r.get("stretch_frac", np.nan))]
    print("usable specimens: %d" % len(rows))
    fams_present = [f for f in FAMS if any(r["family"] == f for r in rows)]
    print("families present: %s" % ", ".join(fams_present))

    y = np.log(np.array([r["E_tensile"] for r in rows]))
    lrho = np.log(np.array([r["rho"] for r in rows]))
    lphi = np.log(np.array([r["phi_c"] for r in rows]))
    s = np.array([r["stretch_frac"] for r in rows])
    Z = np.array([r["Z"] for r in rows])
    one = np.ones(len(rows))
    D = np.column_stack([[1.0 if r["family"] == f else 0.0 for r in rows]
                         for f in fams_present[1:]]) if len(fams_present) > 1 \
        else np.zeros((len(rows), 0))

    print("\n" + "=" * 76)
    print("MODEL COMPARISON   dependent variable: log E")
    print("=" * 76)
    print("%-44s %-8s %-8s %s" % ("model", "R2", "adj R2", "resid sd"))
    models = {
        "log rho": np.column_stack([one, lrho]),
        "log rho + family dummies": np.column_stack([one, lrho, D]),
        "log rho + Z": np.column_stack([one, lrho, Z]),
        "log rho + s": np.column_stack([one, lrho, s]),
        "log rho + log phi_c": np.column_stack([one, lrho, lphi]),
        "log rho + log phi_c + s": np.column_stack([one, lrho, lphi, s]),
        "log rho * log phi_c (with interaction)":
            np.column_stack([one, lrho, lphi, lrho * lphi]),
        "log rho * log phi_c + family dummies":
            np.column_stack([one, lrho, lphi, lrho * lphi, D]),
    }
    fitted = {}
    for name, X in models.items():
        coef, se, r2, adj, sd = ols(X, y)
        fitted[name] = (coef, se, r2, adj, sd)
        print("%-44s %-8.4f %-8.4f %.4f" % (name, r2, adj, sd))

    print("\n" + "=" * 76)
    print("DOES phi_c ABSORB THE FAMILY EFFECT?")
    print("=" * 76)
    base = np.column_stack([one, lrho])
    cf, se, *_ = ols(np.column_stack([base, D]), y)
    print("  family coefficients WITHOUT phi_c (reference = %s):" % fams_present[0])
    for i, f in enumerate(fams_present[1:]):
        print("     %-10s %+.3f +- %.3f" % (f, cf[2 + i], se[2 + i]))
    Xp = np.column_stack([one, lrho, lphi, lrho * lphi, D])
    cf2, se2, *_ = ols(Xp, y)
    print("  family coefficients WITH log phi_c and its interaction:")
    for i, f in enumerate(fams_present[1:]):
        print("     %-10s %+.3f +- %.3f" % (f, cf2[4 + i], se2[4 + i]))
    print("  -> if these shrink toward zero, phi_c carries the family effect.")

    print("\n" + "=" * 76)
    print("THE DESIGN RELATION    E = A * rho^p * phi_c^q")
    print("=" * 76)
    coef, se, r2, adj, sd = ols(np.column_stack([one, lrho, lphi]), y)
    print("  p (density)   = %+.3f +- %.3f" % (coef[1], se[1]))
    print("  q (backbone)  = %+.3f +- %.3f" % (coef[2], se[2]))
    print("  log A         = %+.3f      R2 = %.4f" % (coef[0], r2))
    print("  i.e.  E ~ rho^%.2f * phi_c^%.2f" % (coef[1], coef[2]))

    # per-family exponent against mean phi_c
    print("\n" + "=" * 76)
    print("PER-CONDITION: density exponent n against mean phi_c and mean s")
    print("=" * 76)
    pts = []
    conds = sorted({(r["family"], r["alpha"]) for r in rows})
    for fam, a in conds:
        sub = [r for r in rows if r["family"] == fam and r["alpha"] == a]
        if len(sub) < 20:
            continue
        lr = np.log([r["rho"] for r in sub])
        le = np.log([r["E_tensile"] for r in sub])
        A = np.column_stack([np.ones(len(sub)), lr])
        c, *_ = np.linalg.lstsq(A, le, rcond=None)
        pts.append((fam, a, float(np.mean([r["phi_c"] for r in sub])),
                    float(np.mean([r["stretch_frac"] for r in sub])), float(c[1])))
    if pts:
        phi = np.array([p[2] for p in pts])
        ss = np.array([p[3] for p in pts])
        nn = np.array([p[4] for p in pts])
        print("  corr(n, phi_c) = %+.3f      corr(n, s) = %+.3f   (%d conditions)"
              % (np.corrcoef(phi, nn)[0, 1], np.corrcoef(ss, nn)[0, 1], len(pts)))
        A = np.column_stack([np.ones(len(phi)), phi])
        c, se2, r2b, *_ = ols(A, nn)
        print("  n = %.3f %+.3f * phi_c        R2 = %.3f" % (c[0], c[1], r2b))
        print("     at phi_c -> 0 : n = %.2f   (stretching limit is 1)" % c[0])
        print("     at phi_c -> 1 : n = %.2f   (bending limit is 3)" % (c[0] + c[1]))
        print("\n  %-10s %-6s %-9s %-9s %s" % ("family", "alpha", "phi_c", "s", "n"))
        for fam, a, p_, s_, n_ in sorted(pts, key=lambda t: t[2]):
            print("  %-10s %-6.1f %-9.3f %-9.3f %.3f" % (fam, a, p_, s_, n_))

    json.dump({"n_specimens": len(rows)},
              open(os.path.join(RES, "analysis2.json"), "w"))


if __name__ == "__main__":
    main()
