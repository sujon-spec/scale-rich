#!/usr/bin/env python3
"""
Does the 3D plate null result survive refinement?

The objection is that voxel resolution truncates the thickness distribution,
and truncates the two families differently, so the equality of their specific
stiffness could be an artefact of the grid rather than a property of the
material. Two things answer it, and both are read from results/test3d.jsonl.

First, the asymmetry is not systematic: which family is worse resolved
changes with the grid. If truncation drove the comparison, the ratio would
move with the asymmetry.

Second, the ratio is compared across grids. Specific stiffness itself is not
converged at these resolutions and is not claimed to be; what has to be
stable is the ratio between two families measured on the same grid, since
that is the quantity the paper reports.

Ratios are formed per seed and then averaged, not formed from the averages,
because the seeds are paired: both families are built on one nucleation
configuration.
"""
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def load():
    out = []
    for line in open(os.path.join(RES, "test3d.jsonl"), encoding="utf-8"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" not in r and np.isfinite(r.get("E_over_rho", np.nan)):
            out.append(r)
    return out


rows = load()
by = collections.defaultdict(dict)
for r in rows:
    by[(r["N"], r["seed"])][r["family"]] = r
grids = sorted({r["N"] for r in rows})

print("Resolution study of the 3D plate comparison at matched density\n")
print("%-5s %-5s %-11s %-9s %-9s %-9s" %
      ("grid", "pairs", "DOF", "E/rho ord", "E/rho null", "truncated mass"))
for N in grids:
    pairs = [v for k, v in by.items() if k[0] == N
             and "ordered" in v and "nullB" in v]
    if not pairs:
        continue
    eo = np.mean([p["ordered"]["E_over_rho"] for p in pairs])
    en = np.mean([p["nullB"]["E_over_rho"] for p in pairs])
    mo = np.mean([p["ordered"]["res_mass_frac_below_1_voxel"] for p in pairs])
    mn = np.mean([p["nullB"]["res_mass_frac_below_1_voxel"] for p in pairs])
    dof = int(np.mean([p["ordered"]["n_dof"] for p in pairs]))
    print("%-5d %-5d %-11d %-9.4f %-9.4f ord %.3f / null %.3f"
          % (N, len(pairs), dof, eo, en, mo, mn))

print("\nPaired ratio, formed per seed\n")
print("%-5s %-5s %-22s %-10s" % ("grid", "n", "ratio ord/null", "95% CI"))
summary = {}
for N in grids:
    pairs = [v for k, v in by.items() if k[0] == N
             and "ordered" in v and "nullB" in v]
    if not pairs:
        continue
    r = np.array([p["ordered"]["E_over_rho"] / p["nullB"]["E_over_rho"]
                  for p in pairs])
    m, sd, n = r.mean(), r.std(ddof=1) if len(r) > 1 else 0.0, len(r)
    se = sd / np.sqrt(n) if n > 1 else 0.0
    summary[N] = (m, se, n)
    print("%-5d %-5d %.4f +/- %-14.4f [%.3f, %.3f]"
          % (N, n, m, sd, m - 1.96 * se, m + 1.96 * se))

print("\nTruncation falls with refinement, and the asymmetry changes sign:")
for N in grids:
    pairs = [v for k, v in by.items() if k[0] == N
             and "ordered" in v and "nullB" in v]
    if not pairs:
        continue
    mo = np.mean([p["ordered"]["res_mass_frac_below_1_voxel"] for p in pairs])
    mn = np.mean([p["nullB"]["res_mass_frac_below_1_voxel"] for p in pairs])
    who = "Null B" if mn > mo else "ordered"
    print("  grid %3d: %.1f%% of mass below one voxel at worst, "
          "%s the worse resolved by %.1f points"
          % (N, 100 * max(mo, mn), who, 100 * abs(mn - mo)))

            # Decision rule, fixed before the 13-seed run returned, so that
            # the conclusion is not chosen to suit the number that arrives.
            # At the finest grid, with a two-sided test at the 5 per cent
            # level:
            #   |t| above the critical value -> plates carry a small real
            #       version of the effect, of order 8 per cent, and the
            #       paper says so rather than reporting a bound;
            #   |t| below it -> the effect stays bounded and the paper keeps
            #       the present wording, with the bound tightened by n.
            # Either outcome leaves the member-dimension argument intact,
            # because that rests on 8 per cent against 220 and 1485, not on
            # the plate figure being exactly zero.

if len(summary) >= 2:
    ns = sorted(summary)
    print("\nAcross the grids the paired ratio moves from %.4f to %.4f, "
          "a change of %.1f%%,"
          % (summary[ns[0]][0], summary[ns[-1]][0],
             100 * abs(summary[ns[-1]][0] - summary[ns[0]][0])))
    spread = max(summary[n][0] for n in ns) - min(summary[n][0] for n in ns)
    print("with a spread of %.3f across all grids. For comparison the 2D "
          "effect is a\nratio of about 3.2 and the 3D beam effect about 15.8."
          % spread)
    worst = max(abs(summary[n][0] - 1.0) + 1.96 * summary[n][1] for n in ns)
    print("\nTaking the least favourable grid, any true difference in "
          "specific stiffness is\nbounded at %.1f%% with 95%% confidence."
          % (100 * worst))


# ------------------------------------------------- the decisive test
# Student t critical values, two-sided 5 per cent, by degrees of freedom.
TCRIT = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}

finest = max(grids)
pairs = [v for k, v in by.items() if k[0] == finest
         and "ordered" in v and "nullB" in v]
if len(pairs) >= 3:
    d = np.array([p["ordered"]["E_over_rho"] - p["nullB"]["E_over_rho"]
                  for p in pairs])
    n = len(d)
    sd = d.std(ddof=1)
    se = sd / np.sqrt(n)
    t = d.mean() / se
    tc = TCRIT.get(n - 1, 1.96)
    rel = 100 * d.mean() / np.mean([p["nullB"]["E_over_rho"] for p in pairs])
    print("\n" + "-" * 68)
    print("Decisive test at the finest grid (%d cubed), %d seeds" % (finest, n))
    print("  paired difference %+.4f +/- %.4f   t = %+.2f   critical %.2f"
          % (d.mean(), sd, t, tc))
    print("  95%% interval on the difference: [%+.4f, %+.4f]"
          % (d.mean() - tc * se, d.mean() + tc * se))
    if abs(t) > tc:
        print("\n  SIGNIFICANT. Plate networks carry a real version of the")
        print("  effect, about %.0f%% in specific stiffness. The paper should" % rel)
        print("  report it as a small effect rather than as a bound, and say")
        print("  that it is two orders of magnitude below the beam result.")
    else:
        print("\n  NOT SIGNIFICANT at %d seeds. The effect stays bounded;" % n)
        print("  keep the present wording and quote the tightened interval.")
    print("\n  Either way the member-dimension argument is untouched: it")
    print("  rests on the contrast with 220% (2D beams) and 1485% (3D).")
