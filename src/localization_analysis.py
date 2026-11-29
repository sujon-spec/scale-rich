"""
Numbers for the localization section, and the LaTeX for its two tables.
Writes results/localization_analysis.json and prints the tables.
"""

import json
import os

import numpy as np

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

KINDS = ["square", "hex", "nullB", "ordered"]
NAME = {"square": "square lattice", "hex": "hexagonal lattice",
        "nullB": "Null B", "ordered": "ordered"}
RHO_MAIN = 0.16

rows = []
for line in open(os.path.join(RES, "localization.jsonl"), encoding="utf-8"):
    if not line.strip():
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    if (r.get("rho_target") and
            abs(r.get("rho", 0) - r["rho_target"]) / r["rho_target"] > 0.02):
        continue
    if "error" not in r and r.get("n_breaks", 0) > 2:
        # recompute the toughness from the stored envelope so that specimens
        # whose first break lands past the cut-off are not scored as zero
        import localization as _lz
        r["W_0.8"] = _lz.toughness_at(np.asarray(r["eps"], float),
                                      np.asarray(r["sig"], float), 0.8)
        rows.append(r)

out = {"n_rows": len(rows)}


def pick(kind, rho=None):
    return [r for r in rows if r["kind"] == kind
            and (rho is None or abs(r["rho_target"] - rho) < 1e-9)]


print("specimens: %d\n" % len(rows))
print("At rho = %.2f" % RHO_MAIN)
print("%-10s %4s %14s %14s %12s %10s" % ("kind", "n", "L* (M=6)", "raw L",
                                         "breaks", "rho"))
main = {}
for k in KINDS:
    sel = pick(k, RHO_MAIN)
    if not sel:
        continue
    lx = np.array([r["Lx"][-1] for r in sel])
    lr = np.array([r["L"][-1] for r in sel])
    nb = np.array([r["n_breaks"] for r in sel], float)
    rho = np.array([r["rho"] for r in sel])
    main[k] = {"n": len(sel), "Lx": lx.mean(), "Lx_sd": lx.std(),
               "L": lr.mean(), "breaks": nb.mean(), "breaks_sd": nb.std(),
               "rho": rho.mean(), "rho_sd": rho.std()}
    print("%-10s %4d  %6.3f +/- %.3f  %6.3f        %5.1f +/- %4.1f  %.4f"
          % (k, len(sel), lx.mean(), lx.std(), lr.mean(), nb.mean(), nb.std(),
             rho.mean()))
out["main"] = main

# Welch t between the two scale-rich families, pooled over density
print("\nPooled over all densities, ordered against Null B")
pool = {}
for k in ("nullB", "ordered"):
    sel = pick(k)
    pool[k] = {"Lx": np.array([r["Lx"][-1] for r in sel]),
               "breaks": np.array([r["n_breaks"] for r in sel], float)}
    print("  %-8s n=%3d  L*=%.3f +/- %.3f   breaks=%.1f +/- %.1f"
          % (k, len(sel), pool[k]["Lx"].mean(), pool[k]["Lx"].std(),
             pool[k]["breaks"].mean(), pool[k]["breaks"].std()))
if "nullB" in pool and "ordered" in pool:
    a, b = pool["ordered"]["Lx"], pool["nullB"]["Lx"]
    t = (b.mean() - a.mean()) / np.sqrt(b.var(ddof=1) / len(b)
                                        + a.var(ddof=1) / len(a))
    out["pooled"] = {"Lx_ordered": float(a.mean()), "Lx_nullB": float(b.mean()),
                     "t": float(t), "n_ordered": len(a), "n_nullB": len(b),
                     "breaks_ordered": float(pool["ordered"]["breaks"].mean()),
                     "breaks_nullB": float(pool["nullB"]["breaks"].mean())}
    print("  Welch t (Null B above ordered) = %.2f" % t)

# density scaling of toughness
print("\nToughness scaling, W(0.8 eps_s) ~ rho^m")
tough = {}
for k in KINDS:
    sel = [r for r in pick(k) if r.get("W_0.8", 0) > 0]
    if len(sel) < 4:
        continue
    x = np.log([r["rho"] for r in sel])
    y = np.log([r["W_0.8"] for r in sel])
    m, c = np.polyfit(x, y, 1)
    tough[k] = {"m": float(m), "n": len(sel)}
    print("  %-10s m = %.2f   (%d specimens)" % (k, m, len(sel)))
out["toughness"] = tough

# strip-count robustness
print("\nRobustness of L* to the number of strips")
rob = {}
print("%-10s %8s %8s %8s" % ("kind", "M=4", "M=6", "M=8"))
for k in KINDS:
    sel = pick(k, RHO_MAIN)
    if not sel:
        continue
    v4 = np.mean([r["Lx_M4"] for r in sel if "Lx_M4" in r])
    v6 = np.mean([r["Lx"][-1] for r in sel])
    v8 = np.mean([r["Lx_M8"] for r in sel if "Lx_M8" in r])
    rob[k] = {"M4": float(v4), "M6": float(v6), "M8": float(v8)}
    print("%-10s %8.3f %8.3f %8.3f" % (k, v4, v6, v8))
out["robust"] = rob

json.dump(out, open(os.path.join(RES, "localization_analysis.json"), "w"),
          indent=1)

BS = chr(92)
print("\n" + "=" * 62 + "\nLaTeX: tab:loc\n")
print(BS + "begin{tabular}{lccc}")
print(BS + "toprule")
print("specimen & excess localization $L^{*}_f$ & ligaments broken & "
      r"$\rhob$" + BS * 2)
print(BS + "midrule")
for k in KINDS:
    if k not in main:
        continue
    m = main[k]
    print("%-22s & $%.3f%spm%.3f$ & $%.1f%spm%.1f$ & $%.3f$%s"
          % (NAME[k], m["Lx"], BS, m["Lx_sd"], m["breaks"], BS,
             m["breaks_sd"], m["rho"], BS * 2))
print(BS + "bottomrule")
print(BS + "end{tabular}")

print("\n" + "=" * 62 + "\nLaTeX: tab:locM\n")
print(BS + "begin{tabular}{lccc}")
print(BS + "toprule")
print("specimen & $M=4$ & $M=6$ & $M=8$" + BS * 2)
print(BS + "midrule")
for k in KINDS:
    if k not in rob:
        continue
    r = rob[k]
    print("%-22s & $%.3f$ & $%.3f$ & $%.3f$%s"
          % (NAME[k], r["M4"], r["M6"], r["M8"], BS * 2))
print(BS + "bottomrule")
print(BS + "end{tabular}")
