#!/usr/bin/env python3
"""Check that every headline number in main.tex still matches the data, then
zip the Overleaf project. The zip is only written when every number is found.

This is the gate that stops the manuscript and the campaigns drifting apart:
the numbers are recomputed from results/*.jsonl, not read from a note.
"""
import collections
import json
import os
import pathlib
import shutil
import zipfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
tex = (HERE / "main.tex").read_text(encoding="utf-8")

checks = []


def want(label, value, fmt):
    s = fmt % value
    checks.append((label, s, s in tex))


def rows(name):
    out = []
    for line in open(RES / name, encoding="utf-8"):
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.column_stack([np.ones(len(x)), x])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ c
    s2 = float(r @ r) / max(len(x) - 2, 1)
    return float(c[1]), float(np.sqrt((s2 * np.linalg.inv(A.T @ A))[1, 1]))


# ---------------------------------------------- Table 1, the exponent table
camp = [r for r in rows("campaign.jsonl")
        if "error" not in r and r.get("E_tensile", 0) > 0]
cells = collections.defaultdict(list)
for r in camp:
    cells[(r["family"], r["alpha"])].append(r)
for (fam, a), sel in sorted(cells.items()):
    if len(sel) < 50:
        continue
    n, se = slope([r["rho"] for r in sel], [r["E_tensile"] for r in sel])
    want("exponent %s a=%.1f" % (fam, a), (n, se), r"$%.2f\pm%.2f$")

# ------------------------------------------------- the connectivity control
Z = {k: np.mean([r["Z"] for r in sel if np.isfinite(r.get("Z", np.nan))])
     for k, sel in cells.items() if len(sel) >= 50}
want("Z lowest condition mean", min(Z.values()), "%.3f")
want("Z highest condition mean", max(Z.values()), "%.3f")

# ------------------------------------------------------------ cross-check
cc = [r for r in rows("crosscheck.jsonl")
      if "error" not in r and r.get("E_cont", 0) > 0 and r.get("E_frame", 0) > 0]
ratio = np.array([r["E_frame"] / r["E_cont"] for r in cc])
want("cross-check specimens", len(cc), "$%d$")
want("cross-check median ratio", np.median(ratio), "$%.3f$")

# ------------------------------------------------------- beam construction
bt = [r for r in rows("beamtest.jsonl") if "error" not in r and r.get("E", 0) > 0]
pairs = collections.defaultdict(dict)
for r in bt:
    pairs[(r["dim"], r["rho_target"], r["seed"])][r["family"]] = r
med = {}
for dim in (2, 3):
    v = [p["ordered"]["E_over_rho"] / p["shuffled"]["E_over_rho"]
         for k, p in pairs.items()
         if k[0] == dim and "ordered" in p and "shuffled" in p]
    med[dim] = float(np.median(v))
    want("beam ratio %dD" % dim, med[dim], "$%.1f$")
want("matched pairs, both dimensions",
     sum(1 for p in pairs.values() if "ordered" in p and "shuffled" in p),
     "$%d$")

# ---------------------------------------------------------- localization
loc = [r for r in rows("localization.jsonl")
       if "error" not in r and r.get("n_breaks", 0) > 2
       and abs(r["rho"] - r["rho_target"]) / r["rho_target"] <= 0.02]
at16 = collections.defaultdict(list)
for r in loc:
    if abs(r["rho_target"] - 0.16) < 1e-9:
        at16[r["kind"]].append(r)
for kind in ("nullB", "ordered"):
    sel = at16.get(kind, [])
    if not sel:
        continue
    lx = np.array([r["Lx"][-1] for r in sel])
    want("L* %s at rho=0.16" % kind, (lx.mean(), lx.std()), r"$%.3f\pm%.3f$")

ok = True
for label, s, found in checks:
    ok &= found
    print(("  ok      " if found else "  MISSING ") + "%-34s %s" % (label, s))
print("\nall %d numbers present in main.tex: %s" % (len(checks), ok))
if not ok:
    raise SystemExit("not packaging: fix the manuscript first")

# ------------------------------------- highlights, generated from main.tex
# Elsevier takes the highlights as a separate file. That file used to be kept
# by hand beside the highlights environment in main.tex and the two drifted,
# so it is generated here: one source, checked against Elsevier's limits.
import re as _re

_hl = _re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", tex, _re.S)
if _hl is None:
    raise SystemExit("not packaging: no highlights environment in main.tex")
items = ["\\item" + i.rstrip() for i in _hl.group(1).split("\\item") if i.strip()]


def as_read(item):
    """The bullet as a reader sees it, for Elsevier's character count."""
    t = item.replace("\\item", "").replace("\n", " ")
    t = _re.sub(r"\\SI\{([^}]*)\}\{\\percent\}", r"\1 %", t)
    t = _re.sub(r"\\SI\{([^}]*)\}\{([^}]*)\}", r"\1 \2", t)
    t = _re.sub(r"\$([^$]*)\$", r"\1", t)
    t = t.replace("\\times", "x").replace("\\,", " ").replace("\\", "")
    return _re.sub(r"\s+", " ", t).strip()


LIMIT = 85
print("\nhighlights (Elsevier: 3-5 bullets, %d characters each):" % LIMIT)
over = []
for it in items:
    r = as_read(it)
    print("  %-4s %3d  %s" % ("ok" if len(r) <= LIMIT else "OVER", len(r), r))
    if len(r) > LIMIT:
        over.append(r)
if not 3 <= len(items) <= 5:
    raise SystemExit("not packaging: %d highlights, Elsevier wants 3 to 5"
                     % len(items))
if over:
    raise SystemExit("not packaging: %d highlight(s) over %d characters"
                     % (len(over), LIMIT))

(HERE / "highlights.tex").write_text(
    "%% Highlights, submitted to Elsevier as a separate file.\n"
    "%% GENERATED by build_package.py from the highlights environment in\n"
    "%% main.tex.  Do not edit this file -- edit main.tex and repackage.\n"
    "\\documentclass[11pt]{article}\n"
    "\\usepackage{siunitx}\n"
    "\\usepackage[margin=25mm]{geometry}\n"
    "\\pagestyle{empty}\n"
    "\\begin{document}\n"
    "\\section*{Highlights}\n"
    "\\begin{itemize}\n"
    + "\n".join(items) + "\n"
    "\\end{itemize}\n"
    "\\end{document}\n", encoding="utf-8")
print("  regenerated highlights.tex from main.tex")

zpath = HERE / "scale_rich_overleaf.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(HERE / "main.tex", "main.tex")
    z.write(HERE / "references.bib", "references.bib")
    z.write(HERE / "highlights.tex", "highlights.tex")
    z.write(HERE / "README_overleaf.md", "README.md")
    # the CAS class travels with the project so it builds on any Overleaf
    # or TeX Live that does not already carry the bundle
    for f in ("cas-sc.cls", "cas-common.sty", "cas-dc.cls"):
        z.write(HERE / f, f)
    for f in sorted((HERE / "figures").glob("fig_*.pdf")):
        z.write(f, "figures/" + f.name)
if (HERE / "main.pdf").exists():
    shutil.copy(HERE / "main.pdf", HERE / "scale_rich_manuscript.pdf")
with zipfile.ZipFile(zpath) as z:
    names = z.namelist()
print("\nwrote %s (%.0f kB) with %d files:"
      % (zpath.name, os.path.getsize(zpath) / 1024, len(names)))
for n in names:
    print("   ", n)

import re
body = tex[tex.index("\\section{Introduction}"):
           tex.index("\\section*{Declaration of generative AI")]
words = len(re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?(\{[^}]*\})*|[{}$%~&]|\\\\",
                   " ", body).split())
print("\nbody text, Introduction to Conclusions: about %d words" % words)
